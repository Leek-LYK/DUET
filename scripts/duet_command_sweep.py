"""Compare Roban and G1 on the same fixed command scenarios.

Uses deterministic actors and each task's play configuration. Arms are held
at the default pose, observation noise and push perturbations are disabled,
and the remaining configured domain randomization is retained. A scenario's
tracking statistics include only environments that have not yet fallen and
exclude the first warmup seconds. Fall counts and survival are reported
separately so conditional tracking cannot hide failures.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import torch
import mjlab.tasks  # noqa: F401
import src.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

TASKS = {'roban':'Roban-S22-21Dof-Duet-Flat', 'g1':'Unitree-G1-23Dof-Duet-Flat'}
# Commands are body-frame [vx m/s, vy m/s, yaw rad/s, root height m].
SCENARIOS = {
  'stand': (0., 0., 0., .74),
  'forward': (.50, 0., 0., .74),
  'backward': (-.35, 0., 0., .74),
  'lateral_left': (0., .30, 0., .74),
  'lateral_right': (0., -.30, 0., .74),
  'turn_left': (0., 0., .50, .74),
  'turn_right': (0., 0., -.50, .74),
  'lower_height': (0., 0., 0., .60),
  'deep_height': (0., 0., 0., .56),
  'low_walk': (.30, 0., 0., .65),
}


def sha256(path: Path) -> str:
  h = hashlib.sha256()
  with path.open('rb') as f:
    for block in iter(lambda:f.read(1024 * 1024), b''):h.update(block)
  return h.hexdigest()


def evaluate(task: str, checkpoint: Path, device: str, num_envs: int,
             seconds: float, warmup: float, seed: int):
  cfg=load_env_cfg(task,play=True);agent=load_rl_cfg(task)
  cfg.seed=seed;cfg.scene.num_envs=num_envs
  cfg.events.pop('randomize_terrain',None)
  cfg.actions['upper_body_pose'].enabled=False
  twist_cfg=cfg.commands['twist'];twist_cfg.resampling_time_range=(1e9,1e9)
  twist_cfg.rel_standing_envs=0.;twist_cfg.rel_heading_envs=0.;twist_cfg.init_velocity_prob=0.;twist_cfg.debug_vis=False
  height_cfg=cfg.commands['base_height'];height_cfg.resampling_time_range=(1e9,1e9);height_cfg.debug_vis=False
  raw=ManagerBasedRlEnv(cfg=cfg,device=device)
  env=RslRlVecEnvWrapper(raw,clip_actions=agent.clip_actions)
  try:
    runner=(load_runner_cls(task) or MjlabOnPolicyRunner)(env,asdict(agent),device=device)
    runner.load(str(checkpoint),load_cfg={'actor':True},strict=True,map_location=device)
    policy=runner.get_inference_policy(device=device)
    expected_obs=67 if task==TASKS['roban'] else 71
    if env.get_observations()['actor'].shape!=(num_envs,expected_obs) or env.num_actions!=13:
      raise ValueError(f'Unexpected actor/action dimensions for {task}')
    robot=raw.scene['robot'];twist=raw.command_manager.get_term('twist');height=raw.command_manager.get_term('base_height')
    reward_cfg=raw.reward_manager.get_term_cfg('track_base_height').params
    foot_ids=reward_cfg['asset_cfg'].site_ids;sole=reward_cfg['ankle_sole_distance']
    steps=int(round(seconds/raw.step_dt));warmup_steps=int(round(warmup/raw.step_dt))
    if steps<1 or warmup_steps>=steps:raise ValueError('Duration must exceed warmup')
    rows=[]
    for scenario,command in SCENARIOS.items():
      with torch.inference_mode():raw.reset(seed=seed)
      alive=torch.ones(num_envs,dtype=torch.bool,device=device)
      first_falls=torch.zeros(num_envs,dtype=torch.bool,device=device)
      fall_events=torch.zeros(num_envs,dtype=torch.long,device=device)
      total=torch.zeros(4,device=device,dtype=torch.float64)
      abs_error=torch.zeros(4,device=device,dtype=torch.float64)
      squared=torch.zeros(4,device=device,dtype=torch.float64)
      sample_count=0
      cmd_tensor=torch.tensor(command,device=device,dtype=torch.float32)
      with torch.inference_mode():
        for step in range(steps):
          twist.is_heading_env[:]=False;twist.is_standing_env[:]=False
          twist.vel_command_b[:]=cmd_tensor[:3]
          height._squat_target[:]=command[3];height._walk_target[:]=command[3];height._height[:]=command[3]
          obs=env.get_observations();actions=policy(obs)
          if not bool(torch.isfinite(obs['actor']).all() and torch.isfinite(actions).all()):
            raise FloatingPointError(f'{task} {scenario}: non-finite observation/action at step {step}')
          _,reward,done,_=env.step(actions)
          if not bool(torch.isfinite(reward).all()):raise FloatingPointError(f'{task} {scenario}: non-finite reward at step {step}')
          fell=raw.termination_manager.get_term('fell_over').bool()
          fall_events+=fell.long();first_falls|=alive & fell;alive&=~fell
          if step<warmup_steps:continue
          valid=alive & ~done.bool()
          if not bool(valid.any()):continue
          linear=robot.data.root_link_lin_vel_b[:,:2];yaw=robot.data.root_link_ang_vel_b[:,2:3]
          body_height=(robot.data.root_link_pos_w[:,2]-robot.data.site_pos_w[:,foot_ids,2].min(1).values+sole).unsqueeze(1)
          actual=torch.cat((linear,yaw,body_height),dim=1)
          if not bool(torch.isfinite(actual).all()):raise FloatingPointError(f'{task} {scenario}: non-finite state at step {step}')
          selected=actual[valid].to(torch.float64);target=cmd_tensor.to(torch.float64)
          total+=selected.sum(dim=0);abs_error+=(selected-target).abs().sum(dim=0);squared+=(selected*selected).sum(dim=0)
          sample_count+=int(valid.sum().item())
      if sample_count:
        mean=total/sample_count
        variance=torch.clamp(squared/sample_count-mean*mean,min=0.)
        mean_actual=mean.cpu().tolist()
        mean_abs_error=(abs_error/sample_count).cpu().tolist()
        actual_std=torch.sqrt(variance).cpu().tolist()
      else:
        # Preserve the all-fall outcome instead of inventing a tracking value
        # or aborting the remaining scenarios.
        mean_actual=mean_abs_error=actual_std=[None]*4
      row={'task':task,'checkpoint':str(checkpoint.resolve()),'checkpoint_sha256':sha256(checkpoint),
        'scenario':scenario,'seed':seed,'num_envs':num_envs,'steps':steps,'policy_dt_s':raw.step_dt,
        'duration_s':steps*raw.step_dt,'warmup_s':warmup_steps*raw.step_dt,'command':list(command),
        'valid_samples':sample_count,'first_fall_envs':int(first_falls.sum().item()),
        'fall_events_including_after_reset':int(fall_events.sum().item()),
        'survival_fraction':float((~first_falls).float().mean().item()),
        'mean_actual':mean_actual,'mean_abs_error':mean_abs_error,'actual_std':actual_std}
      rows.append(row);print('SCENARIO',json.dumps(row,ensure_ascii=False),flush=True)
    return rows
  finally:
    env.close()


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--roban-checkpoint',type=Path,required=True);p.add_argument('--g1-checkpoint',type=Path,required=True)
  p.add_argument('--num-envs',type=int,default=128);p.add_argument('--seed',type=int,nargs='+',default=[0,1])
  p.add_argument('--seconds',type=float,default=10.);p.add_argument('--warmup',type=float,default=.5)
  p.add_argument('--device',default='cuda:0');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
  if a.num_envs<1 or a.seconds<=0 or a.warmup<0 or a.warmup>=a.seconds:p.error('invalid number of environments or duration')
  for f in (a.roban_checkpoint,a.g1_checkpoint):
    if not f.is_file():p.error(f'checkpoint does not exist: {f}')
  configure_torch_backends();torch.set_num_threads(1)
  a.out.parent.mkdir(parents=True,exist_ok=True);results=[]
  for name,path in [('roban',a.roban_checkpoint),('g1',a.g1_checkpoint)]:
    for seed in a.seed:
      results.extend(evaluate(TASKS[name],path,a.device,a.num_envs,a.seconds,a.warmup,seed))
      payload={'created_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        'protocol':'deterministic actor, single fixed command per scenario, play configuration, static default arms, no observation noise or pushes; remaining randomization enabled; errors conditional on not having fallen after warmup',
        'results':results}
      temp=a.out.with_suffix(a.out.suffix+'.tmp');temp.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n');temp.replace(a.out)
  print('SWEEP_READY',a.out,'scenarios',len(results),flush=True)


if __name__=='__main__':main()
