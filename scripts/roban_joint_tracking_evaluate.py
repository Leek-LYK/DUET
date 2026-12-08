"""Held-out, clock-driven arm tracking plus locomotion evaluation.

Never changes the training process/config. Baseline and candidate receive the
same fixed-clock arm reference, independently of state, actions and resets.
Errors exclude each environment permanently after its first fall; survival is
reported alongside every error so a failing policy cannot appear successful.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import src.tasks  # populate registry
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from src.tasks.duet.config.roban.env_cfgs import pin_roban_full_distribution
from src.tasks.duet.config.roban.joint_tracking import ArmFK

JOINT_TASK = 'Roban-S22-JointTracking-Flat'
V2_TASK = 'Roban-S22-JointTracking-V2-Flat'
JOINT_TASKS = (JOINT_TASK,V2_TASK)
BASE_TASK = 'Roban-S22-21Dof-Duet-Flat'
SCENARIOS = {
  'stand_arms': (0., 0., 0., .74),
  'forward_arms': (.5, 0., 0., .74),
  'backward_arms': (-.35, 0., 0., .74),
  'left_arms': (0., .3, 0., .74),
  'right_arms': (0., -.3, 0., .74),
  'turn_left_arms': (0., 0., .5, .74),
  'turn_right_arms': (0., 0., -.5, .74),
  'deep_squat_arms': (0., 0., 0., .56),
  'low_walk_arms': (.3, 0., 0., .65),
}
ALL_SCENARIOS = [*SCENARIOS,'random_distribution']


def digest(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference(arm, t, phases, frequencies):
  # A held-out mixture of bounded smooth cycles, not the training generator.
  # Each endpoint lies inside the original arm workspace. An initial smooth
  # envelope avoids a discontinuous first-frame reference jump.
  envelope = .5*(1-np.cos(np.pi*min(max(t,0.)/1.5,1.)))
  u = .5*(1-torch.cos(2*torch.pi*frequencies*t+phases))
  excursion = torch.tensor([-.9,.45,.35,-.9,-.9,-.45,-.35,-.9],device=arm.device)
  return arm.default_pose + envelope*u*excursion


def make_env(checkpoint, task, num_envs, seed, seconds, stress, device, random_commands=False, render=False, load_protocol='training_v1'):
  cfg=load_env_cfg(task,play=False)
  pin_roban_full_distribution(cfg)
  cfg.curriculum={}
  cfg.seed=seed;cfg.scene.num_envs=num_envs
  cfg.episode_length_s=max(20.,seconds+2.)
  cfg.observations['actor'].enable_corruption=stress
  if render:
    assert num_envs==1
    cfg.viewer.width=640;cfg.viewer.height=360
    cfg.viewer.distance=2.7;cfg.viewer.elevation=-12.;cfg.viewer.azimuth=125.
    cfg.viewer.max_extra_envs=0;cfg.viewer.enable_shadows=False
  if not stress:
    cfg.events={k:v for k,v in cfg.events.items() if k in ('reset_base','reset_robot_joints')}
  elif load_protocol=='training_v1' and task==V2_TASK:
    # Preserve the original heavy-load evaluation rather than making the
    # comparison easier after introducing an unloaded training mixture.
    from mjlab.envs.mdp import dr
    cfg.events['hand_payload'].func=dr.body_mass
    cfg.events['hand_payload'].params.pop('unloaded_fraction',None)
    cfg.events['hand_payload'].params['ranges']=(.25,1.75)
  elif load_protocol=='native_v2':
    from src.tasks.duet.config.roban.joint_tracking_v2 import hand_load_with_unloaded_slice
    cfg.events['hand_payload'].func=hand_load_with_unloaded_slice
    cfg.events['hand_payload'].params['unloaded_fraction']=.25
    cfg.events['hand_payload'].params['ranges']=(0.,1.75)
  twist=cfg.commands['twist']
  if not random_commands:
    twist.heading_command=False;twist.ranges.heading=None
    twist.rel_heading_envs=0.;twist.rel_standing_envs=0.
    twist.init_velocity_prob=0.;twist.resampling_time_range=(1e9,1e9)
    cfg.commands['base_height'].resampling_time_range=(1e9,1e9)
  twist.debug_vis=False
  cfg.commands['base_height'].debug_vis=False
  agent=load_rl_cfg(task)
  raw=ManagerBasedRlEnv(cfg=cfg,device=device,render_mode='rgb_array' if render else None)
  env=RslRlVecEnvWrapper(raw,clip_actions=agent.clip_actions)
  checkpoint_info=torch.load(checkpoint,map_location='cpu',weights_only=False)
  bootstrap=checkpoint_info.get('stage')=='locomotion_distillation'
  if bootstrap:
    if task!=V2_TASK:raise ValueError('Distilled actor requires the V2 task')
    agent.initial_actor_checkpoint=str(checkpoint.resolve())
  runner=load_runner_cls(task)(env,asdict(agent),device=device)
  # Load only the selected actor; do not restore training curriculum/counters.
  if not bootstrap:
    runner.load(str(checkpoint),load_cfg={'actor':True},strict=True,map_location=device)
  raw.common_step_counter=0
  dims=(91,21) if task in JOINT_TASKS else (67,13)
  assert env.get_observations()['actor'].shape==(num_envs,dims[0]) and env.num_actions==dims[1]
  return raw,env,runner.get_inference_policy(device=device)


@torch.inference_mode()
def evaluate(checkpoint,task,num_envs,seed,seconds,warmup,stress,device,scenarios,ablate_upper=False,load_protocol='training_v1'):
  random_commands=scenarios==['random_distribution']
  if 'random_distribution' in scenarios and not random_commands:
    raise ValueError('Run random_distribution separately from scripted scenarios')
  raw,env,policy=make_env(checkpoint,task,num_envs,seed,seconds,stress,device,random_commands,load_protocol=load_protocol)
  try:
    robot=raw.scene['robot'];arm=raw.action_manager.get_term('upper_body_pose')
    fk=ArmFK(device)
    twist=raw.command_manager.get_term('twist');height=raw.command_manager.get_term('base_height')
    params=raw.reward_manager.get_term_cfg('track_base_height').params
    feet=params['asset_cfg'].site_ids;sole=params['ankle_sole_distance']
    dt=raw.step_dt;steps=round(seconds/dt);warmup_steps=round(warmup/dt)
    # Independent RNG: changing the policy cannot alter the reference draws.
    rng=np.random.default_rng(seed+91011)
    phases=torch.tensor(rng.uniform(0.,2*np.pi,(num_envs,8)),device=device,dtype=torch.float32)
    frequencies=torch.tensor(rng.uniform(.10,.28,(num_envs,8)),device=device,dtype=torch.float32)
    rows=[]
    for name in scenarios:
      raw.reset(seed=seed)
      alive=torch.ones(num_envs,device=device,dtype=torch.bool)
      ever_fell=torch.zeros_like(alive);fall_events=0;valid_samples=0;slip_samples=0
      totals={};sum_square={};worst={};ref_hash=hashlib.sha256()
      saturation_sum=0.;saturation_count=0;reference_speed_sum=0.;reference_speed_count=0
      arm_prev=arm.default_pose.clone()
      command=None if random_commands else torch.tensor(SCENARIOS[name],device=device)
      for step in range(steps):
        t=step*dt
        # Keep the command physically reachable during a smooth start.
        if random_commands:
          current=torch.cat((twist.command,height.command),dim=1).clone()
        else:
          ramp=.5*(1-np.cos(np.pi*min(t/1.,1.)))
          current=command.clone();current[:3]*=ramp
          current[3]=.765+ramp*(command[3]-.765)
          twist.vel_command_b[:]=current[:3]
          twist.is_heading_env[:]=False;twist.is_standing_env[:]=False
          height._squat_target[:]=current[3];height._walk_target[:]=current[3];height._height[:]=current[3]
          target=reference(arm,t,phases,frequencies)
          target_dq=(target-arm_prev)/dt
          # The Actor sees the previous reference, as in training.
          arm.set_external_target(target)
        obs=env.get_observations();actions=policy(obs)
        if ablate_upper:
          assert task in JOINT_TASKS
          actions[:,13:]=0.
        assert all(torch.isfinite(v).all() for v in obs.values()) and torch.isfinite(actions).all()
        if task in JOINT_TASKS:
          bounded=actions[:,13:].tanh() if task==V2_TASK else actions[:,13:]
          threshold=.95 if task==V2_TASK else 1.
          saturation_sum+=float((bounded.abs()>=threshold).sum())
          saturation_count+=num_envs*8
        _,reward,done,_=env.step(actions)
        assert torch.isfinite(reward).all()
        if random_commands:
          target=arm.traj_pos.clone();target_dq=arm.traj_vel.clone()
        ref_hash.update(target.cpu().numpy().tobytes())
        fell=raw.termination_manager.get_term('fell_over').bool()
        fall_events+=int(fell.sum());ever_fell|=alive&fell;alive&=~done.bool()
        valid=alive
        reference_speed_sum+=float(target_dq.abs().sum());reference_speed_count+=target_dq.numel()
        arm_prev=target.clone()
        if step<warmup_steps or not bool(valid.any()):
          continue
        q=robot.data.joint_pos[:,arm.joint_ids];dq=robot.data.joint_vel[:,arm.joint_ids]
        ref=fk(target,target_dq);actual=fk(q,dq)
        relative=ref[1].transpose(-1,-2)@actual[1]
        rot_error=(((relative.diagonal(dim1=-2,dim2=-1).sum(-1)-1)*.5).clamp(-1,1)).acos()
        measured_h=robot.data.root_link_pos_w[:,2]-robot.data.site_pos_w[:,feet,2].min(1).values+sole
        values={
          'vxy_error_m_s':(robot.data.root_link_lin_vel_b[:,:2]-current[...,:2]).norm(dim=-1),
          'yaw_error_rad_s':(robot.data.root_link_ang_vel_b[:,2]-current[...,2]).abs(),
          'height_error_m':(measured_h-current[...,3]).abs(),
          'torso_tilt_rad':(-robot.data.projected_gravity_b[:,2]).clamp(-1,1).acos(),
          'upper_joint_mae_rad':(q-target).abs().mean(-1),
          'upper_joint_velocity_mae_rad_s':(dq-target_dq).abs().mean(-1),
          'upper_keypoint_position_error_m':(ref[0]-actual[0]).norm(dim=-1).mean(-1),
          'upper_keypoint_rotation_error_rad':rot_error.mean(-1),
          'upper_keypoint_velocity_error_m_s':(ref[2]-actual[2]).norm(dim=-1).mean(-1),
          'upper_keypoint_angvel_error_rad_s':(ref[3]-actual[3]).norm(dim=-1).mean(-1),
        }
        for key,value in values.items():
          assert torch.isfinite(value).all(),(name,step,key)
          selected=value[valid].double()
          totals[key]=totals.get(key,0.)+float(selected.sum())
          sum_square[key]=sum_square.get(key,0.)+float(selected.square().sum())
          worst[key]=max(worst.get(key,0.),float(selected.max()))
        valid_samples+=int(valid.sum())
        contacts=raw.scene['feet_ground_contact'].data.found>0
        speed=robot.data.site_lin_vel_w[:,feet,:2].norm(dim=-1)
        mask=valid[:,None]&contacts
        totals['foot_slip_m_s']=totals.get('foot_slip_m_s',0.)+float(speed[mask].sum())
        slip_samples+=int(mask.sum())
      row={'scenario':name,'command':SCENARIOS.get(name,'final training command distribution'),'seed':seed,'num_envs':num_envs,
        'seconds':seconds,'warmup_seconds':warmup,'stress':stress,
        'first_fall_envs':int(ever_fell.sum()),'fall_events_including_after_reset':fall_events,
        'survival_fraction':float(alive.float().mean()),'valid_samples_before_first_done':valid_samples,
        'reference_sha256':ref_hash.hexdigest(),
        'reference_mean_abs_velocity_rad_s':reference_speed_sum/reference_speed_count,
        'upper_raw_action_saturation_fraction':saturation_sum/saturation_count if saturation_count else None,
        'upper_saturation_definition':'abs(tanh(raw)) >= .95' if task==V2_TASK else 'abs(raw) >= 1',
        'means':{k:v/valid_samples for k,v in totals.items() if k!='foot_slip_m_s'} if valid_samples else None,
        'rms':{k:np.sqrt(v/valid_samples) for k,v in sum_square.items()} if valid_samples else None,
        'worst':worst if valid_samples else None,
        'foot_slip_m_s':totals.get('foot_slip_m_s',0.)/slip_samples if slip_samples else None}
      rows.append(row);print('SCENARIO',json.dumps(row),flush=True)
    return rows
  finally:
    env.close()


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--checkpoint',type=Path,required=True)
  p.add_argument('--task',choices=[JOINT_TASK,V2_TASK,BASE_TASK],default=JOINT_TASK)
  p.add_argument('--load-protocol',choices=['training_v1','native_v2'],default='training_v1')
  p.add_argument('--num-envs',type=int,default=128)
  p.add_argument('--seed',type=int,nargs='+',default=[101,102])
  p.add_argument('--seconds',type=float,default=10.)
  p.add_argument('--warmup',type=float,default=2.)
  p.add_argument('--stress',action='store_true')
  p.add_argument('--ablate-upper',action='store_true')
  p.add_argument('--scenario',choices=ALL_SCENARIOS,nargs='+',default=list(SCENARIOS))
  p.add_argument('--device',default='cuda:0')
  p.add_argument('--out',type=Path,required=True)
  args=p.parse_args()
  if not args.checkpoint.is_file() or args.num_envs<1 or not 0<=args.warmup<args.seconds:
    p.error('Checkpoint, environment count or duration is invalid')
  configure_torch_backends();torch.set_num_threads(1)
  args.out.parent.mkdir(parents=True,exist_ok=True)
  report={'created_at':datetime.now().astimezone().isoformat(),
    'task':args.task,'checkpoint':str(args.checkpoint.resolve()),'checkpoint_sha256':digest(args.checkpoint),
    'upper_action_ablation':args.ablate_upper,
    'load_protocol':args.load_protocol,
    'metric_scope':'Errors exclude first terminal step and all subsequent steps; always inspect survival. Scripted references use an external clock and permit paired hashes. random_distribution uses the original generator and is not a paired trajectory test. Cartesian tracking is chest-relative FK of integrated q/dq.',
    'results':[]}
  for seed in args.seed:
    report['results']+=evaluate(args.checkpoint,args.task,args.num_envs,seed,args.seconds,
      args.warmup,args.stress,args.device,args.scenario,args.ablate_upper,args.load_protocol)
    tmp=args.out.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2));tmp.replace(args.out)


if __name__=='__main__':main()
