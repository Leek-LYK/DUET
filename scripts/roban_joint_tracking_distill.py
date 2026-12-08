"""DAgger-style distillation of the existing Roban locomotion actor.

The 21-output student learns the frozen 13-output teacher on its own states.
Arms follow exogenous references with zero correction during this stage.
No PPO optimizer state is transferred from the supervised optimizer.
"""
import argparse
from collections import deque
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict
from torch.utils.tensorboard import SummaryWriter
import src.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg,load_rl_cfg,load_runner_cls
from mjlab.utils.os import dump_yaml
from mjlab.utils.torch import configure_torch_backends
from rsl_rl.models import MLPModel
from src.tasks.duet.config.roban.joint_tracking_v2 import teacher_actor_observations

TASK='Roban-S22-JointTracking-V2-Flat'


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_teacher(path,device):
  payload=torch.load(path,map_location=device,weights_only=False)
  actor=MLPModel(TensorDict({'actor':torch.zeros(1,67,device=device)},batch_size=[1]),
    obs_groups={'actor':['actor']},obs_set='actor',output_dim=13,
    hidden_dims=(512,256,128),activation='elu',obs_normalization=True,
    distribution_cfg={'class_name':'rsl_rl.modules:GaussianDistribution','init_std':1.,'std_type':'scalar'}).to(device)
  actor.load_state_dict(payload['actor_state_dict'],strict=True);actor.eval()
  for param in actor.parameters():param.requires_grad_(False)
  return actor


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--teacher',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
  p.add_argument('--updates',type=int,default=2500);p.add_argument('--num-envs',type=int,default=2048)
  p.add_argument('--steps',type=int,default=8);p.add_argument('--epochs',type=int,default=4)
  p.add_argument('--seed',type=int,default=11);p.add_argument('--resume-actor',type=Path)
  p.add_argument('--validation-only',action='store_true');args=p.parse_args()
  if args.updates<1 or args.num_envs<1 or args.steps<1 or not args.teacher.is_file():p.error('Invalid distillation inputs')
  configure_torch_backends();torch.set_num_threads(4);torch.manual_seed(args.seed)
  args.out.mkdir(parents=True,exist_ok=True)
  if (args.out/'launch.json').exists():raise FileExistsError('Distillation output already exists; inspect its live process before choosing a new run')
  teacher_sha=digest(args.teacher)
  launch={'created_at':datetime.now().astimezone().isoformat(),'teacher_checkpoint':str(args.teacher.resolve()),
    'teacher_sha256':teacher_sha,'num_envs':args.num_envs,'updates':args.updates,
    'stage':'locomotion_distillation','validation_only':args.validation_only}
  (args.out/'launch.json').write_text(json.dumps(launch,indent=2))
  cfg=load_env_cfg(TASK);cfg.scene.num_envs=args.num_envs;cfg.seed=args.seed
  cfg.sim.nan_guard.output_dir=str(args.out/'nan')
  rl=load_rl_cfg(TASK);rl.initial_actor_checkpoint=None;rl.seed=args.seed
  raw=ManagerBasedRlEnv(cfg=cfg,device='cuda:0');env=RslRlVecEnvWrapper(raw)
  runner=load_runner_cls(TASK)(env,asdict(rl),device='cuda:0')
  student=runner.alg.actor;student.train();teacher=load_teacher(args.teacher,'cuda:0')
  with torch.no_grad():
    student.mlp[6].weight[13:].zero_();student.mlp[6].bias[13:].zero_()
    # These observations are identically zero in teacher-driven collection.
    # Keep them from perturbing locomotion when arm exploration starts later.
    student.mlp[0].weight[:,66:74].zero_()
  optimizer=torch.optim.Adam(student.parameters(),lr=1e-3)
  start=0
  if args.resume_actor:
    saved=torch.load(args.resume_actor,map_location='cuda:0',weights_only=False)
    assert saved['teacher_sha256']==teacher_sha
    student.load_state_dict(saved['actor_state_dict'],strict=True)
    optimizer.load_state_dict(saved['distill_optimizer_state_dict']);start=int(saved['updates'])
  writer=SummaryWriter(str(args.out/'tensorboard'))
  dump_yaml(args.out/'params/env.yaml',asdict(cfg));dump_yaml(args.out/'params/agent.yaml',asdict(rl))
  recent=deque(maxlen=100);fall_events=0
  raw.reset(seed=args.seed);raw.command_manager.compute(dt=0.)

  def save(path,updates,mean_loss,student_fraction):
    state={k:v.detach().clone() for k,v in student.state_dict().items()}
    state['distribution.std_param'][:13]=teacher.distribution.std_param.detach()
    state['distribution.std_param'][13:]=.15
    state['mlp.0.weight'][:,66:74]=0.
    for key,fill in [('obs_normalizer._mean',0.),('obs_normalizer._var',1.),('obs_normalizer._std',1.)]:
      state[key][:,66:74]=fill
    payload={'stage':'locomotion_distillation','actor_state_dict':state,'updates':updates,
      'teacher_checkpoint':str(args.teacher.resolve()),'teacher_sha256':teacher_sha,
      'distill_optimizer_state_dict':optimizer.state_dict(),'recent_mse':mean_loss,
      'student_control_fraction':student_fraction,'validation_only':args.validation_only}
    temp=path.with_suffix('.tmp');torch.save(payload,temp);temp.replace(path)

  try:
    for update in range(start,start+args.updates):
      inputs=[];labels=[];rollout_mse=[]
      student_fraction=min(1.,max(0.,(update-500)/1500))
      for step in range(args.steps):
        with torch.no_grad():
          obs=env.get_observations()
          original=obs['actor'].detach().clone()
          td=TensorDict({'actor':original},batch_size=[args.num_envs])
          student.update_normalization(td)
          expected=teacher(TensorDict({'actor':teacher_actor_observations(original)},batch_size=[args.num_envs]))
          predicted=student(td)
          error=(predicted[:,:13]-expected).square().mean()
          rollout_mse.append(float(error))
          choose=torch.rand(args.num_envs,1,device='cuda:0')<student_fraction
          # The first phase is teacher forcing; the final 500 updates use
          # only the student, still labelled by the teacher at those states.
          lower=torch.where(choose,predicted[:,:13],expected)
          actions=torch.cat((lower,torch.zeros(args.num_envs,8,device='cuda:0')),dim=1)
          _,reward,done,_=env.step(actions)
          assert torch.isfinite(reward).all() and torch.isfinite(original).all() and torch.isfinite(expected).all()
          fall_events+=int(raw.termination_manager.get_term('fell_over').sum())
          inputs.append(original);labels.append(expected.detach().clone())
      x=torch.cat(inputs);y=torch.cat(labels)
      batch_size=max(64,len(x)//4)
      for epoch in range(args.epochs):
        indices=torch.randperm(len(x),device='cuda:0')
        for idx in indices.split(batch_size):
          prediction=student(TensorDict({'actor':x[idx]},batch_size=[len(idx)]))[:,:13]
          loss=(prediction-y[idx]).square().mean()
          assert torch.isfinite(loss)
          optimizer.zero_grad(set_to_none=True);loss.backward()
          torch.nn.utils.clip_grad_norm_(student.parameters(),1.);optimizer.step()
      mse=float(np.mean(rollout_mse));recent.append(mse)
      writer.add_scalar('Distill/rollout_lower_action_mse',mse,update)
      writer.add_scalar('Distill/student_control_fraction',student_fraction,update)
      writer.add_scalar('Distill/fall_events_cumulative',fall_events,update)
      if update%20==0 or update==start+args.updates-1:
        print('DISTILL',update,'mse',mse,'recent',float(np.mean(recent)),
              'student_fraction',student_fraction,'fall_events',fall_events,flush=True)
      if (update+1)%500==0:
        assert all(torch.isfinite(v).all() for v in student.state_dict().values())
        save(args.out/f'actor_{update+1:05d}.pt',update+1,float(np.mean(recent)),student_fraction)
    mean=float(np.mean(recent));save(args.out/'actor_final.pt',start+args.updates,mean,student_fraction)
    report={**launch,'completed_updates':start+args.updates,'recent_rollout_lower_action_mse':mean,
      'student_control_fraction':student_fraction,'fall_events':fall_events,
      'actor_sha256':digest(args.out/'actor_final.pt'),
      'supervised_gate_passed':bool(not args.validation_only and mean<.003 and student_fraction==1.),
      'scope':'Supervised fit is not closed-loop acceptance. Verify locomotion/height and tracking on held-out runs before formal PPO.'}
    (args.out/'result.json').write_text(json.dumps(report,indent=2));print('DISTILL_RESULT',json.dumps(report),flush=True)
  finally:
    writer.close();env.close()


if __name__=='__main__':main()
