"""Paired command/arm-tracking benchmark; all scenarios run in one batch."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import src.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends
from src.tasks.duet.config.roban.joint_tracking_delay import TASK
from src.tasks.duet.config.roban.joint_tracking import ArmFK
from roban_joint_tracking_evaluate import reference

SCENARIOS = {
 'stand':(0,0,0,.74), 'forward_0p5':(.5,0,0,.74),
 'forward_1p0':(1.,0,0,.74), 'forward_1p1':(1.1,0,0,.74),
 'backward_0p5':(-.5,0,0,.74), 'backward_1p0':(-1.,0,0,.74),
 'left_0p3':(0,.3,0,.74), 'left_0p5':(0,.5,0,.74),
 'right_0p3':(0,-.3,0,.74), 'right_0p5':(0,-.5,0,.74),
 'yaw_left_0p5':(0,0,.5,.74), 'yaw_left_1p0':(0,0,1.,.74),
 'yaw_right_0p5':(0,0,-.5,.74), 'yaw_right_1p0':(0,0,-1.,.74),
 'stand_height_0p65':(0,0,0,.65), 'squat_height_0p56':(0,0,0,.56),
 'low_walk':(.3,0,0,.65), 'diagonal':(.5,.3,.3,.74),
}
NAMES=['vx','vy','yaw_rate','height','vxy_error','yaw_error','height_error',
 'arm_joint_mae','arm_joint_vel_mae','arm_keypoint_pos_error','arm_keypoint_rot_error',
 'hand_pos_error','torso_tilt','upper_saturation']


@torch.inference_mode()
def evaluate(checkpoint, delay, stress, out, repetitions=32):
 cfg=load_env_cfg(TASK);cfg.curriculum={};cfg.seed=2026
 count=len(SCENARIOS);n=count*repetitions;cfg.scene.num_envs=n
 cfg.episode_length_s=25.;cfg.observations['actor'].enable_corruption=stress
 cfg.sim.nan_guard.output_dir=str(out/'nan_dumps')
 if not stress:
  cfg.events={k:v for k,v in cfg.events.items() if k in ('reset_base','reset_robot_joints','motor_target_delay')}
 cfg.events['motor_target_delay'].params['lag_range']=(delay,delay)
 for a in cfg.scene.entities['robot'].articulation.actuators:a.delay_min_lag=a.delay_max_lag=delay
 twist_cfg=cfg.commands['twist'];twist_cfg.heading_command=False;twist_cfg.ranges.heading=None
 twist_cfg.rel_heading_envs=twist_cfg.rel_standing_envs=0.;twist_cfg.resampling_time_range=(1e9,1e9)
 cfg.commands['base_height'].resampling_time_range=(1e9,1e9)
 for c in cfg.commands.values():c.debug_vis=False
 raw=ManagerBasedRlEnv(cfg=cfg,device='cuda:0');env=RslRlVecEnvWrapper(raw)
 rl=load_rl_cfg(TASK);runner=load_runner_cls(TASK)(env,asdict(rl),device='cuda:0')
 runner.load(str(checkpoint),load_cfg={'actor':True},map_location='cuda:0')
 policy=runner.get_inference_policy(device='cuda:0')
 robot=raw.scene['robot'];arm=raw.action_manager.get_term('upper_body_pose')
 fk=ArmFK(raw.device);twist=raw.command_manager.get_term('twist');height=raw.command_manager.get_term('base_height')
 params=raw.reward_manager.get_term_cfg('track_base_height').params
 feet=params['asset_cfg'].site_ids;sole=params['ankle_sole_distance']
 commands=torch.tensor(list(SCENARIOS.values()),device=raw.device).repeat_interleave(repetitions,dim=0)
 rng=np.random.default_rng(93037)
 # Identical reference distribution for each scenario; independent of policy RNG.
 phases=torch.tensor(np.tile(rng.uniform(0,2*np.pi,(repetitions,8)),(count,1)),device=raw.device,dtype=torch.float32)
 frequencies=torch.tensor(np.tile(rng.uniform(.10,.28,(repetitions,8)),(count,1)),device=raw.device,dtype=torch.float32)
 alive=torch.ones(n,device=raw.device,dtype=torch.bool);falls=torch.zeros_like(alive)
 history=[];previous=arm.default_pose.clone();refhash=hashlib.sha256()
 try:
  for step in range(1000):
   t=step*.02;ramp=.5*(1-np.cos(np.pi*min(t,1.)))
   current=commands.clone();current[:,:3]*=ramp;current[:,3]=.765+ramp*(commands[:,3]-.765)
   twist.vel_command_b[:]=current[:,:3];twist.is_heading_env[:]=twist.is_standing_env[:]=False
   height._squat_target[:]=height._walk_target[:]=height._height[:]=current[:,3:4]
   target=reference(arm,t,phases,frequencies);dqref=(target-previous)/.02;previous=target.clone()
   arm.set_external_target(target);action=policy(env.get_observations())
   _,reward,done,_=env.step(action)
   assert torch.isfinite(action).all() and torch.isfinite(reward).all()
   assert all(bool((a._delay_buffers['position'].current_lags==delay).all()) for a in robot.actuators)
   falls|=alive&raw.termination_manager.get_term('fell_over').bool();alive&=~done.bool()
   refhash.update(target.cpu().numpy().tobytes())
   if step>=250:
    q=robot.data.joint_pos[:,arm.joint_ids];dq=robot.data.joint_vel[:,arm.joint_ids]
    ref=fk(target,dqref);actual=fk(q,dq)
    poserr=(ref[0]-actual[0]).norm(dim=-1)
    relative=ref[1].transpose(-1,-2)@actual[1]
    rot=(((relative.diagonal(dim1=-2,dim2=-1).sum(-1)-1)*.5).clamp(-1,1)).acos().mean(-1)
    xy=robot.data.root_link_lin_vel_b[:,:2];yaw=robot.data.root_link_ang_vel_b[:,2]
    h=robot.data.root_link_pos_w[:,2]-robot.data.site_pos_w[:,feet,2].min(1).values+sole
    vals=torch.stack([xy[:,0],xy[:,1],yaw,h,(xy-current[:,:2]).norm(dim=-1),
     (yaw-current[:,2]).abs(),(h-current[:,3]).abs(),(q-target).abs().mean(-1),
     (dq-dqref).abs().mean(-1),poserr.mean(-1),rot,poserr[:,[2,5]].mean(-1),
     (-robot.data.projected_gravity_b[:,2]).clamp(-1,1).acos(),
     (action[:,13:].tanh().abs()>=.95).float().mean(-1)],dim=-1)
    assert torch.isfinite(vals).all()
    vals[~alive]=float('nan');history.append(vals.cpu().numpy())
   if step%200==0:print('PROGRESS',checkpoint.stem,delay,stress,step,'alive',int(alive.sum()),flush=True)
  data=np.stack(history).reshape(750,count,repetitions,len(NAMES))
  results=[]
  for i,(name,command) in enumerate(SCENARIOS.items()):
   samples=data[:,i].reshape(-1,len(NAMES));valid=np.isfinite(samples[:,0]);samples=samples[valid]
   results.append({'scenario':name,'command':command,'environments':repetitions,
    'survivors':int(alive.reshape(count,repetitions)[i].sum()),'first_falls':int(falls.reshape(count,repetitions)[i].sum()),
    'valid_samples':len(samples),'means':dict(zip(NAMES,np.mean(samples,axis=0).astype(float))) if len(samples) else None,
    'p95':dict(zip(NAMES,np.percentile(samples,95,axis=0).astype(float))) if len(samples) else None})
  report={'checkpoint':str(checkpoint.resolve()),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
   'delay_ms':delay*5,'stress':stress,'seed':2026,'seconds':20,'measurement_window_s':[5,20],
   'reference_sha256':refhash.hexdigest(),'environments_per_scenario':repetitions,
   'scope':'Moving arms, chest-relative FK over 6 keypoints; hand error uses the two handball frames. Metrics exclude first done and subsequent samples. Nominal has no noise/payload/pushes; stress retains training randomization and pushes.',
   'results':results}
  return report,data
 finally:env.close()


def main():
 p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
 p.add_argument('--baseline',type=Path,required=True);p.add_argument('--out',type=Path,required=True);args=p.parse_args()
 args.out.mkdir(parents=True,exist_ok=True);configure_torch_backends();torch.set_num_threads(1)
 jobs=[('28000_nominal_0ms',args.checkpoint,0,False),('28000_nominal_20ms',args.checkpoint,4,False),
       ('28000_stress_20ms',args.checkpoint,4,True),('25000_nominal_20ms',args.baseline,4,False)]
 for label,checkpoint,delay,stress in jobs:
  report,data=evaluate(checkpoint,delay,stress,args.out)
  (args.out/(label+'.json')).write_text(json.dumps(report,indent=2))
  np.savez_compressed(args.out/(label+'_metrics.npz'),metrics=data,names=NAMES,scenarios=list(SCENARIOS))
  print('COMPLETED',label,flush=True)


if __name__=='__main__':main()
