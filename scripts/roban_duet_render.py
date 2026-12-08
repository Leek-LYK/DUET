"""Render reproducible Roban DUET command-following videos.

Example (after training, when physical GPU 7 is free):
 CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=<EGL index for GPU 7> \\
   PYTHONPATH=. python scripts/roban_duet_render.py --device cuda:0 \\
   --checkpoint /path/to/model_24000.pt --out-dir outputs/roban_demo
For CPU smoke tests, set MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa and use
--device cpu --preview. The seed, setup, commands, and results are recorded.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
from collections import deque
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image, ImageDraw, ImageFont
import mjlab.tasks  # noqa: F401
import src.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.torch import configure_torch_backends

TASK = 'Roban-S22-21Dof-Duet-Flat'
FPS = 25
NOMINAL_HEIGHT = .74
# duration, body-frame vx/vy, yaw rate, chest height, label
SCENARIOS = {
  '01_forward': [(1.5,0,0,0,.74,'stand'),(7,.5,0,0,.74,'forward'),(1.5,0,0,0,.74,'stop')],
  '02_backward': [(1.5,0,0,0,.74,'stand'),(7,-.35,0,0,.74,'backward'),(1.5,0,0,0,.74,'stop')],
  '03_lateral': [(1,0,0,0,.74,'stand'),(4,0,.3,0,.74,'left'),(4,0,-.3,0,.74,'right'),(1,0,0,0,.74,'stop')],
  '04_turn': [(1,0,0,0,.74,'stand'),(4,0,0,.5,.74,'turn left'),(4,0,0,-.5,.74,'turn right'),(1,0,0,0,.74,'stop')],
  '05_height': [(2,0,0,0,.74,'stand'),(4,0,0,0,.60,'lower height'),(4,0,0,0,.74,'raise height')],
  '06_arm_motion': [(2,0,0,0,.74,'stand, move arms'),(6,.3,0,0,.74,'walk, move arms'),(2,0,0,0,.74,'stop, move arms')],
  '07_deep_squat': [(2,0,0,0,.74,'stand'),(5,0,0,0,.56,'deep squat'),(3,0,0,0,.74,'recover')],
  '08_low_walk': [(2,0,0,0,.65,'lower height'),(6,.3,0,0,.65,'low walk'),(2,0,0,0,.74,'stop, recover')],
}


def sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open('rb') as f:
    for part in iter(lambda: f.read(1024 * 1024), b''):
      digest.update(part)
  return digest.hexdigest()


def segment_at(schedule, t):
  start = 0.
  for i, (duration, vx, vy, yaw, height, label) in enumerate(schedule):
    if t < start + duration - 1e-9 or i == len(schedule) - 1:
      return i, start, (vx, vy, yaw, height), label
    start += duration
  raise AssertionError('invalid schedule')


def make_env(checkpoint: Path, device: str, seed: int, width: int, height: int):
  configure_torch_backends()
  torch.set_num_threads(1)
  if device.startswith('cuda') and not torch.cuda.is_available():
    raise RuntimeError('CUDA is unavailable; use --device cpu for software rendering')
  cfg = load_env_cfg(TASK, play=True)
  agent = load_rl_cfg(TASK)
  cfg.seed, cfg.scene.num_envs = seed, 1
  cfg.viewer.width, cfg.viewer.height = width, height
  cfg.viewer.distance, cfg.viewer.elevation, cfg.viewer.azimuth = 2.7, -12., 125.
  cfg.viewer.max_extra_envs = 0
  # Avoid offscreen shadow-map artifacts; this only changes visualization.
  cfg.viewer.enable_shadows = False
  cfg.actions['upper_body_pose'].enabled = False
  cfg.commands['twist'].resampling_time_range = (1e9, 1e9)
  cfg.commands['twist'].rel_standing_envs = 0.
  cfg.commands['twist'].rel_heading_envs = 0.
  cfg.commands['twist'].init_velocity_prob = 0.
  cfg.commands['twist'].debug_vis = False
  cfg.commands['base_height'].resampling_time_range = (1e9, 1e9)
  cfg.commands['base_height'].debug_vis = False
  raw = ManagerBasedRlEnv(cfg=cfg, device=device, render_mode='rgb_array')
  # Hide only the robot's collision overlays in the renderer. This changes a
  # visual property of the CPU render model, not the simulated collision data.
  render_model = raw._offline_renderer._model
  for i in range(render_model.ngeom):
    name = render_model.geom(i).name or ''
    if name.startswith('robot/') and '_collision_' in name:
      render_model.geom_rgba[i, 3] = 0.
  env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
  runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(env, asdict(agent), device=device)
  runner.load(str(checkpoint), load_cfg={'actor': True}, strict=True, map_location=device)
  return raw, env, runner, runner.get_inference_policy(device=device)


def export_and_check(runner, policy, env, out: Path, iteration: int):
  path = out / f'policy_model{iteration}.onnx'
  runner.export_policy_to_onnx(str(out), filename=path.name)
  onnx.checker.check_model(onnx.load(path))
  opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
  session = ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])
  obs = env.get_observations()
  with torch.inference_mode(): expected = policy(obs).detach().cpu().numpy()
  actual = session.run(None, {session.get_inputs()[0].name: obs['actor'].detach().cpu().numpy()})[0]
  if expected.shape != (1,13) or actual.shape != expected.shape:
    raise ValueError(f'Unexpected actor shapes {expected.shape}, {actual.shape}')
  if not np.isfinite(expected).all() or not np.isfinite(actual).all():
    raise FloatingPointError('Non-finite actor output')
  err = float(np.max(np.abs(expected-actual)))
  if not np.allclose(expected, actual, rtol=5e-5, atol=5e-5):
    raise ValueError(f'PyTorch/ONNX actor mismatch: {err}')
  return path, err


def draw_overlay(rgb, iteration, title, t, phase, target, actual, resets):
  im = Image.fromarray(rgb).convert('RGBA')
  w,h = im.size
  scale = w/1280.
  layer = Image.new('RGBA', im.size, (0,0,0,0)); draw = ImageDraw.Draw(layer)
  xy = lambda x: int(round(x*scale))
  draw.rounded_rectangle((xy(18),xy(16),w-xy(18),xy(132)),radius=max(2,xy(12)),fill=(4,11,22,205))
  bold = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',max(10,xy(24)))
  font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',max(8,xy(20)))
  draw.text((xy(35),xy(23)),f'ROBAN DUET  |  checkpoint {iteration}  |  {title}',font=bold,fill=(242,247,255,255))
  draw.text((xy(1010),xy(25)),f'{t:4.1f}s  resets: {resets}',font=font,fill=(255,110,90,255) if resets else (215,225,235,255))
  draw.text((xy(35),xy(61)),f'CMD  vx {target[0]:+5.2f}  vy {target[1]:+5.2f}  yaw {target[2]:+5.2f}  height {target[3]:.2f}',font=font,fill=(106,225,255,255))
  draw.text((xy(35),xy(91)),f'ACT avg  vx {actual[0]:+5.2f}  vy {actual[1]:+5.2f}  yaw {actual[2]:+5.2f}  height {actual[3]:.2f}',font=font,fill=(255,224,138,255))
  draw.text((xy(900),xy(91)),phase,font=font,fill=(222,229,237,255))
  return np.asarray(Image.alpha_composite(im,layer).convert('RGB'))


def start_encoder(path: Path, width: int, height: int):
  temp = path.with_name(path.stem+'.partial.mp4')
  args = ['/usr/bin/ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo',
          '-pix_fmt','rgb24','-s',f'{width}x{height}','-r',str(FPS),'-i','-',
          '-an','-c:v','libx264','-preset','veryfast','-threads','2','-crf','20',
          '-pix_fmt','yuv420p','-movflags','+faststart',str(temp)]
  return subprocess.Popen(args,stdin=subprocess.PIPE,stderr=subprocess.PIPE), temp


def arm_target(arm, elapsed: float):
  # 4-second smooth, bounded cycles, starting/ending at the default pose.
  u = .5*(1.-math.cos(2*math.pi*max(0., elapsed-1.)/4.)) if elapsed >= 1. else 0.
  target = arm.default_pose.clone()
  for i,name in enumerate(arm.joint_names):
    if name.endswith('1_joint'): target[:,i] -= .9*u
    elif name.endswith('2_joint'): target[:,i] += (.20 if name.startswith('zarm_l') else -.20)*u
    elif name.endswith('4_joint'): target[:,i] -= .7*u
  return target


def run_scenario(name, schedule, raw, env, policy, out: Path, iteration: int,
                 device: str, seed: int, width: int, height_px: int, preview: bool,
                 smoke_steps: int | None = None):
  arm=raw.action_manager.get_term('upper_body_pose'); arm.set_external_target(None)
  with torch.inference_mode(): raw.reset(seed=seed)
  robot=raw.scene['robot']; twist=raw.command_manager.get_term('twist'); height=raw.command_manager.get_term('base_height')
  reward_cfg=raw.reward_manager.get_term_cfg('track_base_height').params
  feet=reward_cfg['asset_cfg'].site_ids; sole=reward_cfg['ankle_sole_distance']; dt=raw.step_dt
  steps=int(round(sum(s[0] for s in schedule)/dt))
  if steps != 500 or abs(dt-.02)>1e-8: raise ValueError(f'Unexpected duration or control period: {steps}, {dt}')
  steps_to_run = 1 if preview else min(steps, smoke_steps or steps)
  video_dir=out/'videos'; video_dir.mkdir(exist_ok=True)
  final=video_dir/f'{name}.mp4'; encoder=temp=None; records=[]; avg=deque(maxlen=5); resets=0; frames=0
  if not preview: encoder,temp=start_encoder(final,width,height_px)
  try:
    with torch.inference_mode():
      for step in range(steps_to_run):
        t=step*dt; segment,start,cmd,phase=segment_at(schedule,t)
        twist.is_heading_env[:]=False; twist.is_standing_env[:]=False
        twist.vel_command_b[:]=torch.tensor([cmd[:3]],device=device)
        height._squat_target[:]=cmd[3]; height._walk_target[:]=cmd[3]; height._height[:]=cmd[3]
        if name=='06_arm_motion': arm.set_external_target(arm_target(arm,t))
        obs=env.get_observations()
        if not bool(torch.isfinite(obs['actor']).all()): raise FloatingPointError(f'Non-finite observation at {t}')
        act=policy(obs)
        if not bool(torch.isfinite(act).all()): raise FloatingPointError(f'Non-finite action at {t}')
        _,reward,done,_=env.step(act)
        if not bool(torch.isfinite(reward).all()): raise FloatingPointError(f'Non-finite reward at {t}')
        resets+=int(done[0].item())
        if step%2: continue
        lin=robot.data.root_link_lin_vel_b[0,:2].detach().cpu().numpy()
        yaw=float(robot.data.root_link_ang_vel_b[0,2].item())
        measured_h=float((robot.data.root_link_pos_w[0,2]-robot.data.site_pos_w[0,feet,2].min()+sole).item())
        measured=np.array([lin[0],lin[1],yaw,measured_h],dtype=float)
        if not np.isfinite(measured).all(): raise FloatingPointError(f'Non-finite state at {t}')
        avg.append(measured); frame=raw.render()
        if frame is None or frame.shape!=(height_px,width,3): raise ValueError(f'Unexpected frame shape: {getattr(frame,"shape",None)}')
        frame=draw_overlay(frame,iteration,name[3:].replace('_',' ').upper(),t,phase,cmd,np.mean(np.stack(avg),axis=0),resets)
        record={'t_s':round(t,3),'segment':segment,'phase':phase,'cmd_vx_m_s':cmd[0],
          'cmd_vy_m_s':cmd[1],'cmd_yaw_rad_s':cmd[2],'cmd_height_m':cmd[3],
          'actual_vx_m_s':measured[0],'actual_vy_m_s':measured[1],'actual_yaw_rad_s':measured[2],
          'actual_height_m':measured[3],'reset_count':resets,'settled_segment':t>=start+.5}
        arm_commands=arm.traj_pos[0].detach().cpu().numpy()
        arm_actual=robot.data.joint_pos[0,arm.joint_ids].detach().cpu().numpy()
        if not np.isfinite(arm_commands).all() or not np.isfinite(arm_actual).all():
          raise FloatingPointError(f'Non-finite arm state at {t}')
        for i, joint in enumerate(arm.joint_names):
          record[f'cmd_{joint}_rad']=float(arm_commands[i])
          record[f'actual_{joint}_rad']=float(arm_actual[i])
        records.append(record)
        if preview:
          path=out/'preview.png'; Image.fromarray(frame).save(path); print('PREVIEW_READY',path,flush=True); return None
        encoder.stdin.write(np.ascontiguousarray(frame).tobytes()); frames+=1
    encoder.stdin.close(); err=encoder.stderr.read().decode('utf-8','replace'); code=encoder.wait()
    if code: raise RuntimeError(f'ffmpeg exited {code}: {err}')
    expected_frames=(steps_to_run+1)//2
    if frames!=expected_frames: raise RuntimeError(f'Expected {expected_frames} frames, got {frames}')
    temp.replace(final)
    csv_path=video_dir/f'{name}.csv'
    with csv_path.open('w',newline='') as f:
      writer=csv.DictWriter(f,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    summaries=[]
    for i,(duration,vx,vy,yaw,h,label) in enumerate(schedule):
      samples=[r for r in records if r['segment']==i and r['settled_segment']]
      if not samples: continue
      vals=np.array([[r['actual_vx_m_s'],r['actual_vy_m_s'],r['actual_yaw_rad_s'],r['actual_height_m']] for r in samples])
      target=np.array([vx,vy,yaw,h])
      summaries.append({'name':label,'duration_s':duration,'command':target.tolist(),
        'mean_actual':vals.mean(axis=0).tolist(),'mean_abs_error':np.abs(vals-target).mean(axis=0).tolist(),'samples':len(samples)})
    arm_errors=np.array([[abs(r[f'cmd_{j}_rad']-r[f'actual_{j}_rad']) for j in arm.joint_names] for r in records])
    result={'name':name,'video':str(final.relative_to(out)),'measurements':str(csv_path.relative_to(out)),
      'fps':FPS,'frames':frames,'duration_s':frames/FPS,'reset_count':resets,
      'arm_mean_abs_tracking_error_rad':float(arm_errors.mean()),
      'arm_max_abs_tracking_error_rad':float(arm_errors.max()),
      'segments_after_0.5s_settle':summaries}
    print('VIDEO_READY',name,'frames',frames,'resets',resets,flush=True)
    return result
  except BaseException:
    if encoder is not None and encoder.poll() is None:
      if encoder.stdin is not None: encoder.stdin.close()
      encoder.terminate(); encoder.wait(timeout=10)
    raise
  finally:
    arm.set_external_target(None)


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--out-dir',type=Path,required=True)
  p.add_argument('--device',default='cuda:0');p.add_argument('--seed',type=int,default=2026)
  p.add_argument('--width',type=int,default=1280);p.add_argument('--height',type=int,default=720)
  p.add_argument('--preview',action='store_true');p.add_argument('--smoke',action='store_true'); args=p.parse_args()
  if not args.checkpoint.is_file(): p.error('checkpoint does not exist')
  match=re.fullmatch(r'model_(\d+)\.pt',args.checkpoint.name)
  if not match: p.error('checkpoint filename must have form model_<iteration>.pt')
  if args.width<320 or args.height<180 or args.width%2 or args.height%2: p.error('dimensions must be even and at least 320x180')
  if args.preview and args.smoke: p.error('choose either --preview or --smoke')
  iteration=int(match.group(1)); out=args.out_dir.resolve(); out.mkdir(parents=True,exist_ok=True)
  raw=env=None
  try:
    raw,env,runner,policy=make_env(args.checkpoint.resolve(),args.device,args.seed,args.width,args.height)
    onnx_path,parity=export_and_check(runner,policy,env,out,iteration)
    if args.preview:
      run_scenario('01_forward',SCENARIOS['01_forward'],raw,env,policy,out,iteration,args.device,args.seed,args.width,args.height,True)
      return
    selected = {'06_arm_motion': SCENARIOS['06_arm_motion']} if args.smoke else SCENARIOS
    results=[run_scenario(name,schedule,raw,env,policy,out,iteration,args.device,args.seed,args.width,args.height,False,
                          smoke_steps=80 if args.smoke else None) for name,schedule in selected.items()]
    manifest={'created_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'task':TASK,
      'checkpoint':str(args.checkpoint.resolve()),'checkpoint_sha256':sha256(args.checkpoint),
      'checkpoint_iteration':iteration,'actor_onnx':onnx_path.name,'actor_onnx_sha256':sha256(onnx_path),
      'onnx_input':'float32 [1,67]','onnx_output':'float32 [1,13]','onnx_torch_max_abs_error':parity,
      'seed':args.seed,'device':args.device,'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES',''),
      'mode':'one play-config environment, no observation corruption or pushes; other configured randomization remains enabled',
      'arm_motion':'06 uses scripted external smooth targets; the other clips hold the default arms',
      'rendering':'robot collision overlays and shadows are hidden; simulation physics is unchanged',
      'measurement':'body-frame velocities, chest height above sole; on-screen ACT average uses last 5 video frames',
      'policy_dt_s':raw.step_dt,'fps':FPS,'resolution':[args.width,args.height],
      'smoke_only':args.smoke,'videos':results}
    (out/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print('ALL_VIDEOS_READY',len(results),flush=True)
  finally:
    if env is not None: env.close()


if __name__=='__main__':main()
