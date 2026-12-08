"""Record joint policy/reference tracking with synchronized traces and video.

Run with CUDA_VISIBLE_DEVICES=7 MUJOCO_GL=egl. EGL is mapped to the CUDA
visible device via EGL_CUDA_DEVICE_NV before the renderer is constructed.
"""
import argparse
from collections import deque
import ctypes as c
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess


def select_egl():
  lib=c.CDLL('libEGL.so.1');lib.eglGetProcAddress.restype=c.c_void_p
  query=c.CFUNCTYPE(c.c_uint,c.c_int,c.POINTER(c.c_void_p),c.POINTER(c.c_int))(lib.eglGetProcAddress(b'eglQueryDevicesEXT'))
  attr=c.CFUNCTYPE(c.c_uint,c.c_void_p,c.c_int,c.POINTER(c.c_long))(lib.eglGetProcAddress(b'eglQueryDeviceAttribEXT'))
  devices=(c.c_void_p*32)();count=c.c_int();query(32,devices,c.byref(count))
  for i in range(count.value):
    value=c.c_long(-1)
    if attr(devices[i],0x323A,c.byref(value)) and value.value==0:
      os.environ['MUJOCO_EGL_DEVICE_ID']=str(i)
      return i
  raise RuntimeError('No EGL device maps to CUDA-visible device 0')


def main():
  p=argparse.ArgumentParser(description=__doc__)
  p.add_argument('--checkpoint',type=Path,required=True)
  p.add_argument('--out',type=Path,required=True)
  p.add_argument('--scenario',nargs='+',default=['stand_arms','forward_arms','low_walk_arms','deep_squat_arms'])
  p.add_argument('--seconds',type=float,default=10.)
  p.add_argument('--seed',type=int,default=2026)
  p.add_argument('--task',default='Roban-S22-JointTracking-Flat',choices=['Roban-S22-JointTracking-Flat','Roban-S22-JointTracking-V2-Flat'])
  args=p.parse_args()
  if args.seconds<=0 or not args.checkpoint.is_file():p.error('Invalid checkpoint or duration')
  egl=select_egl()
  import numpy as np
  import torch
  from PIL import Image,ImageDraw,ImageFont
  from roban_joint_tracking_evaluate import JOINT_TASK,SCENARIOS,make_env,reference,digest
  from mjlab.utils.torch import configure_torch_backends
  if not all(s in SCENARIOS for s in args.scenario):p.error('Unknown scenario')
  configure_torch_backends();torch.set_num_threads(1)
  args.out.mkdir(parents=True,exist_ok=True)
  font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf',12)
  bold=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',15)
  raw,env,policy=make_env(args.checkpoint,args.task,1,args.seed,args.seconds,False,'cuda:0',render=True)
  render_model=raw._offline_renderer._model
  for i in range(render_model.ngeom):
    if '_collision_' in (render_model.geom(i).name or ''):render_model.geom_rgba[i,3]=0
  try:
    robot=raw.scene['robot'];arm=raw.action_manager.get_term('upper_body_pose')
    twist=raw.command_manager.get_term('twist');height=raw.command_manager.get_term('base_height')
    params=raw.reward_manager.get_term_cfg('track_base_height').params
    feet=params['asset_cfg'].site_ids;sole=params['ankle_sole_distance']
    dt=raw.step_dt;steps=round(args.seconds/dt);assert abs(dt-.02)<1e-8
    rng=np.random.default_rng(args.seed+91011)
    phases=torch.tensor(rng.uniform(0,2*np.pi,(1,8)),device='cuda:0',dtype=torch.float32)
    frequencies=torch.tensor(rng.uniform(.10,.28,(1,8)),device='cuda:0',dtype=torch.float32)
    results=[]
    for scenario in args.scenario:
      with torch.inference_mode():raw.reset(seed=args.seed)
      final=args.out/(scenario+'.mp4');temp=args.out/(scenario+'.partial.mp4')
      if final.exists():raise FileExistsError(final)
      encoder=subprocess.Popen(['/usr/bin/ffmpeg','-hide_banner','-loglevel','error','-y',
        '-f','rawvideo','-pix_fmt','rgb24','-s','640x360','-r','25','-i','-',
        '-an','-c:v','libx264','-preset','veryfast','-threads','2','-crf','20',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(temp)],stdin=subprocess.PIPE,stderr=subprocess.PIPE)
      arrays={k:[] for k in ['observations','actions','reference_q','reference_dq','actual_q',
                             'actual_dq','pd_targets','command','measured_command','done']}
      chart=deque(maxlen=100);frames=0;resets=0;prev_ref=arm.default_pose.clone()
      try:
        with torch.inference_mode():
          for step in range(steps):
            t=step*dt;ramp=.5*(1-np.cos(np.pi*min(t,1.)))
            cmd=torch.tensor(SCENARIOS[scenario],device='cuda:0')
            cmd[:3]*=ramp;cmd[3]=.765+ramp*(cmd[3]-.765)
            twist.vel_command_b[:]=cmd[:3];twist.is_heading_env[:]=False;twist.is_standing_env[:]=False
            height._squat_target[:]=cmd[3];height._walk_target[:]=cmd[3];height._height[:]=cmd[3]
            qref=reference(arm,t,phases,frequencies);dqref=(qref-prev_ref)/dt;prev_ref=qref.clone()
            arm.set_external_target(qref)
            obs=env.get_observations();action=policy(obs)
            assert torch.isfinite(obs['actor']).all() and torch.isfinite(action).all()
            _,reward,done,_=env.step(action)
            assert torch.isfinite(reward).all()
            resets+=int(done[0])
            q=robot.data.joint_pos[0].cpu().numpy();dq=robot.data.joint_vel[0].cpu().numpy()
            measured=torch.cat((robot.data.root_link_lin_vel_b[0,:2],robot.data.root_link_ang_vel_b[0,2:3],
              (robot.data.root_link_pos_w[:,2]-robot.data.site_pos_w[:,feet,2].min(1).values+sole)))
            values={'observations':obs['actor'][0].cpu().numpy(),'actions':action[0].cpu().numpy(),
              'reference_q':qref[0].cpu().numpy(),'reference_dq':dqref[0].cpu().numpy(),
              'actual_q':q,'actual_dq':dq,'pd_targets':robot.data.joint_pos_target[0].cpu().numpy(),
              'command':cmd.cpu().numpy(),'measured_command':measured.cpu().numpy(),'done':bool(done[0])}
            for key,value in values.items():arrays[key].append(np.array(value,copy=True))
            error=float(np.abs(q[13:]-values['reference_q']).mean())
            chart.append((float(values['reference_q'][0]),float(q[13])))
            if step%2:continue
            rgb=raw.render();assert rgb is not None and rgb.shape==(360,640,3)
            image=Image.fromarray(rgb);draw=ImageDraw.Draw(image,'RGBA')
            draw.rectangle((0,0,640,83),fill=(5,10,20,220))
            draw.text((10,6),f'ROBAN JOINT 21 DoF | {args.checkpoint.stem} | {scenario}',font=bold,fill='white')
            draw.text((10,30),f't={t:4.2f}s  cmd vx={float(cmd[0]):+.2f} vy={float(cmd[1]):+.2f} yaw={float(cmd[2]):+.2f} h={float(cmd[3]):.3f}',font=font,fill=(110,225,255))
            draw.text((10,48),f'actual vx={float(measured[0]):+.2f} vy={float(measured[1]):+.2f} yaw={float(measured[2]):+.2f} h={float(measured[3]):.3f}',font=font,fill=(255,215,130))
            draw.text((10,65),f'8-arm joint MAE={error:.3f} rad | resets={resets}',font=font,fill=(255,100,90) if resets else (220,240,220))
            draw.rectangle((10,283,265,351),fill=(5,10,20,210))
            draw.text((15,285),'L1 ref(cyan) / actual(yellow)',font=font,fill='white')
            for j,color in [(0,(80,220,255)),(1,(255,210,80))]:
              points=[(15+2.4*i,333+18*np.clip(item[j],-1.7,.9)) for i,item in enumerate(chart)]
              if len(points)>1:draw.line(points,fill=color,width=2)
            encoder.stdin.write(np.asarray(image).tobytes());frames+=1
        encoder.stdin.close();stderr=encoder.stderr.read().decode();code=encoder.wait()
        if code:raise RuntimeError(stderr)
        temp.replace(final)
      except BaseException:
        if encoder.poll() is None:encoder.kill();encoder.wait()
        raise
      arrays={k:np.stack(v) for k,v in arrays.items()}
      np.savez_compressed(args.out/(scenario+'_trace.npz'),**arrays)
      subprocess.run(['/usr/bin/ffmpeg','-v','error','-i',str(final),'-f','null','-'],check=True,stdout=subprocess.DEVNULL)
      info=json.loads(subprocess.check_output(['/usr/bin/ffprobe','-v','error','-select_streams','v:0',
        '-show_entries','stream=nb_frames,width,height,r_frame_rate','-of','json',str(final)]))['streams'][0]
      assert int(info['nb_frames'])==frames and info['r_frame_rate']=='25/1'
      results.append({'scenario':scenario,'seconds':steps*dt,'frames':frames,'resets':resets,
        'file':str(final.resolve()),'sha256':digest(final),'trace':scenario+'_trace.npz',
        'mean_upper_joint_mae_rad':float(np.abs(arrays['actual_q'][:,13:]-arrays['reference_q']).mean())})
      print('VIDEO',json.dumps(results[-1]),flush=True)
    manifest={'created_at':datetime.now().astimezone().isoformat(),'checkpoint':str(args.checkpoint.resolve()),
      'task':args.task,
      'checkpoint_sha256':digest(args.checkpoint),'physical_gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),
      'egl_device_index':egl,'seed':args.seed,'scope':'Nominal deterministic playback; inspect resets. Short validation recordings do not establish performance.',
      'results':results}
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2))
  finally:env.close()


if __name__=='__main__':main()
