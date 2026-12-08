"""One nominal playback with fixed 20 ms motor delay and measured speed."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess

from roban_joint_tracking_render import select_egl


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--checkpoint', type=Path, required=True)
  p.add_argument('--out', type=Path, required=True)
  args = p.parse_args()
  select_egl()
  import numpy as np
  import torch
  from PIL import Image, ImageDraw, ImageFont
  import src.tasks
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
  from mjlab.utils.torch import configure_torch_backends
  from src.tasks.duet.config.roban.joint_tracking_delay import TASK
  from roban_joint_tracking_evaluate import reference
  configure_torch_backends()
  torch.set_num_threads(1)
  args.out.mkdir(parents=True, exist_ok=True)
  cfg = load_env_cfg(TASK)
  cfg.scene.num_envs = 1
  cfg.seed = 2026
  cfg.episode_length_s = 30.
  cfg.observations['actor'].enable_corruption = False
  cfg.events = {k: v for k, v in cfg.events.items()
                if k in ('reset_base', 'reset_robot_joints', 'motor_target_delay')}
  cfg.events['motor_target_delay'].params['lag_range'] = (4, 4)
  cfg.sim.nan_guard.output_dir = str(args.out / 'nan_dumps')
  for actuator in cfg.scene.entities['robot'].articulation.actuators:
    actuator.delay_min_lag = actuator.delay_max_lag = 4
  twist_cfg = cfg.commands['twist']
  twist_cfg.heading_command = False
  twist_cfg.ranges.heading = None
  twist_cfg.rel_heading_envs = twist_cfg.rel_standing_envs = 0.
  twist_cfg.resampling_time_range = (1e9, 1e9)
  cfg.commands['base_height'].resampling_time_range = (1e9, 1e9)
  for command in cfg.commands.values():
    command.debug_vis = False
  cfg.viewer.width = 960
  cfg.viewer.height = 540
  cfg.viewer.distance = 3.2
  cfg.viewer.elevation = -15.
  cfg.viewer.azimuth = 125.
  cfg.viewer.max_extra_envs = 0
  cfg.viewer.enable_shadows = False
  raw = ManagerBasedRlEnv(cfg=cfg, device='cuda:0', render_mode='rgb_array')
  env = RslRlVecEnvWrapper(raw)
  rl = load_rl_cfg(TASK)
  runner = load_runner_cls(TASK)(env, asdict(rl), device='cuda:0')
  runner.load(str(args.checkpoint), load_cfg={'actor': True}, strict=True, map_location='cuda:0')
  policy = runner.get_inference_policy(device='cuda:0')
  model = raw._offline_renderer._model
  for i in range(model.ngeom):
    if '_collision_' in (model.geom(i).name or ''):
      model.geom_rgba[i, 3] = 0
  robot = raw.scene['robot']
  arm = raw.action_manager.get_term('upper_body_pose')
  twist = raw.command_manager.get_term('twist')
  height = raw.command_manager.get_term('base_height')
  rng = np.random.default_rng(93037)
  phases = torch.tensor(rng.uniform(0, 2*np.pi, (1,8)), device='cuda:0', dtype=torch.float32)
  frequencies = torch.tensor(rng.uniform(.10, .28, (1,8)), device='cuda:0', dtype=torch.float32)
  font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf', 20)
  video = args.out / 'roban_26000_vx1p1_delay20ms.mp4'
  if video.exists():
    raise FileExistsError(video)
  encoder = subprocess.Popen(['/usr/bin/ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo',
    '-pix_fmt', 'rgb24', '-s', '960x540', '-r', '25', '-i', '-', '-an', '-c:v', 'libx264',
    '-preset', 'veryfast', '-threads', '2', '-crf', '20', '-pix_fmt', 'yuv420p',
    '-movflags', '+faststart', str(video)], stdin=subprocess.PIPE)
  rows = []
  try:
    with torch.inference_mode():
      for step in range(1000):
        t = step * raw.step_dt
        vx = 1.1 * .5 * (1 - np.cos(np.pi * min(t, 1.)))
        twist.vel_command_b[:] = torch.tensor([vx, 0., 0.], device=raw.device)
        twist.is_heading_env[:] = twist.is_standing_env[:] = False
        height._squat_target[:] = height._walk_target[:] = height._height[:] = .74
        arm.set_external_target(reference(arm, t, phases, frequencies))
        action = policy(env.get_observations())
        _, reward, done, _ = env.step(action)
        assert torch.isfinite(reward).all() and torch.isfinite(action).all()
        assert all(int(a._delay_buffers['position'].current_lags[0]) == 4 for a in robot.actuators)
        b = robot.data.root_link_lin_vel_b[0].cpu().numpy()
        w = robot.data.root_link_lin_vel_w[0].cpu().numpy()
        pos = robot.data.root_link_pos_w[0].cpu().numpy()
        rows.append([t + .02, vx, *b, *w, *pos, int(done[0])])
        if step % 2 == 0:
          image = Image.fromarray(raw.render())
          draw = ImageDraw.Draw(image, 'RGBA')
          draw.rectangle((0,0,960,112), fill=(5,10,20,220))
          draw.text((12,8), 'ROBAN model_26000 | FIXED MOTOR TARGET DELAY: 20 ms', font=font, fill='white')
          draw.text((12,36), f't={t+.02:5.2f}s  command vx={vx:+.2f} m/s | height=0.740 m', font=font, fill=(100,220,255))
          recent = np.asarray(rows)[-50:,2].mean()
          draw.text((12,64), f'actual vx={b[0]:+.3f} | 1s mean={recent:+.3f} m/s', font=font, fill=(255,220,120))
          draw.text((12,88), f'actual vy={b[1]:+.3f} m/s | falls/resets={int(np.asarray(rows)[:,-1].sum())}', font=font, fill='white')
          encoder.stdin.write(np.asarray(image).tobytes())
        if step % 100 == 0:
          print('STEP', step, 'vx', float(b[0]), flush=True)
    encoder.stdin.close()
    assert encoder.wait() == 0
  finally:
    if encoder.poll() is None:
      encoder.kill()
      encoder.wait()
    env.close()
  data = np.asarray(rows)
  columns = ['time_s','command_vx','vx_body','vy_body','vz_body','vx_world','vy_world','vz_world','x_world','y_world','z_world','done']
  np.savetxt(args.out/'speed_trace.csv', data, delimiter=',', header=','.join(columns), comments='')
  steady = data[data[:,0] > 5.]
  report = {'checkpoint':str(args.checkpoint.resolve()),
    'checkpoint_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    'video':str(video.resolve()),'seconds':20,'seed':2026,'fixed_motor_delay_ms':20,
    'command_vx_m_s':1.1,'steady_window_s':[5,20],
    'mean_body_vx_m_s':float(steady[:,2].mean()),'std_body_vx_m_s':float(steady[:,2].std()),
    'body_vx_p05_p95_m_s':np.percentile(steady[:,2],[5,95]).tolist(),
    'mean_world_vx_m_s':float(steady[:,5].mean()),
    'world_x_displacement_speed_m_s':float((data[-1,8]-data[249,8])/15.),
    'speed_error_m_s':float(steady[:,2].mean()-1.1),'resets':int(data[:,-1].sum()),
    'scope':'One nominal MuJoCo/mjlab rollout, ground-truth base_link velocity; moving arms, no pushes/payload/noise. Not a multi-seed benchmark or hardware measurement.'}
  (args.out/'report.json').write_text(json.dumps(report, indent=2))
  print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
  main()
