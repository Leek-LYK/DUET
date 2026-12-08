"""Fixed-distribution, deterministic-policy evaluation for Roban and G1 DUET.

Use only on an explicitly chosen device and checkpoints. Results are written
per seed/checkpoint; they are not the paper's unavailable external evaluator.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.torch import configure_torch_backends
from src.tasks.duet.config.g1_23dof.env_cfgs import pin_duet_full_distribution
from src.tasks.duet.config.roban.env_cfgs import pin_roban_full_distribution

ROBAN_TASK = 'Roban-S22-21Dof-Duet-Flat'
G1_TASK = 'Unitree-G1-23Dof-Duet-Flat'


def sha256(path: Path) -> str:
  digest = hashlib.sha256()
  with path.open('rb') as f:
    for data in iter(lambda: f.read(1024 * 1024), b''):
      digest.update(data)
  return digest.hexdigest()


def evaluate(checkpoint: Path, device: str, n_env: int, steps: int, seed: int, task: str = ROBAN_TASK) -> dict:
  torch.manual_seed(seed)
  cfg = load_env_cfg(task, play=False)
  cfg.seed = seed
  cfg.scene.num_envs = n_env
  cfg.episode_length_s = 20.0
  (pin_roban_full_distribution if task == ROBAN_TASK else pin_duet_full_distribution)(cfg)
  cfg.curriculum = {}
  agent = load_rl_cfg(task)
  raw = ManagerBasedRlEnv(cfg=cfg, device=device)
  env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
  try:
    runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(env, asdict(agent), device=device)
    runner.load(str(checkpoint), load_cfg={'actor': True}, strict=True, map_location=device)
    policy = runner.get_inference_policy(device=device)
    robot = raw.scene['robot']
    foot_ids = raw.reward_manager.get_term_cfg('track_base_height').params['asset_cfg'].site_ids
    body_ids = raw.reward_manager.get_term_cfg('body_orientation_l2').params['asset_cfg'].body_ids
    sole_distance = raw.reward_manager.get_term_cfg('track_base_height').params['ankle_sole_distance']
    falls = torch.zeros(n_env, device=device)
    totals = {k: 0.0 for k in ('vxy', 'yaw', 'height', 'tilt', 'arm_error', 'arm_speed', 'hard_contact')}
    max_self_contact_force = 0.0
    valid_count = 0
    slip_total = 0.0
    slip_count = 0
    jitter_total = 0.0
    jitter_count = 0
    prev_action = prev2_action = None
    prev_done = torch.zeros(n_env, dtype=torch.bool, device=device)
    prev2_done = prev_done.clone()
    obs = env.get_observations()
    expected_obs = 67 if task == ROBAN_TASK else 71
    if obs['actor'].shape != (n_env, expected_obs) or env.num_actions != 13:
      raise ValueError(f'Unexpected policy contract: {obs["actor"].shape}, {env.num_actions} actions')
    with torch.inference_mode():
      for step in range(steps):
        actions = policy(obs)
        if not bool(torch.isfinite(actions).all()):
          raise FloatingPointError(f'Non-finite action at evaluation step {step}')
        obs, reward, dones, _ = env.step(actions)
        if not bool(torch.isfinite(obs['actor']).all() and torch.isfinite(reward).all()):
          raise FloatingPointError(f'Non-finite observation or reward at evaluation step {step}')
        falls += raw.termination_manager.get_term('fell_over').float()
        valid = (~dones.bool()).float()
        count = int(valid.sum().item())
        if prev2_action is not None:
          jitter_mask = valid.bool() & ~prev_done & ~prev2_done
          if bool(jitter_mask.any()):
            jitter = (actions - 2 * prev_action + prev2_action).abs().mean(dim=1)
            if not bool(torch.isfinite(jitter).all()):
              raise FloatingPointError(f'Non-finite action jitter at evaluation step {step}')
            jitter_total += float(jitter[jitter_mask].sum().item())
            jitter_count += int(jitter_mask.sum().item())
        prev2_action, prev_action = prev_action, actions.clone()
        prev2_done, prev_done = prev_done, dones.bool().clone()
        if not count:
          continue
        twist = raw.command_manager.get_command('twist')
        lin = robot.data.root_link_lin_vel_b
        ang = robot.data.root_link_ang_vel_b
        target_h = raw.command_manager.get_command('base_height')[:, 0]
        actual_h = (robot.data.root_link_pos_w[:, 2]
                    - robot.data.site_pos_w[:, foot_ids, 2].min(1).values + sole_distance)
        gravity = quat_apply_inverse(robot.data.body_link_quat_w[:, body_ids, :].squeeze(1),
                                     robot.data.gravity_vec_w)
        arm = raw.action_manager.get_term('upper_body_pose')
        arm_error = (arm.traj_pos - robot.data.joint_pos[:, arm.joint_ids]).abs().mean(dim=1)
        arm_speed = arm.traj_vel.abs().mean(dim=1)
        force_history = raw.scene['self_collision'].data.force_history
        if force_history is None:
          raise RuntimeError('Self-collision force history is unavailable')
        peak_force = torch.linalg.vector_norm(force_history, dim=-1).amax(dim=(1, 2))
        if not bool(torch.isfinite(peak_force).all()):
          raise FloatingPointError(f'Non-finite self-contact force at evaluation step {step}')
        contacts = raw.scene['feet_ground_contact'].data.found
        if contacts is None:
          raise RuntimeError('Foot-contact observations are unavailable')
        in_contact = contacts > 0
        foot_speed = torch.linalg.vector_norm(robot.data.site_lin_vel_w[:, foot_ids, :2], dim=-1)
        if foot_speed.shape != in_contact.shape or not bool(torch.isfinite(foot_speed).all()):
          raise RuntimeError(f'Invalid foot-contact/velocity data at evaluation step {step}')
        contact_mask = valid.bool() & in_contact.any(dim=1)
        if bool(contact_mask.any()):
          slip = (foot_speed * in_contact.float()).sum(dim=1) / in_contact.sum(dim=1).clamp(min=1)
          slip_total += float(slip[contact_mask].sum().item())
          slip_count += int(contact_mask.sum().item())
        metrics = {
          'vxy': torch.linalg.vector_norm(twist[:, :2] - lin[:, :2], dim=1),
          'yaw': (twist[:, 2] - ang[:, 2]).abs(),
          'height': (target_h - actual_h).abs(),
          'tilt': torch.acos((-gravity[:, 2]).clamp(-1, 1)),
          'arm_error': arm_error,
          'arm_speed': arm_speed,
          'hard_contact': (peak_force > 50.0).float(),
        }
        for key, value in metrics.items():
          if not bool(torch.isfinite(value).all()):
            raise FloatingPointError(f'Non-finite {key} at evaluation step {step}')
          totals[key] += float((value * valid).sum().item())
        max_self_contact_force = max(max_self_contact_force, float((peak_force * valid).max().item()))
        valid_count += count
    if valid_count == 0:
      raise RuntimeError('No valid evaluation observations')
    env_minutes = n_env * steps * raw.step_dt / 60.0
    count_falls = int(falls.sum().item())
    result = {
      'task': task, 'checkpoint': str(checkpoint.resolve()), 'checkpoint_sha256': sha256(checkpoint),
      'seed': seed, 'num_envs': n_env, 'steps': steps, 'policy_dt_s': raw.step_dt,
      'environment_minutes': env_minutes, 'valid_samples': valid_count,
      'fall_events': count_falls, 'envs_with_falls': int((falls > 0).sum().item()),
      'falls_per_env_min': count_falls / env_minutes,
      'vxy_err_m_s': totals['vxy'] / valid_count,
      'yaw_err_rad_s': totals['yaw'] / valid_count,
      'height_err_m': totals['height'] / valid_count,
      'torso_tilt_deg': math.degrees(totals['tilt'] / valid_count),
      'arm_target_tracking_mae_rad': totals['arm_error'] / valid_count,
      'arm_target_speed_rad_s': totals['arm_speed'] / valid_count,
      'self_contact_over_50n_env_step_fraction': totals['hard_contact'] / valid_count,
      'max_self_contact_force_n': max_self_contact_force,
      'self_contact_sensor_slots': raw.scene['self_collision'].cfg.num_slots,
      'self_contact_metric_scope': 'One configured contact slot and four-substep force history; not a complete count of all simultaneous self-contacts.',
      'foot_slip_speed_m_s': slip_total / slip_count if slip_count else None,
      'foot_slip_valid_env_steps': slip_count,
      'action_second_difference_mean': jitter_total / jitter_count if jitter_count else None,
      'action_second_difference_valid_env_steps': jitter_count,
    }
    result['score'] = (10 * result['falls_per_env_min'] + result['vxy_err_m_s']
                       + .5 * result['yaw_err_rad_s'] + result['height_err_m'])
    return result
  finally:
    env.close()


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument('--checkpoint', type=Path, nargs='+', required=True)
  p.add_argument('--task', choices=[ROBAN_TASK, G1_TASK], default=ROBAN_TASK)
  p.add_argument('--num-envs', type=int, default=1024)
  p.add_argument('--steps', type=int, default=1000)
  p.add_argument('--seed', type=int, nargs='+', default=[0, 1])
  p.add_argument('--device', default='cuda:0')
  p.add_argument('--out', type=Path, required=True)
  args = p.parse_args()
  if args.num_envs < 1 or args.steps < 1:
    p.error('num-envs and steps must be positive')
  for path in args.checkpoint:
    if not path.is_file():
      p.error(f'checkpoint does not exist: {path}')
  configure_torch_backends()
  torch.set_num_threads(1)
  results = []
  args.out.parent.mkdir(parents=True, exist_ok=True)
  for checkpoint in args.checkpoint:
    for seed in args.seed:
      row = evaluate(checkpoint, args.device, args.num_envs, args.steps, seed, args.task)
      results.append(row)
      print('EVALUATED', json.dumps(row, ensure_ascii=False), flush=True)
      payload = {'created_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                 'protocol': f'{args.task} full task distribution, observation noise and pushes enabled; deterministic actor; terminated steps excluded from errors.',
                 'results': results}
      tmp = args.out.with_suffix(args.out.suffix + '.tmp')
      tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
      tmp.replace(args.out)


if __name__ == '__main__':
  main()
