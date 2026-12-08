"""Verify curriculum endpoints, isolation, source-state parity and bounded PPO."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch
import src.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from roban_joint_tracking_delay_validate import assert_same
from src.assets.robots.roban import JOINTS
from src.tasks.duet.config.roban.joint_tracking_strong_dr import (
  TASK, START_STEP, AMP_ARMATURE, progress,
)


def force_hardest(env, env_ids, start_step=START_STEP):
  del start_step
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  terrain = env.scene.terrain
  terrain.terrain_levels[env_ids] = 9
  terrain.env_origins[env_ids] = terrain.terrain_origins[9, terrain.terrain_types[env_ids]]


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--checkpoint', type=Path, required=True)
  p.add_argument('--out', type=Path, required=True)
  args = p.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  torch.set_num_threads(4)
  cfg = load_env_cfg(TASK)
  old_cfg = load_env_cfg('Roban-S22-JointTracking-V2-Delay-Flat')
  # This experiment changes dynamics and reset/terrain distribution only.
  for field in ('actions', 'observations', 'rewards', 'commands'):
    left = {k: asdict(v) for k, v in getattr(cfg, field).items()}
    right = {k: asdict(v) for k, v in getattr(old_cfg, field).items()}
    assert_same(left, right)
  cfg.scene.num_envs = 64
  cfg.seed = 11
  cfg.sim.nan_guard.output_dir = str(args.out / 'nan_dumps')
  raw = ManagerBasedRlEnv(cfg=cfg, device='cuda:0')
  env = RslRlVecEnvWrapper(raw)
  robot = raw.scene['robot']
  assert tuple(robot.joint_names) == JOINTS, robot.joint_names
  ctrl = torch.cat([a.global_ctrl_ids for a in robot.actuators])
  dofs = torch.tensor([int(raw.sim.mj_model.jnt_dofadr[raw.sim.mj_model.joint('robot/' + n).id])
                       for n in JOINTS], device=raw.device)
  kp_default = raw.sim.get_default_field('actuator_gainprm')[ctrl, 0]
  kd_default = -raw.sim.get_default_field('actuator_biasprm')[ctrl, 2]
  baseline = torch.tensor([AMP_ARMATURE[n] for n in JOINTS], device=raw.device)
  rows = []
  with torch.no_grad():
    for relative in (0, 500, 2000, 5000, 8000):
      raw.common_step_counter = START_STEP + relative * 24
      env.reset()
      _, strength, cap = progress(raw)
      kp = raw.sim.model.actuator_gainprm[:, ctrl, 0] / kp_default
      kd = -raw.sim.model.actuator_biasprm[:, ctrl, 2] / kd_default
      armature = raw.sim.model.dof_armature[:, dofs]
      nominal = (1 - strength) * .003 + strength * baseline
      ratio = armature / nominal
      assert kp.min() >= 1 - .2 * strength - 1e-5 and kp.max() <= 1 + .2 * strength + 1e-5
      assert kd.min() >= 1 - .2 * strength - 1e-5 and kd.max() <= 1 + .2 * strength + 1e-5
      assert ratio.min() >= 1 - .5 * strength - 1e-5 and ratio.max() <= 1 + .5 * strength + 1e-5
      assert raw.scene.terrain.terrain_levels.max() <= cap
      origins = raw.scene.terrain.terrain_origins[
        raw.scene.terrain.terrain_levels, raw.scene.terrain.terrain_types]
      assert torch.equal(raw.scene.env_origins, origins)
      expected_z = origins[:, 2] + .765
      assert torch.allclose(robot.data.root_link_pos_w[:, 2], expected_z, atol=1e-5)
      pos = robot.data.joint_pos
      default = robot.data.default_joint_pos
      mask = default.abs() > 1e-6
      scales = pos[mask] / default[mask]
      assert scales.min() >= 1 - .5 * strength - 1e-5
      assert scales.max() <= 1 + .5 * strength + 1e-5
      assert robot.data.root_link_lin_vel_w.abs().max() <= .3 * strength + 1e-5
      assert torch.all(robot.data.root_link_lin_vel_w == 0) if strength == 0 else True
      if strength == 1:
        assert (kp - kd).abs().max() > .05
        assert ratio.min() < .6 and ratio.max() > 1.4
      rows.append({'relative_iteration':relative, 'strength':strength, 'terrain_cap':cap,
        'kp_min_max':[float(kp.min()), float(kp.max())],
        'kd_min_max':[float(kd.min()), float(kd.max())],
        'armature_ratio_min_max':[float(ratio.min()), float(ratio.max())],
        'terrain_level_histogram':torch.bincount(raw.scene.terrain.terrain_levels, minlength=10).tolist(),
        'joint_scale_min_max':[float(scales.min()),float(scales.max())]})
    # Changing one environment may not resample physics or move other robots.
    arm_before = raw.sim.model.dof_armature.clone()
    kp_before = raw.sim.model.actuator_gainprm.clone()
    origin_before = raw.scene.env_origins.clone()
    raw._reset_idx(torch.tensor([0], device=raw.device))
    assert torch.equal(arm_before[1:], raw.sim.model.dof_armature[1:])
    assert torch.equal(kp_before[1:], raw.sim.model.actuator_gainprm[1:])
    assert torch.equal(origin_before[1:], raw.scene.env_origins[1:])
    # Force every non-flat family onto the hardest row for finite rollout.
    term = raw.event_manager.get_term_cfg('terrain_assignment')
    standard_reset = term.func
    term.func = force_hardest
    env.reset()
    assert (raw.scene.terrain.terrain_levels == 9).all()
    for _ in range(40):
      obs, reward, done, _ = env.step(torch.zeros(64, 21, device=raw.device))
      assert torch.isfinite(reward).all() and all(torch.isfinite(v).all() for v in obs.values())
    term.func = standard_reset
  rl = load_rl_cfg(TASK)
  rl.seed = 11
  runner = load_runner_cls(TASK)(env, asdict(rl), str(args.out / 'ppo'), device='cuda:0')
  source = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
  runner.load(str(args.checkpoint), map_location='cuda:0')
  for key, value in runner.alg.save().items():
    assert_same(source[key], value)
  assert raw.common_step_counter == START_STEP and runner.current_learning_iteration == 28000
  assert env.get_observations()['actor'].shape == (64, 91)
  assert env.get_observations()['critic'].shape == (64, 114)
  with torch.inference_mode():
    env.reset()
  runner.current_learning_iteration = 28001
  runner.learn(num_learning_iterations=2, init_at_random_ep_len=True)
  assert raw.common_step_counter == START_STEP + 48
  # Exercise PPO on the final distribution too; validation-only jump in time.
  raw.common_step_counter = START_STEP + 8000 * 24
  with torch.inference_mode():
    env.reset()
  runner.current_learning_iteration = 36001
  runner.learn(num_learning_iterations=2, init_at_random_ep_len=True)
  for network in (runner.alg.actor, runner.alg.critic):
    assert all(torch.isfinite(p).all() for p in network.parameters())
  report = {'status':'passed', 'task':TASK, 'source_checkpoint':str(args.checkpoint.resolve()),
    'source_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    'num_envs':64, 'ppo_updates':4, 'stages':rows,
    'unchanged_reward_observation_action_command_configs':True,
    'full_learning_state_restore':'exact tensor equality', 'per_environment_reset_isolation':'passed',
    'terrain_hfields':int(raw.sim.mj_model.nhfield),
    'scope':'Endpoint mechanics and four PPO updates, not a performance benchmark.'}
  (args.out / 'validation.json').write_text(json.dumps(report, indent=2))
  print('VALIDATION_PASSED', json.dumps(report), flush=True)
  env.close()


if __name__ == '__main__':
  main()
