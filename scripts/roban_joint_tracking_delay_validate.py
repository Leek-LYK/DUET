"""Bounded checks of motor-loop delay, reset isolation and full PPO resume."""
import argparse
from dataclasses import asdict
import json
import hashlib
from pathlib import Path

import torch
import src.tasks
from mjlab.actuator import BuiltinPositionActuatorCfg, DelayedActuator
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from src.tasks.duet.config.roban.joint_tracking_delay import TASK


def assert_same(left, right):
  if isinstance(left, torch.Tensor):
    assert torch.equal(left.cpu(), right.cpu())
  elif isinstance(left, dict):
    assert left.keys() == right.keys()
    for key in left:
      assert_same(left[key], right[key])
  elif isinstance(left, (list, tuple)):
    assert len(left) == len(right)
    for a, b in zip(left, right):
      assert_same(a, b)
  else:
    assert left == right


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--checkpoint', type=Path, required=True)
  parser.add_argument('--out', type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  torch.set_num_threads(4)
  cfg = load_env_cfg(TASK)
  original = load_env_cfg('Roban-S22-JointTracking-V2-Flat')
  assert all(isinstance(a, BuiltinPositionActuatorCfg)
             for a in original.scene.entities['robot'].articulation.actuators)
  assert original.commands['twist'].ranges.lin_vel_x == (-1., 1.)
  assert cfg.commands['twist'].ranges.lin_vel_x == (-1., 1.1)
  for axis in ('lin_vel_y', 'ang_vel_z', 'heading'):
    assert getattr(cfg.commands['twist'].ranges, axis) == getattr(original.commands['twist'].ranges, axis)
  for a, b in zip(cfg.scene.entities['robot'].articulation.actuators,
                  original.scene.entities['robot'].articulation.actuators):
    assert_same(asdict(a.base_cfg), asdict(b))
  cfg.scene.num_envs = 64
  cfg.seed = 11
  cfg.sim.nan_guard.output_dir = str(args.out / 'nan_dumps')
  raw = ManagerBasedRlEnv(cfg, device='cuda:0')
  env = RslRlVecEnvWrapper(raw)
  assert raw.physics_dt == .005 and raw.cfg.decimation == 4 and raw.step_dt == .02
  assert env.num_actions == 21 and env.get_observations()['actor'].shape == (64, 91)
  robot = raw.scene['robot']
  actuators = robot.actuators
  assert len(actuators) == 21 and all(isinstance(a, DelayedActuator) for a in actuators)
  random_lags = actuators[0]._delay_buffers['position'].current_lags.clone()
  assert set(random_lags.tolist()) == set(range(5))
  for a in actuators:
    assert torch.equal(a._delay_buffers['position'].current_lags, random_lags)
  lags = torch.arange(64, device=raw.device) % 5
  joints = torch.arange(21, device=raw.device)[None, :] * .01
  ctrl_ids = torch.cat([a.global_ctrl_ids for a in actuators])
  with torch.no_grad():
    for a in actuators:
      a.reset()
      a.set_lags(lags)
    # A 50 Hz policy changes its target once every four 200 Hz physics steps.
    # Check actual simulator ctrl, including within-policy-step arrival times.
    delay_error = 0.
    for step in range(13):
      raw._sim_step_counter += 1
      target = torch.full((64, 21), float(step // 4), device=raw.device) + joints
      robot.set_joint_position_target(target)
      raw.scene.write_data_to_sim()
      expected = ((step - lags).clamp_min(0) // 4)[:, None] + joints
      error = float((raw.sim.data.ctrl[:, ctrl_ids] - expected).abs().max())
      delay_error = max(delay_error, error)
      assert error < 1e-6, (step, error)
    # Reset only some rows: no stale target may leak across episodes, while
    # untouched rows must retain both lag and target history.
    ids = torch.tensor([0, 4, 7], device=raw.device)
    raw._reset_idx(ids)
    for a in actuators:
      current = a._delay_buffers['position'].current_lags
      assert torch.equal(current[ids], actuators[0]._delay_buffers['position'].current_lags[ids])
    target = torch.full((64, 21), 9., device=raw.device) + joints
    robot.set_joint_position_target(target)
    # A non-physics reset flush must not advance untouched rows at all.
    before = raw.sim.data.ctrl[:, ctrl_ids].clone()
    raw.scene.write_data_to_sim()
    expected = before.clone()
    expected[ids] = target[ids]
    assert torch.allclose(raw.sim.data.ctrl[:, ctrl_ids], expected, atol=1e-6)
    raw._sim_step_counter += 1
    raw.scene.write_data_to_sim()
    expected = torch.where((lags == 0)[:, None], target,
                           ((13 - lags).clamp_min(0) // 4)[:, None] + joints)
    expected[ids] = target[ids]
    assert torch.allclose(raw.sim.data.ctrl[:, ctrl_ids], expected, atol=1e-6)
  env.reset()
  rl = load_rl_cfg(TASK)
  rl.initial_actor_checkpoint = None
  rl.seed = 11
  rl.save_interval = 1000
  runner = load_runner_cls(TASK)(env, asdict(rl), str(args.out / 'ppo'), device='cuda:0')
  saved = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
  runner.load(str(args.checkpoint), map_location='cuda:0')
  for key, value in runner.alg.save().items():
    assert_same(saved[key], value)
  assert runner.current_learning_iteration == 25000
  assert raw.common_step_counter == 600024
  before_steps = raw._sim_step_counter
  # Explicit physical-step count is also exercised by the PPO rollout below.
  runner.current_learning_iteration += 1
  runner.learn(num_learning_iterations=3, init_at_random_ep_len=True)
  assert runner.current_learning_iteration == 25003
  assert raw.common_step_counter == 600024 + 3 * 24
  assert raw._sim_step_counter - before_steps == 3 * 24 * 4
  result = torch.load(args.out / 'ppo/model_25003.pt', map_location='cpu', weights_only=False)
  for key in ('actor_state_dict', 'critic_state_dict'):
    assert all(torch.isfinite(value).all() for value in result[key].values())
  contract = json.loads((args.out / 'ppo/joint_tracking_contract.json').read_text())
  assert contract['task'] == TASK and contract['motor_target_delay']['seconds'] == [0., .02]
  report = {
    'status': 'passed', 'num_envs': 64, 'ppo_updates': 3,
    'source_checkpoint': str(args.checkpoint.resolve()),
    'source_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    'delay_physics_steps': [0, 4], 'physics_dt': raw.physics_dt,
    'motor_ctrl_max_error': delay_error,
    'initial_lag_histogram': torch.bincount(random_lags, minlength=5).tolist(),
    'reset_isolation': 'passed; non-physics writes do not advance history',
    'full_learning_state_restore': 'exact tensor equality',
    'first_update': 25001, 'last_update': 25003,
    'final_common_step_counter': raw.common_step_counter,
    'scope': 'Mechanics and bounded PPO continuation; does not establish hardware robustness.',
  }
  (args.out / 'validation.json').write_text(json.dumps(report, indent=2))
  print('VALIDATION_PASSED', json.dumps(report), flush=True)
  env.close()


if __name__ == '__main__':
  main()
