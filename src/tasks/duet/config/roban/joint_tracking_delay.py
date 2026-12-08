"""Roban V2 continuation with DDS-like target delay at the 200 Hz motor loop.

LejuLab-Train 845f373949d9084e59510f96cf4c82a2089f0781 uses a command
history at physics frequency, sampling a 0..4 step lag on reset. mjlab's
DelayedActuator provides this history without changing the built-in PD model.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from mjlab.actuator import DelayedActuatorCfg
from mjlab.actuator.delayed_actuator import DelayedActuator
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .joint_tracking_v2 import (
  JointTrackingV2Runner, joint_tracking_v2_env_cfg, joint_tracking_v2_rl_cfg,
)

TASK = 'Roban-S22-JointTracking-V2-Delay-Flat'


class PhysicsStepDelayedActuator(DelayedActuator):
  """Count physical ticks, excluding mjlab's extra writes after resets."""
  def initialize(self, mj_model, model, data, device):
    super().initialize(mj_model, model, data, device)
    self._held_ctrl = torch.zeros((data.nworld, len(self._target_ids_list)), device=device)
    self._reset_pending = torch.ones(data.nworld, dtype=torch.bool, device=device)
    self._env = None
    self._last_physics_step = None

  def reset(self, env_ids=None):
    super().reset(env_ids)
    self._reset_pending[slice(None) if env_ids is None else env_ids] = True

  def compute(self, cmd):
    if self._env is None:
      raise RuntimeError('Bind the physics clock through the motor_target_delay reset event')
    step = self._env._sim_step_counter
    if step != self._last_physics_step:
      self._held_ctrl.copy_(super().compute(cmd))
      self._last_physics_step = step
      self._reset_pending.fill_(False)
    else:
      # No physics will run on this write. Initialize reset rows without
      # advancing the history (or clock) of any other environment.
      self._held_ctrl.copy_(torch.where(self._reset_pending[:, None],
                                        cmd.position_target, self._held_ctrl))
    return self._held_ctrl


@dataclass(kw_only=True)
class PhysicsStepDelayedActuatorCfg(DelayedActuatorCfg):
  def build(self, entity, target_ids, target_names):
    return PhysicsStepDelayedActuator(self, self.base_cfg.build(entity, target_ids, target_names))


def reset_motor_target_delay(env, env_ids, lag_range, asset_cfg):
  for actuator in env.scene[asset_cfg.name].actuators:
    if not isinstance(actuator, PhysicsStepDelayedActuator):
      raise TypeError('All Roban motors must use physics-clocked delay')
    if actuator._env is None:
      actuator._env = env
      actuator._last_physics_step = env._sim_step_counter
  dr.sync_actuator_delays(env, env_ids, lag_range, asset_cfg)


def joint_tracking_delay_env_cfg(play=False):
  cfg = joint_tracking_v2_env_cfg(play)
  # Resume at the mature height precision, including before the first reset.
  cfg.rewards['track_base_height'].params['error_scale'] = 12.5
  cfg.curriculum.pop('height_error_scale', None)
  twist = cfg.commands['twist']
  twist.ranges.lin_vel_x = (twist.ranges.lin_vel_x[0], 1.1)
  robot = cfg.scene.entities['robot']
  robot.articulation.actuators = tuple(
    PhysicsStepDelayedActuatorCfg(
      base_cfg=act, delay_target='position', delay_min_lag=0, delay_max_lag=4,
      # Hold the reset-sampled lag for the whole episode (LejuLab semantics).
      delay_hold_prob=1.0, delay_update_period=0, delay_per_env_phase=False,
    ) for act in robot.articulation.actuators
  )
  # A DDS command packet carries all 21 joint targets: one lag per robot,
  # independently sampled per environment, inclusive of both endpoints.
  cfg.events['motor_target_delay'] = EventTermCfg(
    func=reset_motor_target_delay, mode='reset',
    params={'lag_range': (0, 4), 'asset_cfg': SceneEntityCfg('robot')},
  )
  cfg.sim.nan_guard.output_dir = 'outputs/roban_joint_tracking_delay/nan_dumps'
  return cfg


def joint_tracking_delay_rl_cfg():
  cfg = joint_tracking_v2_rl_cfg()
  cfg.experiment_name = 'DUET_Roban_JointTracking_V2_Delay'
  cfg.upload_model = False
  return cfg


class JointTrackingDelayRunner(JointTrackingV2Runner):
  def save(self, path, infos=None):
    super().save(path, infos)
    contract_path = Path(path).parent / 'joint_tracking_contract.json'
    contract = json.loads(contract_path.read_text())
    contract.update(
      task=TASK,
      motor_target_delay={
        'physics_steps': [0, 4], 'physics_dt': self.env.unwrapped.physics_dt,
        'seconds': [0.0, 4 * self.env.unwrapped.physics_dt],
        'sampling': 'uniform integer per environment at episode reset; shared across all joints',
        'target': 'position; current motor feedback remains undelayed',
      },
      velocity_ranges={axis: getattr(self.env.unwrapped.cfg.commands['twist'].ranges, axis)
                       for axis in ('lin_vel_x', 'lin_vel_y', 'ang_vel_z')},
    )
    contract_path.write_text(json.dumps(contract, indent=2))
