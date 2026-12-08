"""Roban DUET task registration."""
from mjlab.tasks.registry import register_mjlab_task
from src.tasks.duet.config.g1_23dof.rl_cfg import unitree_g1_23dof_duet_ppo_runner_cfg
from .env_cfgs import roban_duet_flat_env_cfg
from .runner import RobanDuetRunner

register_mjlab_task(
  task_id='Roban-S22-21Dof-Duet-Flat',
  env_cfg=roban_duet_flat_env_cfg(),
  play_env_cfg=roban_duet_flat_env_cfg(play=True),
  rl_cfg=unitree_g1_23dof_duet_ppo_runner_cfg(experiment_name='DUET_Roban_S22_21dof'),
  runner_cls=RobanDuetRunner,
)

from .joint_tracking import joint_tracking_env_cfg, JointTrackingRunner

_joint_rl = unitree_g1_23dof_duet_ppo_runner_cfg(experiment_name='DUET_Roban_JointTracking')
_joint_rl.save_interval = 2000
register_mjlab_task(
  task_id='Roban-S22-JointTracking-Flat',
  env_cfg=joint_tracking_env_cfg(),
  play_env_cfg=joint_tracking_env_cfg(play=True),
  rl_cfg=_joint_rl,
  runner_cls=JointTrackingRunner,
)

from .joint_tracking_v2 import joint_tracking_v2_env_cfg,joint_tracking_v2_rl_cfg,JointTrackingV2Runner

register_mjlab_task(
  task_id='Roban-S22-JointTracking-V2-Flat',
  env_cfg=joint_tracking_v2_env_cfg(),
  play_env_cfg=joint_tracking_v2_env_cfg(play=True),
  rl_cfg=joint_tracking_v2_rl_cfg(),
  runner_cls=JointTrackingV2Runner,
)

from .joint_tracking_delay import (
  TASK as DELAY_TASK, joint_tracking_delay_env_cfg, joint_tracking_delay_rl_cfg,
  JointTrackingDelayRunner,
)

register_mjlab_task(
  task_id=DELAY_TASK,
  env_cfg=joint_tracking_delay_env_cfg(),
  play_env_cfg=joint_tracking_delay_env_cfg(play=True),
  rl_cfg=joint_tracking_delay_rl_cfg(),
  runner_cls=JointTrackingDelayRunner,
)

from .joint_tracking_strong_dr import (
  TASK as STRONG_DR_TASK, strong_dr_env_cfg, strong_dr_rl_cfg, StrongDRRunner,
)

register_mjlab_task(
  task_id=STRONG_DR_TASK,
  env_cfg=strong_dr_env_cfg(),
  play_env_cfg=strong_dr_env_cfg(play=True),
  rl_cfg=strong_dr_rl_cfg(),
  runner_cls=StrongDRRunner,
)

from .waist_tracking import TASK as WAIST_TASK, WaistRunner, waist_env_cfg, waist_rl_cfg

register_mjlab_task(task_id=WAIST_TASK, env_cfg=waist_env_cfg(),
                    play_env_cfg=waist_env_cfg(play=True), rl_cfg=waist_rl_cfg(),
                    runner_cls=WaistRunner)
