"""DUET flat-ground task for the 21-joint Roban S22.

The shared task, PPO and disturbances follow G1. Robot-specific dimensions,
feet, arm workspace, joint gains and root-height curriculum are explicit.
"""
from dataclasses import fields

from src.assets.robots.roban import ACTION_SCALE, ARM_JOINTS, LOWER_JOINTS, robot_cfg
from src.tasks.duet.config.g1_23dof.env_cfgs import unitree_g1_23dof_duet_flat_env_cfg
from src.tasks.duet.duet_env_cfg import ITER
from .arm_action import RobanUpperBodyPoseActionCfg

# Root is the chest (base_link), not G1's pelvis. Numerical FK optimization
# with flat feet and 0.05 rad joint-limit margin found a lower bound ~0.520 m.
# The 0.56 m floor leaves ~4 cm margin; it is not G1's pelvis-height range.
HEIGHT_RANGE = (0.56, 0.765)
WALK_MIN_HEIGHT = 0.65
FLOOR_STAGES = ((0, .735), (1500, .735), (3000, .70), (5000, .60), (6000, .56))
MIX_STAGES = (
  (0, .20, .735, .50), (1500, .25, .735, .40),
  (3000, .30, .70, .30), (5000, .30, .675, .20), (7000, .30, .65, .10),
)
ARM_WORKSPACE = {
  r'zarm_[lr]1_joint': (-1.6, .8),
  'zarm_l2_joint': (-.2, 1.3), 'zarm_r2_joint': (-1.3, .2),
  r'zarm_[lr]3_joint': (-1.0, 1.0),
  r'zarm_[lr]4_joint': (-1.8, -.05),
}


def _posture(sagittal, coupled, ankle, lateral, waist):
  # Hip joint 1 has a diagonal y/z axis; joints 2/3 compensate when squatting.
  return {r'leg_[lr]1_joint': sagittal, r'leg_[lr]2_joint': coupled,
          r'leg_[lr]3_joint': coupled, r'leg_[lr]4_joint': sagittal,
          r'leg_[lr]5_joint': ankle, r'leg_[lr]6_joint': lateral,
          'waist_yaw_joint': waist}


def roban_duet_flat_env_cfg(play: bool = False):
  cfg = unitree_g1_23dof_duet_flat_env_cfg(play=play)
  cfg.scene.entities['robot'] = robot_cfg()
  for sensor in cfg.scene.sensors or ():
    if sensor.name == 'feet_ground_contact':
      sensor.primary.pattern = r'^(leg_l6_link|leg_r6_link)$'
    elif sensor.name == 'self_collision':
      sensor.primary.pattern = sensor.secondary.pattern = 'base_link'

  joint_action = cfg.actions['joint_pos']
  joint_action.actuator_names = LOWER_JOINTS
  joint_action.scale = dict(ACTION_SCALE)
  old_arm = cfg.actions['upper_body_pose']
  arm_args = {f.name: getattr(old_arm, f.name) for f in fields(old_arm)}
  arm_args.update(joint_names=ARM_JOINTS, workspace_limits=ARM_WORKSPACE,
                  task_poses=(), task_pose_noise=0.15)
  cfg.actions['upper_body_pose'] = RobanUpperBodyPoseActionCfg(**arm_args)

  cfg.viewer.body_name = 'base_link'
  height = cfg.commands['base_height']
  height.height_range = HEIGHT_RANGE
  if play:
    height.floor_curriculum_start = HEIGHT_RANGE[0]
    height.floor_stages = None
    height.walk_min_height = WALK_MIN_HEIGHT
  else:
    height.floor_curriculum_start = FLOOR_STAGES[0][1]
    height.floor_stages = tuple((i * ITER, h) for i, h in FLOOR_STAGES)
    height.walk_min_height = MIX_STAGES[0][2]
    cfg.curriculum['command_mix'].params['stages'] = [
      {'step': i * ITER, 'rel_standing_envs': standing,
       'walk_min_height': walk, 'nominal_height_fraction': nominal}
      for i, standing, walk, nominal in MIX_STAGES]

  cfg.events['foot_friction'].params['asset_cfg'].geom_names = (
    r'leg_l6_link_collision_[0-9]+', r'leg_r6_link_collision_[0-9]+')
  cfg.events['base_com'].params['asset_cfg'].body_names = ('base_link',)
  cfg.events['torso_payload'].params['asset_cfg'].body_names = ('base_link',)
  for event in ('hand_payload', 'hand_com'):
    cfg.events[event].params['asset_cfg'].body_names = ('l_handball', 'r_handball')

  pose = cfg.rewards['pose'].params
  pose['asset_cfg'].joint_names = LOWER_JOINTS
  pose['std_standing'] = _posture(1.6, .6, .8, .08, .05)
  pose['std_walking'] = _posture(.5, .25, .2, .1, .15)
  pose['std_running'] = _posture(.5, .3, .25, .1, .25)
  pose['std_squatting'] = _posture(3.0, 1.5, 1.5, .15, .05)
  pose['squat_below'], pose['full_above'] = .58, .70
  orient = cfg.rewards['body_orientation_l2'].params
  orient['relax_below'], orient['full_above'] = .57, .70
  for name in ('body_orientation_l2', 'body_ang_vel'):
    cfg.rewards[name].params['asset_cfg'].body_names = ('base_link',)
  for name in ('torso_pitch_abs', 'torso_roll_abs'):
    cfg.metrics[name].params['asset_cfg'].body_names = ('base_link',)
  cfg.rewards['joint_vel_l2'].params['asset_cfg'].joint_names = LOWER_JOINTS
  cfg.rewards['track_base_height'].params['ankle_sole_distance'] = .005
  cfg.metrics['height_track_error'].params['ankle_sole_distance'] = .005
  return cfg


def pin_roban_full_distribution(cfg):
  """Pin the final Roban curriculum for fixed-protocol evaluation."""
  from src.tasks.duet.config.g1_23dof.env_cfgs import pin_duet_full_distribution
  pin_duet_full_distribution(cfg)
  height = cfg.commands['base_height']
  height.floor_curriculum_start = HEIGHT_RANGE[0]
  height.floor_stages = None
  height.walk_min_height = WALK_MIN_HEIGHT
