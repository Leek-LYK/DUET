"""Roban S22 robot for the DUET locomotion task.

The source MJCF and meshes are a snapshot of the user's HEFT asset. Only the
in-memory spec is augmented: named geoms, two foot sites, and position motors.
"""
from collections import defaultdict
from pathlib import Path

import mujoco
from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets
from mjlab.utils.spec_config import CollisionCfg

ASSET_DIR = Path(__file__).resolve().parent
XML = ASSET_DIR / 'mjcf/biped_s17_verified_handball_fixedhead.xml'
XML_SHA256 = '42bd9f74f4d4a1912f52de01c481425b6cd310cf96d26271d07da86a36c8ee7c'
JOINTS = ('waist_yaw_joint', *(f'leg_{s}{i}_joint' for s in 'lr' for i in range(1, 7)),
          *(f'zarm_{s}{i}_joint' for s in 'lr' for i in range(1, 5)))
LOWER_JOINTS = JOINTS[:13]
ARM_JOINTS = JOINTS[13:]

# Gain/effort values match the Roban HEFT and Uni-SuperMimic asset contracts.
ACTUATOR_PARAMS = {
  'waist_yaw_joint': (40.1792, 3.5579, 80.0),
  **{f'leg_{s}{i}_joint': v for s in 'lr' for i, v in {
    1: (90.1792, 3.5579, 150.0), 2: (150.0984, 8.3088, 150.0),
    3: (40.1792, 3.5579, 70.0), 4: (150.0984, 8.3088, 150.0),
    5: (34.2506, 2.9072, 74.0), 6: (34.2506, 2.9072, 74.0),
  }.items()},
  **{f'zarm_{s}{i}_joint': (14.2506, 1.9072, 14.1 if i == 1 else 37.0)
     for s in 'lr' for i in range(1, 5)},
}
ACTION_SCALE = {name: 0.25 * ACTUATOR_PARAMS[name][2] / ACTUATOR_PARAMS[name][0]
                for name in LOWER_JOINTS}

# Symmetric standing IK solution: root is 0.765 m over the floor, feet flat,
# hip axes include Roban's diagonal joint 1. Arms are inside soft limits.
_Q_LEFT = (-0.477, -0.059, -0.330, 0.621, -0.271, 0.0)
_LEG_MIRROR = (-1, -1, -1, 1, 1, -1)
HOME_JOINTS = {'waist_yaw_joint': 0.0,
               **{f'leg_l{i}_joint': q for i, q in enumerate(_Q_LEFT, 1)},
               **{f'leg_r{i}_joint': q * sign for i, (q, sign) in enumerate(zip(_Q_LEFT, _LEG_MIRROR), 1)},
               **{f'zarm_{s}{i}_joint': (-0.15 if i == 4 else 0.0)
                  for s in 'lr' for i in range(1, 5)}}


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(XML))
  assets: dict[str, bytes] = {}
  update_assets(assets, ASSET_DIR / 'meshes', spec.meshdir)
  spec.assets = assets
  sensor_names = {'BodyGyro': 'imu_ang_vel', 'BodyVel': 'imu_lin_vel',
                  'BodyAcc': 'imu_lin_acc'}
  for sensor in spec.sensors:
    sensor.name = sensor_names.get(sensor.name, sensor.name)
  for actuator in list(spec.actuators):
    spec.delete(actuator)
  counts = defaultdict(int)
  for geom in spec.geoms:
    body = geom.parent.name
    kind = 'collision' if geom.contype or geom.conaffinity else 'visual'
    key = (body, kind)
    geom.name = f'{body}_{kind}_{counts[key]}'
    counts[key] += 1
  # Site at the centre of the sole collision box. Its bottom is 0.005 m below.
  for side, label in (('l', 'left'), ('r', 'right')):
    site = spec.body(f'leg_{side}6_link').add_site()
    site.name = f'{label}_foot'
    site.pos = (0.038, 0.0, -0.035)
    site.size = (0.005, 0.005, 0.005)
  return spec


def robot_cfg() -> EntityCfg:
  actuators = tuple(BuiltinPositionActuatorCfg(
    target_names_expr=(name,), stiffness=kp, damping=kd, effort_limit=effort,
    armature=0.003,
  ) for name, (kp, kd, effort) in ACTUATOR_PARAMS.items())
  return EntityCfg(
    init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, 0.765),
      joint_pos=dict(HOME_JOINTS), joint_vel={'.*': 0.0}),
    collisions=(CollisionCfg(
      geom_names_expr=(r'^.*_collision_[0-9]+$',), condim=3, priority=1,
      friction={r'^leg_[lr]6_link_collision_[0-9]+$': (0.6,)},
    ),),
    spec_fn=get_spec,
    articulation=EntityArticulationInfoCfg(actuators=actuators, soft_joint_pos_limit_factor=0.9),
    sort_actuators=True,
  )
