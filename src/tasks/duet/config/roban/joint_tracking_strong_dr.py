"""Checkpoint-28000 continuation: progressive motor/reset DR and blind terrain.

Motor armature baselines and reset ranges follow local LejuLab RobanS17 AMP.
Terrain amplitudes are a bounded Roban blind-locomotion experiment, not a copy
of AMP's most severe 20 cm rough patches or 15 cm grids.
"""
from dataclasses import dataclass
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.ndimage import zoom
import torch
from mjlab.envs import mdp
from mjlab.envs.mdp import dr
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg, RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.terrains import BoxFlatTerrainCfg, TerrainGeneratorCfg, SubTerrainCfg
from mjlab.terrains.terrain_generator import TerrainGeometry, TerrainOutput

from src.assets.robots.roban import JOINTS
from .joint_tracking_delay import (
  JointTrackingDelayRunner, joint_tracking_delay_env_cfg, joint_tracking_delay_rl_cfg,
)

TASK = 'Roban-S22-JointTracking-V2-StrongDR-Terrain'
START_STEP = 28001 * 24
DR_STAGES = ((0, 0.), (500, .25), (2000, .5), (5000, 1.))
TERRAIN_STAGES = ((0, 0.), (500, 0.), (2000, 2.), (5000, 5.), (8000, 9.))
AMP_ARMATURE = {
  'waist_yaw_joint': .03178707,
  **{f'leg_{s}{i}_joint': value for s in 'lr' for i, value in
     {1: .0493, 2: .0493, 3: .03178707, 4: .0493, 5: .036, 6: .036}.items()},
  **{f'zarm_{s}{i}_joint': .015 if i == 1 else .018 for s in 'lr' for i in range(1, 5)},
}


def interpolate(iteration, stages):
  return float(np.interp(iteration, [s[0] for s in stages], [s[1] for s in stages]))


def progress(env, start_step=START_STEP):
  iteration = max(0., (env.common_step_counter - start_step) / 24)
  strength = interpolate(iteration, DR_STAGES)
  level = int(interpolate(iteration, TERRAIN_STAGES) + 1e-8)
  return iteration, strength, level


@dataclass(kw_only=True)
class RobanCurriculumTerrainCfg(SubTerrainCfg):
  kind: str = 'rough'
  resolution: float = .10
  rough_height: float = .04
  grid_height: float = .05
  slope_gradient: float = .30
  platform_width: float = 2.4

  def function(self, difficulty, spec, rng):
    # mjlab jitters difficulty inside each row. Row zero must stay exactly flat.
    level = min(9, int(difficulty * 10))
    strength = level / 9
    if level == 0 or self.kind == 'flat':
      return BoxFlatTerrainCfg(size=self.size).function(0., spec, rng)
    n = round(self.size[0] / self.resolution) + 1
    coords = np.linspace(-self.size[0] / 2, self.size[0] / 2, n)
    x, y = np.meshgrid(coords, coords, indexing='ij')
    radial = np.maximum(np.abs(x), np.abs(y))
    pad = self.platform_width / 2
    if self.kind in ('slope_up', 'slope_down'):
      sign = 1 if self.kind == 'slope_up' else -1
      heights = sign * strength * self.slope_gradient * np.maximum(radial - pad, 0.)
    elif self.kind == 'grid':
      cell = .75
      count = int(np.ceil(self.size[0] / cell)) + 1
      samples = rng.uniform(-self.grid_height, self.grid_height, (count, count))
      ids = np.minimum(((coords + self.size[0] / 2) / cell).astype(int), count - 1)
      heights = strength * samples[ids[:, None], ids[None, :]]
      heights[radial <= pad] = 0.
    else:
      spacing = .4 if self.kind == 'rough_coarse' else .2
      count = round(self.size[0] / spacing) + 1
      samples = rng.uniform(-self.rough_height, self.rough_height, (count, count))
      heights = strength * zoom(samples, (n / count, n / count), order=1)
      # Smoothly blend the spawn pad into surrounding random terrain.
      heights *= np.clip((radial - pad) / .3, 0., 1.)
    low, high = float(heights.min()), float(heights.max())
    span = max(high - low, 1e-6)
    identifier = f'roban_dr_{len(spec.hfields)}'
    field = spec.add_hfield(name=identifier, size=(self.size[0] / 2, self.size[1] / 2, span, .1),
      nrow=n, ncol=n, userdata=((heights - low) / span).astype(np.float32).ravel().tolist())
    geom = spec.body('terrain').add_geom(type=mujoco.mjtGeom.mjGEOM_HFIELD,
      hfieldname=field.name, pos=(self.size[0] / 2, self.size[1] / 2, low))
    return TerrainOutput(origin=np.array([self.size[0] / 2, self.size[1] / 2, 0.]),
      geometries=[TerrainGeometry(geom=geom, hfield=field)])


def curriculum_log(env, env_ids, start_step=START_STEP, fixed_level=None, hard_fraction=0.):
  del env_ids
  iteration, strength, level = progress(env, start_step)
  terrain = env.scene.terrain
  metrics = {'relative_iteration': iteration, 'dr_strength': strength,
             'terrain_level_cap': level if fixed_level is None else fixed_level,
             'mean_terrain_level': terrain.terrain_levels.float().mean()}
  if hard_fraction:
    hard_level = terrain.terrain_origins.shape[0] - 1
    metrics['terrain_level_cap'] = hard_level
    metrics['hard_terrain_fraction'] = (terrain.terrain_levels == hard_level).float().mean()
  return metrics


def reset_terrain(env, env_ids, start_step=START_STEP, fixed_level=None, hard_fraction=0.,
                  hard_columns=None):
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  _, _, cap = progress(env, start_step)
  terrain = env.scene.terrain
  if fixed_level is None:
    levels = torch.randint(0, cap + 1, (len(env_ids),), device=env.device)
  else:
    levels = torch.full_like(env_ids, fixed_level)
    if hard_fraction:
      hard = torch.rand(len(env_ids), device=env.device) < hard_fraction
      if hard_columns is not None:
        columns = torch.as_tensor(hard_columns, device=env.device)
        hard &= torch.isin(terrain.terrain_types[env_ids], columns)
      levels[hard] = terrain.terrain_origins.shape[0] - 1
  # Retain type allocation (25% flat), resample difficulty only on reset.
  terrain.terrain_levels[env_ids] = levels
  terrain.env_origins[env_ids] = terrain.terrain_origins[levels, terrain.terrain_types[env_ids]]


def reset_base(env, env_ids, asset_cfg, start_step=START_STEP):
  _, strength, _ = progress(env, start_step)
  mdp.reset_root_state_uniform(env, env_ids, asset_cfg=asset_cfg,
    pose_range={'x': (-.7, .7), 'y': (-.7, .7), 'yaw': (-3.14, 3.14),
                'roll': (-.1 * strength, .1 * strength),
                'pitch': (-.1 * strength, .1 * strength)},
    velocity_range={axis: (-.3 * strength, .3 * strength)
                    for axis in ('x', 'y', 'z', 'roll', 'pitch', 'yaw')})


def reset_joints(env, env_ids, asset_cfg, start_step=START_STEP):
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  _, strength, _ = progress(env, start_step)
  robot = env.scene[asset_cfg.name]
  positions = robot.data.default_joint_pos[env_ids].clone()
  positions *= 1 + strength * (torch.rand_like(positions) - .5)
  limits = robot.data.soft_joint_pos_limits[env_ids]
  positions = positions.clamp(limits[..., 0], limits[..., 1])
  robot.write_joint_state_to_sim(positions, robot.data.default_joint_vel[env_ids].clone(), env_ids=env_ids)


@requires_model_fields('actuator_gainprm', 'actuator_biasprm', 'dof_armature',
                       recompute=RecomputeLevel.set_const_0)
def randomize_motor_physics(env, env_ids, asset_cfg, start_step=START_STEP):
  _, strength, _ = progress(env, start_step)
  gain_range = (1 - .2 * strength, 1 + .2 * strength)
  dr.pd_gains(env, env_ids, kp_range=gain_range, kd_range=gain_range, asset_cfg=asset_cfg)
  ranges = {}
  for name, target in AMP_ARMATURE.items():
    baseline = (1 - strength) * .003 + strength * target
    ranges[name] = (baseline * (1 - .5 * strength), baseline * (1 + .5 * strength))
  dr.joint_armature(env, env_ids, ranges=ranges, operation='abs', asset_cfg=asset_cfg)


def terrain_patch_timeout(env, margin=1.):
  # Keep each episode inside its assigned difficulty patch; no accidental
  # transition onto an adjacent harder row. Treat edge resets as truncations.
  relative = env.scene['robot'].data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
  size = env.scene.terrain.cfg.terrain_generator.size
  bounds = torch.tensor(size, device=env.device) / 2 - margin
  return (relative.abs() > bounds).any(-1)


def strong_dr_env_cfg(play=False):
  cfg = joint_tracking_delay_env_cfg(play)
  terrain = cfg.scene.terrain
  terrain.terrain_type = 'generator'
  terrain.max_init_terrain_level = 0
  terrain.terrain_generator = TerrainGeneratorCfg(seed=11, curriculum=True,
    size=(12., 12.), num_rows=10, num_cols=8, border_width=5.,
    sub_terrains={
      'flat': RobanCurriculumTerrainCfg(kind='flat', proportion=.25),
      'rough_coarse': RobanCurriculumTerrainCfg(kind='rough_coarse', proportion=.125),
      'rough_fine': RobanCurriculumTerrainCfg(kind='rough_fine', proportion=.125),
      'slope_up': RobanCurriculumTerrainCfg(kind='slope_up', proportion=.125),
      'slope_down': RobanCurriculumTerrainCfg(kind='slope_down', proportion=.125),
      'grid': RobanCurriculumTerrainCfg(kind='grid', proportion=.25),
    })
  # Terrain must be selected before reset_base reads env_origins.
  old = cfg.events
  cfg.events = {'terrain_assignment': EventTermCfg(func=reset_terrain, mode='reset')}
  cfg.events.update(old)
  cfg.events['reset_base'] = EventTermCfg(func=reset_base, mode='reset',
    params={'asset_cfg': SceneEntityCfg('robot')})
  cfg.events['reset_robot_joints'] = EventTermCfg(func=reset_joints, mode='reset',
    params={'asset_cfg': SceneEntityCfg('robot')})
  cfg.events['motor_physics'] = EventTermCfg(func=randomize_motor_physics, mode='reset',
    params={'asset_cfg': SceneEntityCfg('robot')})
  cfg.curriculum['strong_dr'] = CurriculumTermCfg(func=curriculum_log)
  cfg.terminations['terrain_patch_edge'] = TerminationTermCfg(
    func=terrain_patch_timeout, time_out=True)
  # Heightfield contacts required 320 constraints during model initialization;
  # the original flat model's 300-entry buffer is insufficient.
  cfg.sim.njmax = 512
  cfg.sim.nan_guard.output_dir = 'outputs/roban_joint_tracking_strong_dr/nan_dumps'
  return cfg


def strong_dr_rl_cfg():
  cfg = joint_tracking_delay_rl_cfg()
  cfg.experiment_name = 'DUET_Roban_JointTracking_V2_StrongDR'
  return cfg


class StrongDRRunner(JointTrackingDelayRunner):
  def save(self, path, infos=None):
    super().save(path, infos)
    contract_path = Path(path).parent / 'joint_tracking_contract.json'
    contract = json.loads(contract_path.read_text())
    contract.update(task=TASK, strong_dr={
      'start_common_step_counter': START_STEP,
      'dr_stages_relative_updates': DR_STAGES,
      'terrain_stages_relative_updates': TERRAIN_STAGES,
      'amp_armature_baselines': AMP_ARMATURE,
      'gain_scale_final': [.8, 1.2], 'armature_scale_final': [.5, 1.5],
      'terrain': {'rough_m': [-.04, .04], 'slope_gradient': .3,
                  'grid_cell_height_m': [-.05, .05], 'flat_fraction': .25},
      'observations': 'Blind actor91 / critic114; no new height-map or DR-parameter observations',
    })
    contract_path.write_text(json.dumps(contract, indent=2))
