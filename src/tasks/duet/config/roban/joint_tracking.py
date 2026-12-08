"""Joint locomotion/arm tracking, isolated from the 13-action DUET baseline.

References advance independently of measured motion and of policy corrections.
All rewards have units of reward/second; mjlab applies dt exactly once.
"""
from dataclasses import dataclass, fields
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.utils.lab_api.math import matrix_from_quat
from src.assets.robots.roban import ARM_JOINTS, XML
from .arm_action import RobanUpperBodyPoseAction, RobanUpperBodyPoseActionCfg
from .env_cfgs import roban_duet_flat_env_cfg
from .runner import RobanDuetRunner


class ArmFK:
  """Batched exact hinge FK and velocities in the fixed chest frame.

  Constants are read from the same MJCF. No per-environment CPU simulation.
  Velocities are derivatives of chest-frame coordinates (root motion removed).
  """
  names = ('zarm_l3_link', 'zarm_l4_link', 'l_handball',
           'zarm_r3_link', 'zarm_r4_link', 'r_handball')

  def __init__(self, device):
    model = mujoco.MjModel.from_xml_path(str(XML))
    root = model.body('base_link').id
    wanted = set()
    for name in self.names:
      b = model.body(name).id
      while b != root:
        wanted.add(b)
        b = int(model.body_parentid[b])
    self.rows = []
    for b in sorted(wanted):
      rot = np.empty(9)
      mujoco.mju_quat2Mat(rot, model.body_quat[b])
      js = list(range(model.body_jntadr[b], model.body_jntadr[b]+model.body_jntnum[b]))
      if len(js) > 1:
        raise ValueError('Arm FK expects at most one hinge per body')
      j = js[0] if js else None
      if j is not None and model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
        raise ValueError('Arm FK expects hinges')
      idx = ARM_JOINTS.index(model.joint(j).name) if j is not None else None
      t = lambda x: torch.tensor(x, device=device, dtype=torch.float32)
      self.rows.append((b, int(model.body_parentid[b]), t(model.body_pos[b]),
                        t(rot.reshape(3,3)), idx,
                        t(model.jnt_pos[j]) if j is not None else None,
                        t(model.jnt_axis[j]) if j is not None else None))
    self.root = root
    self.ids = [model.body(n).id for n in self.names]

  def __call__(self, q, dq):
    batch = q.shape[0]
    eye = torch.eye(3, device=q.device).expand(batch,3,3)
    zero = torch.zeros(batch,3,device=q.device)
    states = {self.root: (zero, eye, zero, zero)}
    mv = lambda r,v: (r @ v.unsqueeze(-1)).squeeze(-1)
    cross = lambda a,b: torch.cross(a,b,dim=-1)
    for b, parent, offset, fixed_rot, idx, anchor, axis in self.rows:
      pp,rp,vp,wp = states[parent]
      pos = pp + mv(rp,offset.expand(batch,3))
      rot = rp @ fixed_rot
      vel = vp + cross(wp,pos-pp)
      ang = wp
      if idx is not None:
        x,y,z = axis
        skew = torch.stack((x*0,-z,y,z,x*0,-x,-y,x,x*0)).reshape(3,3)
        theta = q[:,idx,None,None]
        turn = eye + theta.sin()*skew + (1-theta.cos())*(skew@skew)
        pivot = pos + mv(rot,anchor.expand(batch,3))
        axis_parent = mv(rot,axis.expand(batch,3))
        rot = rot @ turn
        pos = pivot - mv(rot,anchor.expand(batch,3))
        spin = axis_parent*dq[:,idx,None]
        vel = vp + cross(wp,pos-pp) + cross(spin,pos-pivot)
        ang = wp+spin
      states[b] = pos,rot,vel,ang
    return tuple(torch.stack([states[b][i] for b in self.ids],dim=1) for i in range(4))


class JointTrackingArmAction(RobanUpperBodyPoseAction):
  def __init__(self,cfg,env):
    super().__init__(cfg,env)
    self._raw_actions = torch.zeros(self.num_envs,8,device=self.device)
    self.fk = ArmFK(self.device)
    self.body_ids = [self._entity.find_bodies(n)[0][0] for n in self.fk.names]
    self._ref_features = None
    self._actual_cache = None

  @property
  def action_dim(self):
    return 8

  def process_actions(self,actions):
    self._raw_actions.copy_(actions)
    super().process_actions(actions)
    self._ref_features = None
    self._actual_cache = None

  def apply_actions(self):
    correction = self.cfg.residual_scale * self._raw_actions.clamp(-1.,1.)
    limits = self._entity.data.soft_joint_pos_limits[:,self._joint_ids,:]
    target = (self._traj_pos + correction).clamp(limits[...,0],limits[...,1])
    self._entity.set_joint_position_target(target,joint_ids=self._joint_ids)

  def reset(self,env_ids=None):
    super().reset(env_ids)
    self._raw_actions[slice(None) if env_ids is None else env_ids] = 0
    self._ref_features = self._actual_cache = None

  def features(self):
    if self._ref_features is None:
      self._ref_features = self.fk(self._traj_pos,self._traj_vel)
    stamp = int(self._env._sim_step_counter)
    if self._actual_cache is None or self._actual_cache[0] != stamp:
      data = self._entity.data
      # mj_step's Cartesian caches describe the pre-integration state, while
      # qpos/qvel are already integrated. Compute both sides from the same
      # current joint-state convention; do not mix one-substep-old body caches.
      actual = self.fk(data.joint_pos[:,self.joint_ids],data.joint_vel[:,self.joint_ids])
      self._actual_cache = (stamp,actual)
    return self._ref_features,self._actual_cache[1]


@dataclass(kw_only=True)
class JointTrackingArmActionCfg(RobanUpperBodyPoseActionCfg):
  residual_scale: float = .25  # rad; bounded correction around exogenous q_ref

  def build(self,env):
    return JointTrackingArmAction(self,env)


def arm_reference(env,velocity=False):
  term = env.action_manager.get_term('upper_body_pose')
  return term.traj_vel if velocity else term.traj_pos-term.default_pose


def upper_error(env,kind):
  term = env.action_manager.get_term('upper_body_pose')
  data = env.scene['robot'].data
  if kind == 'q':
    return (data.joint_pos[:,term.joint_ids]-term.traj_pos).abs().mean(-1)
  if kind == 'dq':
    return (data.joint_vel[:,term.joint_ids]-term.traj_vel).abs().mean(-1)
  ref,actual = term.features()
  if kind == 'rot':
    relative = ref[1].transpose(-1,-2)@actual[1]
    cosine = ((relative.diagonal(dim1=-2,dim2=-1).sum(-1)-1)*.5).clamp(-1,1)
    return cosine.acos().mean(-1)
  index = {'pos':0,'vel':2,'angvel':3}[kind]
  return (ref[index]-actual[index]).norm(dim=-1).mean(-1)


def upper_tracking_reward(env,kind,sigma):
  return torch.exp(-upper_error(env,kind)/sigma)


def split_action_cost(env,upper=False,second=False):
  am = env.action_manager
  value = am.action-am.prev_action
  if second:
    value = am.action-2*am.prev_action+am.prev_prev_action
  selected = value[:,13:21] if upper else value[:,:13]
  return selected.square().sum(-1)


def joint_tracking_env_cfg(play=False):
  from mjlab.managers.metrics_manager import MetricsTermCfg
  cfg = roban_duet_flat_env_cfg(play)
  old = cfg.actions['upper_body_pose']
  cfg.actions['upper_body_pose'] = JointTrackingArmActionCfg(
    **{f.name:getattr(old,f.name) for f in fields(old)})
  for group in cfg.observations.values():
    group.terms['arm_reference_pos'] = ObservationTermCfg(func=arm_reference)
    group.terms['arm_reference_vel'] = ObservationTermCfg(func=arm_reference,params={'velocity':True})
  # HEFT relative weights / sum(7.5), total upper tracking budget 2.0/s.
  for kind,weight,sigma in [('q',1,.5),('dq',.5,3.),('pos',2,.3),
                            ('rot',2,.4),('vel',1,1.),('angvel',1,3.)]:
    cfg.rewards['upper_'+kind] = RewardTermCfg(func=upper_tracking_reward,
      weight=2*weight/7.5,params={'kind':kind,'sigma':sigma})
    cfg.metrics['upper_'+kind+'_error'] = MetricsTermCfg(func=upper_error,params={'kind':kind})
  for second,key,weight in [(False,'action_rate_l2',-.1),(True,'action_smoothness_l2',-.02)]:
    cfg.rewards[key] = RewardTermCfg(func=split_action_cost,weight=weight,params={'second':second})
    cfg.rewards['upper_'+key] = RewardTermCfg(func=split_action_cost,weight=weight*.5,
      params={'second':second,'upper':True})
  cfg.scene.num_envs = 2048
  cfg.sim.nan_guard.enabled = True
  cfg.sim.nan_guard.output_dir = 'outputs/roban_joint_tracking/nan_dumps'
  return cfg


class JointTrackingRunner(RobanDuetRunner):
  """Preserve finite-state checks; never export the old 13-action metadata."""
  def save(self,path,infos=None):
    MjlabOnPolicyRunner.save(self,path,infos)
    folder = Path(path).parent
    self.export_policy_to_onnx(str(folder),'policy.onnx')
    env = self.env.unwrapped
    arm = env.action_manager.get_term('upper_body_pose')
    contract = {'task':'Roban-S22-JointTracking-Flat','checkpoint':Path(path).name,
      'action_dim':21,'obs_dim':sum(d[0] for d in env.observation_manager.group_obs_term_dim['actor']),
      'action_order':list(env.scene['robot'].joint_names),'upper_residual_scale':arm.cfg.residual_scale,
      'upper_target':'q_ref + 0.25 * clamp(raw_upper_action,-1,1); clamp to soft joint limits',
      'reference_input':'arm_reference_pos=q_ref-default_arm_pose; arm_reference_vel=dq_ref',
      'step_dt':env.step_dt,'observation_names':env.observation_manager.active_terms['actor']}
    (folder/'joint_tracking_contract.json').write_text(json.dumps(contract,indent=2))
