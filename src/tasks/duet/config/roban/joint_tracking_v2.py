"""Distilled locomotion + precise arm tracking, separate from scratch v1.

V1's 8k evaluation showed nominal arm bias, clipped corrections and failure
to follow height commands. This variant keeps the proven locomotion teacher,
covers unloaded hands and provides continuous, wider PD correction authority.
"""
import copy
from dataclasses import dataclass,fields
import hashlib
import json
from pathlib import Path

import torch
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import requires_model_fields,RecomputeLevel
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.rl import RslRlOnPolicyRunnerCfg
from mjlab.rl.runner import MjlabOnPolicyRunner
from src.tasks.duet.config.g1_23dof.rl_cfg import unitree_g1_23dof_duet_ppo_runner_cfg
from .env_cfgs import pin_roban_full_distribution
from .joint_tracking import (JointTrackingArmAction,JointTrackingArmActionCfg,
                             JointTrackingRunner,joint_tracking_env_cfg)


@requires_model_fields('body_mass',recompute=RecomputeLevel.set_const)
def hand_load_with_unloaded_slice(env,env_ids,asset_cfg,ranges=(0.,1.75),unloaded_fraction=.25,operation='add'):
  """25% environments have nominal hand mass; others have independent cargo."""
  assert operation=='add'
  if env_ids is None:env_ids=torch.arange(env.num_envs,device=env.device)
  dr.body_mass(env,env_ids,ranges=ranges,asset_cfg=asset_cfg,operation='add')
  unloaded=env_ids[torch.rand(len(env_ids),device=env.device)<unloaded_fraction]
  if len(unloaded):
    dr.body_mass(env,unloaded,ranges=(0.,0.),asset_cfg=asset_cfg,operation='add')


class JointTrackingV2ArmAction(JointTrackingArmAction):
  def apply_actions(self):
    correction=self.cfg.residual_scale*torch.tanh(self._raw_actions)
    limits=self._entity.data.soft_joint_pos_limits[:,self._joint_ids,:]
    target=(self._traj_pos+correction).clamp(limits[...,0],limits[...,1])
    self._entity.set_joint_position_target(target,joint_ids=self._joint_ids)


@dataclass(kw_only=True)
class JointTrackingV2ArmActionCfg(JointTrackingArmActionCfg):
  residual_scale: float=.75
  squash_correction: bool=True

  def build(self,env):return JointTrackingV2ArmAction(self,env)


def correction_cost(env,second=False):
  am=env.action_manager
  current=am.action[:,13:].tanh();previous=am.prev_action[:,13:].tanh()
  difference=current-previous
  if second:difference=current-2*previous+am.prev_prev_action[:,13:].tanh()
  return difference.square().sum(-1)


def joint_tracking_v2_env_cfg(play=False):
  cfg=joint_tracking_env_cfg(play)
  old=cfg.actions['upper_body_pose']
  args={f.name:getattr(old,f.name) for f in fields(old)};args['residual_scale']=.75
  cfg.actions['upper_body_pose']=JointTrackingV2ArmActionCfg(**args)
  # The teacher already covers the full locomotion/height distribution.
  pin_roban_full_distribution(cfg);cfg.curriculum={}
  cfg.events['hand_payload'].func=hand_load_with_unloaded_slice
  cfg.events['hand_payload'].params['ranges']=(0.,1.75)
  cfg.events['hand_payload'].params['unloaded_fraction']=.25
  # Explicit upper tracking budget, comparable to the 5.25/s locomotion core.
  sigmas={'q':.15,'dq':3.,'pos':.05,'rot':.20,'vel':1.,'angvel':3.}
  for kind,weight in [('q',1.),('dq',.5),('pos',2.),('rot',2.),('vel',1.),('angvel',1.)]:
    cfg.rewards['upper_'+kind].weight=4.5*weight/7.5
    cfg.rewards['upper_'+kind].params['sigma']=sigmas[kind]
  cfg.rewards['upper_action_rate_l2']=RewardTermCfg(func=correction_cost,weight=-.1)
  cfg.rewards['upper_action_smoothness_l2']=RewardTermCfg(func=correction_cost,weight=-.02,params={'second':True})
  # Public training defaults include the validated precision curriculum, so
  # a fresh distill-then-PPO run does not depend on a manual intervention.
  cfg.rewards['track_base_height'].func=height_reward_scaled
  cfg.rewards['track_base_height'].params['error_scale']=12.5 if play else 4.
  if not play:
    cfg.curriculum['height_error_scale']=CurriculumTermCfg(func=height_precision_curriculum,
      params={'start_step':4001*24,'end_step':5001*24,'start_scale':4.,'end_scale':12.5})
  cfg.sim.nan_guard.output_dir='outputs/roban_joint_tracking_v2/nan_dumps'
  return cfg


@dataclass
class JointTrackingV2RunnerCfg(RslRlOnPolicyRunnerCfg):
  initial_actor_checkpoint: str|None=None
  critic_value_bias_shift: float=5.


def joint_tracking_v2_rl_cfg():
  base=unitree_g1_23dof_duet_ppo_runner_cfg(experiment_name='DUET_Roban_JointTracking_V2')
  cfg=JointTrackingV2RunnerCfg(**{f.name:getattr(base,f.name) for f in fields(base)})
  cfg.save_interval=2000
  cfg.algorithm.learning_rate=1e-4;cfg.algorithm.schedule='fixed'
  cfg.algorithm.entropy_schedule={'high':.002,'low':.002,'hold_iters':0,'decay_iters':0}
  return cfg


def teacher_actor_observations(obs):
  """Old 67-D contract: retain lower last actions, move height back to 66."""
  return torch.cat((obs[:,:66],obs[:,74:75]),dim=-1)


def bridge_teacher_critic(old,new,bias_shift=5.):
  """Preserve old critic input semantics despite 8 extra action observations."""
  result={k:v.clone() for k,v in new.items()}
  mapping=list(range(66))+[74]+list(range(75,98))
  assert len(mapping)==90
  for key,value in old.items():
    if key=='mlp.0.weight':
      result[key].zero_();result[key][:,mapping]=value
    elif key in ['obs_normalizer._mean','obs_normalizer._var','obs_normalizer._std']:
      result[key].fill_(0. if key.endswith('_mean') else 1.)
      result[key][:,mapping]=value
    else:
      assert result[key].shape==value.shape,(key,result[key].shape,value.shape)
      result[key]=value.clone()
  result['mlp.6.bias']+=bias_shift
  return result


class JointTrackingV2Runner(JointTrackingRunner):
  def __init__(self,env,train_cfg,log_dir=None,device='cpu'):
    train_cfg=copy.deepcopy(train_cfg)
    initial=train_cfg.pop('initial_actor_checkpoint',None)
    shift=train_cfg.pop('critic_value_bias_shift',5.)
    super().__init__(env,train_cfg,log_dir,device)
    if initial:
      payload=torch.load(initial,map_location=device,weights_only=False)
      assert payload['stage']=='locomotion_distillation'
      teacher=Path(payload['teacher_checkpoint'])
      assert hashlib.sha256(teacher.read_bytes()).hexdigest()==payload['teacher_sha256']
      self.alg.actor.load_state_dict(payload['actor_state_dict'],strict=True)
      old=torch.load(teacher,map_location=device,weights_only=False)
      self.alg.critic.load_state_dict(bridge_teacher_critic(old['critic_state_dict'],self.alg.critic.state_dict(),shift),strict=True)
      print('[INFO] Initialized distilled actor and bridged teacher critic; new PPO optimizer and iteration 0.',flush=True)

  def save(self,path,infos=None):
    MjlabOnPolicyRunner.save(self,path,infos)
    folder=Path(path).parent;self.export_policy_to_onnx(str(folder),'policy.onnx')
    env=self.env.unwrapped;arm=env.action_manager.get_term('upper_body_pose')
    contract={'task':'Roban-S22-JointTracking-V2-Flat','checkpoint':Path(path).name,
      'action_dim':21,'obs_dim':91,'action_order':list(env.scene['robot'].joint_names),
      'upper_residual_scale':arm.cfg.residual_scale,
      'upper_target':'clip(q_ref_new + 0.75 * tanh(raw_upper_action), soft_joint_limits)',
      'reference_input':'previous held q_ref-default_pose and dq_ref; advance independent reference after inference',
      'step_dt':env.step_dt,'observation_names':env.observation_manager.active_terms['actor']}
    (folder/'joint_tracking_contract.json').write_text(json.dumps(contract,indent=2))


def height_reward_scaled(env,command_name,asset_cfg,ankle_sole_distance=0.,error_scale=4.):
  """Same height definition and reward ceiling, with an explicit length scale."""
  from src.tasks.common.mdp.rewards import track_base_height
  original=track_base_height(env,command_name,ankle_sole_distance,asset_cfg)
  return original.pow(error_scale/4.)


def height_precision_curriculum(env,env_ids,start_step,end_step,start_scale=4.,end_scale=12.5):
  del env_ids
  assert end_step>start_step and start_scale>0 and end_scale>0
  alpha=min(1.,max(0.,(env.common_step_counter-start_step)/(end_step-start_step)))
  scale=start_scale+alpha*(end_scale-start_scale)
  env.reward_manager.get_term_cfg('track_base_height').params['error_scale']=scale
  return torch.tensor([scale],device=env.device)
