"""CPU-only exact checkpoint export for the 91 -> 21 joint policy.

Reads the run's saved config and the verified original Roban physics contract.
Writes a separate directory and never replaces the original 13-action package.
"""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import onnx
import onnxruntime as ort
import torch
from tensordict import TensorDict
import yaml
from rsl_rl.models import MLPModel


def digest(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(checkpoint,out,samples=None):
  root=Path(__file__).resolve().parents[1]
  base=root/'outputs/20261112_sim2sim_DUET_roban交接包/sim2sim.yaml'
  original=yaml.safe_load(base.read_text())
  cfg=yaml.load((checkpoint.parent/'params/env.yaml').read_text(),Loader=yaml.BaseLoader)
  agent=yaml.load((checkpoint.parent/'params/agent.yaml').read_text(),Loader=yaml.BaseLoader)
  state=torch.load(checkpoint,map_location='cpu',weights_only=False)
  actor_state=state['actor_state_dict']
  assert tuple(actor_state['mlp.0.weight'].shape)==(512,91)
  assert tuple(actor_state['mlp.6.weight'].shape)==(21,128)
  for key,value in actor_state.items():
    assert torch.isfinite(value).all(),key
  actor=MLPModel(TensorDict({'actor':torch.zeros(1,91)},batch_size=[1]),
    obs_groups={'actor':['actor']},obs_set='actor',output_dim=21,
    hidden_dims=tuple(map(int,agent['actor']['hidden_dims'])),
    activation=agent['actor']['activation'],obs_normalization=True,
    distribution_cfg={'class_name':'rsl_rl.modules:GaussianDistribution',
                      'init_std':1.,'std_type':'scalar'})
  actor.load_state_dict(actor_state,strict=True);actor.eval()
  out.mkdir(parents=True,exist_ok=True)
  if (out/'policy.onnx').exists():raise FileExistsError('Export destination already contains a policy')
  module=actor.as_onnx(verbose=False).eval()
  torch.onnx.export(module,module.get_dummy_inputs(),str(out/'policy.onnx'),
    input_names=module.input_names,output_names=module.output_names,
    opset_version=18,dynamo=False)
  onnx.checker.check_model(onnx.load(out/'policy.onnx'))
  options=ort.SessionOptions();options.intra_op_num_threads=1;options.inter_op_num_threads=1
  session=ort.InferenceSession(str(out/'policy.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
  assert session.get_inputs()[0].shape==[1,91] and session.get_outputs()[0].shape==[1,21]
  if samples is None:
    rng=np.random.default_rng(17)
    observations=rng.normal(size=(128,91)).astype(np.float32)
    sample_scope='synthetic finite observations; real rollout parity must be checked separately'
  else:
    archive=np.load(samples)
    observations=archive['observations'].astype(np.float32)
    assert observations.ndim==2 and observations.shape[1]==91 and len(observations)>0
    sample_scope=f'recorded rollout observations: {samples.resolve()}'
  assert np.isfinite(observations).all()
  maximum=0.
  recorded_maximum=None
  with torch.no_grad():
    for index,row in enumerate(observations):
      tensor=TensorDict({'actor':torch.from_numpy(row[None])},batch_size=[1])
      expected=actor(tensor).numpy()
      actual=session.run(None,{'obs':row[None]})[0]
      assert np.isfinite(actual).all()
      maximum=max(maximum,float(np.max(np.abs(expected-actual))))
      np.testing.assert_allclose(expected,actual,atol=5e-5,rtol=5e-5)
      if samples is not None and 'actions' in archive:
        recorded=archive['actions'][index:index+1]
        assert recorded.shape==(1,21)
        recorded_maximum=max(recorded_maximum or 0.,float(np.max(np.abs(recorded-actual))))
        np.testing.assert_allclose(recorded,actual,atol=5e-5,rtol=5e-5)

  # Reuse only verified, unchanged physics. Bind it explicitly to this run.
  contract=original
  robot=contract['robot'];xml=Path(robot['source_mjcf'])
  if not xml.is_absolute():xml=root/xml
  assert digest(xml)==robot['source_mjcf_sha256']
  joint_names=robot['joint_names']
  assert cfg['actions']['joint_pos']['actuator_names']==joint_names[:13]
  assert cfg['actions']['upper_body_pose']['joint_names']==joint_names[13:]
  actuators=cfg['scene']['entities']['robot']['articulation']['actuators']
  for index,actuator in enumerate(actuators):
    assert actuator['target_names_expr']==[joint_names[index]]
    assert float(actuator['stiffness'])==robot['kp'][index]
    assert float(actuator['damping'])==robot['kd'][index]
    assert float(actuator['effort_limit'])==robot['torque_limit_abs_nm'][index]
  residual=float(cfg['actions']['upper_body_pose']['residual_scale'])
  squash=str(cfg['actions']['upper_body_pose'].get('squash_correction','false')).lower()=='true'
  soft_factor=float(cfg['scene']['entities']['robot']['articulation']['soft_joint_pos_limit_factor'])
  model=mujoco.MjModel.from_xml_path(str(xml))
  limits=[]
  for name in joint_names[13:]:
    low,high=model.jnt_range[model.joint(name).id];mid=(low+high)/2
    limits.append([float(mid+soft_factor*(low-mid)),float(mid+soft_factor*(high-mid))])
  contract['policy'].update(sha256=digest(out/'policy.onnx'),
    source_checkpoint_iteration=int(state['iter']),source_checkpoint_sha256=digest(checkpoint),
    input={'name':'obs','dtype':'float32','shape':[1,91]},
    output={'name':'actions','dtype':'float32','shape':[1,21]},
    output_semantics='21 deterministic raw actions: lower 13 normalized position actions, upper 8 bounded reference corrections')
  layout=contract['observation']['layout']
  assert [x['name'] for x in layout]==['base_ang_vel','projected_gravity','command','phase','joint_pos','joint_vel','previous_action','height_command']
  layout[6]['slice']=[53,74];layout[6]['meaning']='Previous 21 raw outputs, including unclipped upper raw actions; zeros on reset'
  layout[7]['slice']=[74,75]
  layout.extend([
    {'name':'arm_reference_pos','slice':[75,83],'unit':'rad',
     'meaning':'Previous held reference q_ref minus default arm pose, in the last 8 joint_names order'},
    {'name':'arm_reference_vel','slice':[83,91],'unit':'rad/s',
     'meaning':'Velocity of the previous held reference; not actual arm velocity'},
  ])
  contract['observation']['previous_action_reset']=[0.]*21
  arm_cfg=cfg['actions']['upper_body_pose']
  contract['command']['training_arm_reference_workspace_rad']={
    k:list(map(float,v)) for k,v in arm_cfg['workspace_limits'].items()}
  contract['command']['training_arm_segment_peak_speed_range_rad_s']=list(map(float,arm_cfg['traj_vmax_range']))
  contract['command']['training_arm_segment_acceleration_range_rad_s2']=list(map(float,arm_cfg['traj_amax_range']))
  control=contract['control']
  control['lower_action_joint_names']=control.pop('action_joint_names')
  control['lower_action_scale']=control.pop('action_scale')
  control['lower_action_offset_rad']=control.pop('action_offset_rad')
  control['action_order']=joint_names
  control['action_clip']={'lower':None,'upper_raw_for_target':None if squash else [-1.,1.]}
  control['lower_body_target_formula']='q_des[:13] = lower_action_offset_rad + lower_action_scale * actions[:13] - encoder_bias_rad'
  control['arm_reference_joint_names']=control.pop('external_arm_joint_names')
  control['default_arm_reference_rad']=control.pop('external_arm_default_target_rad')
  control['upper_residual_scale_rad']=residual
  control['upper_soft_joint_position_limits_rad']=limits
  transform='tanh(actions[13:21])' if squash else 'clip(actions[13:21], -1, 1)'
  control['arm_target_formula']=f'q_des[13:21] = clip(q_ref_new + upper_residual_scale_rad * {transform}, upper_soft_joint_position_limits_rad)'
  control['reference_timing']='At each policy step observe the previous held q_ref and dq_ref; run ONNX; advance the independent reference once; apply q_ref_new plus the correction. Initialize reference to default pose and dq_ref to zero.'
  control['reference_source']='External 8-joint trajectory or command stream; must be provided in addition to the policy. No policy-dependent reference slowdown or retiming.'
  target_error=None
  reference_error=None
  if samples is not None and all(k in archive for k in ['actions','reference_q','pd_targets','done']):
    # Independently check the published control contract against applied
    # runtime targets, including the V1 clip versus V2 tanh distinction.
    actions=archive['actions'];references=archive['reference_q']
    valid=~archive['done'].astype(bool)
    assert valid.any()
    lo=np.array(control['lower_action_offset_rad'])+np.array(control['lower_action_scale'])*actions[:,:13]
    correction=np.tanh(actions[:,13:]) if squash else np.clip(actions[:,13:],-1,1)
    bounds=np.array(limits)
    hi=np.clip(references+residual*correction,bounds[:,0],bounds[:,1])
    predicted_targets=np.concatenate((lo,hi),axis=1)
    target_error=float(np.max(np.abs(predicted_targets[valid]-archive['pd_targets'][valid])))
    assert target_error<1e-5,target_error
    if len(observations)>1:
      clean=~archive['done'][:-1].astype(bool)
      previous_ref=observations[1:,75:83]+np.array(robot['default_joint_pos_rad'][13:])
      reference_error=float(np.max(np.abs(previous_ref[clean]-references[:-1][clean])))
      assert reference_error<1e-5,reference_error
  (out/'sim2sim.yaml').write_text(yaml.safe_dump(contract,allow_unicode=True,sort_keys=False))
  report={'checkpoint':str(checkpoint.resolve()),'checkpoint_sha256':digest(checkpoint),
    'onnx_sha256':digest(out/'policy.onnx'),'sim2sim_sha256':digest(out/'sim2sim.yaml'),
    'parity_max_abs_action_error':maximum,'recorded_runtime_action_max_abs_error':recorded_maximum,
    'nominal_pd_target_max_abs_error':target_error,'held_reference_observation_max_abs_error':reference_error,
    'samples':len(observations),'sample_scope':sample_scope,
    'validation_scope':'strict checkpoint loading, ONNX checker and numerical parity; not a closed-loop deployment test'}
  (out/'validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
  return report


if __name__=='__main__':
  parser=argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--checkpoint',type=Path,required=True)
  parser.add_argument('--out',type=Path,required=True)
  parser.add_argument('--samples',type=Path)
  args=parser.parse_args();torch.set_num_threads(1)
  export(args.checkpoint,args.out,args.samples)
