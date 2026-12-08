"""Bounded V2 mechanics, distillation bootstrap, critic bridge and PPO check."""
import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import torch
from tensordict import TensorDict
import src.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg,load_rl_cfg,load_runner_cls
from rsl_rl.models import MLPModel
from src.tasks.common.mdp.symmetry import check_symmetry
from src.tasks.duet.config.roban.joint_tracking_v2 import teacher_actor_observations,bridge_teacher_critic

TASK='Roban-S22-JointTracking-V2-Flat'


def main():
  p=argparse.ArgumentParser();p.add_argument('--actor',type=Path,required=True)
  p.add_argument('--out',type=Path,required=True);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
  torch.set_num_threads(2)
  cfg=load_env_cfg(TASK);cfg.scene.num_envs=64;cfg.seed=123
  cfg.sim.nan_guard.output_dir=str(args.out/'nan')
  raw=ManagerBasedRlEnv(cfg=cfg,device='cuda:0');env=RslRlVecEnvWrapper(raw)
  rl=load_rl_cfg(TASK);rl.initial_actor_checkpoint=str(args.actor.resolve());rl.save_interval=2
  config=asdict(rl)
  runner=load_runner_cls(TASK)(env,config,str(args.out/'ppo'),device='cuda:0')
  assert config['initial_actor_checkpoint']==str(args.actor.resolve())
  obs=env.get_observations();assert obs['actor'].shape==(64,91) and env.num_actions==21
  mirror=check_symmetry(raw,obs,torch.zeros(64,21,device='cuda:0'));assert max(mirror.values())<1e-5
  robot=raw.scene['robot'];term=raw.action_manager.get_term('upper_body_pose')
  handids=[raw.sim.mj_model.body('robot/'+n).id for n in ['l_handball','r_handball']]
  masses=raw.sim.model.body_mass[:,handids]
  default=raw.sim.get_default_field('body_mass')[handids]
  additions=masses-default
  unloaded=torch.isclose(additions,torch.zeros_like(additions),atol=1e-6).all(1)
  assert unloaded.any() and (~unloaded).any()
  assert additions.min()>-1e-6 and additions.max()<=1.75001
  term.set_external_target(term.default_pose.clone());targets=[]
  for value in [-3.,-2.,2.,3.]:
    action=torch.full((64,8),value,device='cuda:0')
    term.process_actions(action);term.apply_actions()
    target=robot.data.joint_pos_target[:,term.joint_ids].clone()
    limits=robot.data.soft_joint_pos_limits[:,term.joint_ids]
    expected=(term.traj_pos+.75*torch.tanh(action)).clamp(limits[...,0],limits[...,1])
    assert torch.allclose(target,expected,atol=1e-6)
    assert torch.equal(term.traj_pos,term.default_pose)
    targets.append(target)
  assert (targets[0]-targets[1]).abs().max()>.001
  term.set_external_target(None)
  x=torch.randn(32,91,device='cuda:0');y=x.clone();y[:,66:74]+=10.
  assert torch.equal(teacher_actor_observations(x),teacher_actor_observations(y))
  assert torch.equal(teacher_actor_observations(x)[:,66],x[:,74])
  warm=runner.alg.actor.state_dict()
  assert warm['mlp.0.weight'][:,66:74].abs().max()==0
  assert warm['obs_normalizer._std'][:,66:74].min()==1
  assert warm['mlp.6.weight'][13:].abs().max()==0
  source=torch.load(args.actor,map_location='cuda:0',weights_only=False)
  teacher=torch.load(source['teacher_checkpoint'],map_location='cuda:0',weights_only=False)
  critic_old=MLPModel(TensorDict({'critic':torch.zeros(1,90,device='cuda:0')},batch_size=[1]),
    obs_groups={'critic':['critic']},obs_set='critic',output_dim=1,
    hidden_dims=(512,256,128),activation='elu',obs_normalization=True).to('cuda:0')
  critic_old.load_state_dict(teacher['critic_state_dict'],strict=True)
  runner.alg.critic.load_state_dict(bridge_teacher_critic(teacher['critic_state_dict'],runner.alg.critic.state_dict(),5.),strict=True)
  raw.command_manager.compute(dt=0.)
  value_obs=env.get_observations()['critic'][:32].clone()
  mapping=list(range(66))+[74]+list(range(75,98))
  with torch.no_grad():
    original=critic_old(TensorDict({'critic':value_obs[:,mapping]},batch_size=[32]))
    current=runner.alg.critic(TensorDict({'critic':value_obs},batch_size=[32]))
  bridge_error=float((current-original-5.).abs().max());assert bridge_error<1e-4,bridge_error
  # Unscaled random raw observations can normalize to thousands and amplify
  # float32 accumulation differences between 90- and 114-wide GEMMs. Verify
  # the exact padding map separately at double precision on those inputs.
  probe=torch.randn(32,114,device='cuda:0',dtype=torch.float64)
  old64=copy.deepcopy(critic_old).double();new64=copy.deepcopy(runner.alg.critic).double()
  with torch.no_grad():
    a=old64(TensorDict({'critic':probe[:,mapping]},batch_size=[32]))
    b=new64(TensorDict({'critic':probe},batch_size=[32]))
  stored_shift=new64.mlp[6].bias-old64.mlp[6].bias
  bridge_double=float((b-a-stored_shift).abs().max());assert bridge_double<1e-8,bridge_double
  del old64,new64
  runner.learn(num_learning_iterations=3,init_at_random_ep_len=True)
  import onnxruntime as ort
  options=ort.SessionOptions();options.intra_op_num_threads=1
  session=ort.InferenceSession(str(args.out/'ppo/policy.onnx'),sess_options=options,providers=['CPUExecutionProvider'])
  obs=env.get_observations()
  with torch.no_grad():expected=runner.alg.actor(obs)[0:1].cpu().numpy()
  actual=session.run(None,{'obs':obs['actor'][0:1].cpu().numpy()})[0]
  error=float(abs(expected-actual).max());assert error<1e-4
  contract=json.loads((args.out/'ppo/joint_tracking_contract.json').read_text())
  assert 'tanh' in contract['upper_target'] and contract['upper_residual_scale']==.75
  report={'status':'passed','nominal_hand_fraction_in_sample':float(unloaded.float().mean()),
    'critic_bridge_real_obs_max_error':bridge_error,'critic_bridge_random_float64_max_error':bridge_double,
    'onnx_max_error':error,'symmetry':mirror,
    'scope':'64 environments and 3 PPO updates; verifies mechanics, not policy performance'}
  (args.out/'validation.json').write_text(json.dumps(report,indent=2));print(report,flush=True);env.close()


if __name__=='__main__':main()
