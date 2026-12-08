"""Check joint-control semantics, FK/velocity parity and PPO/export on GPU 7."""
import json
from dataclasses import asdict
from pathlib import Path
import numpy as np
import mujoco
import torch
from tensordict import TensorDict
import src.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg,load_rl_cfg,load_runner_cls
from src.tasks.common.mdp.symmetry import check_symmetry
from src.tasks.duet.config.roban.joint_tracking import ArmFK,upper_error
from src.assets.robots.roban import XML,ARM_JOINTS


def main():
  out=Path('outputs/roban_joint_tracking/validation');out.mkdir(parents=True,exist_ok=True)
  m=mujoco.MjModel.from_xml_path(str(XML));d=mujoco.MjData(m);fk=ArmFK('cpu')
  ids=[m.joint(n).id for n in ARM_JOINTS];qa=m.jnt_qposadr[ids];va=m.jnt_dofadr[ids]
  rng=np.random.default_rng(8);worst=[0.,0.,0.,0.]
  for k in range(30):
    q=rng.uniform(-.7,.7,8);dq=rng.uniform(-2,2,8)
    d.qpos[:]=m.qpos0;d.qvel[:]=0;d.qpos[qa]=q;d.qvel[va]=dq;mujoco.mj_forward(m,d)
    predicted=fk(torch.tensor(q[None],dtype=torch.float32),torch.tensor(dq[None],dtype=torch.float32))
    root=m.body('base_link').id;rot=d.xmat[root].reshape(3,3);p=d.xpos[root]
    for i,name in enumerate(fk.names):
      b=m.body(name).id;jp=np.zeros((3,m.nv));jr=jp.copy();mujoco.mj_jacBody(m,d,jp,jr,b)
      expected=[rot.T@(d.xpos[b]-p),rot.T@d.xmat[b].reshape(3,3),rot.T@(jp@d.qvel),rot.T@(jr@d.qvel)]
      for j in range(4):worst[j]=max(worst[j],float(np.max(np.abs(predicted[j][0,i].numpy()-expected[j]))))
  assert max(worst)<2e-5,worst
  cfg=load_env_cfg('Roban-S22-JointTracking-Flat');cfg.scene.num_envs=64
  cfg.sim.nan_guard.output_dir=str(out/'nan')
  e=ManagerBasedRlEnv(cfg=cfg,device='cuda:0');obs,_=e.reset()
  assert obs['actor'].shape==(64,91),obs['actor'].shape
  term=e.action_manager.get_term('upper_body_pose')
  term.set_external_target(term.default_pose.clone());refs=[];targets=[]
  for sign in [-1,1]:
    term.process_actions(torch.full((64,8),float(sign),device=e.device));term.apply_actions()
    refs.append(term.traj_pos.clone());targets.append(e.scene['robot'].data.joint_pos_target[:,term.joint_ids].clone())
  assert torch.equal(refs[0],refs[1]) and not torch.equal(targets[0],targets[1])
  term.set_external_target(None)
  mirror=check_symmetry(e,TensorDict(obs,batch_size=[64]),torch.zeros(64,21,device=e.device))
  assert max(mirror.values())<1e-5,mirror
  parity=[0.,0.,0.,0.]
  for i in range(60):
    obs,reward,_,_,_=e.step(torch.randn(64,21,device=e.device)*.2)
    assert torch.isfinite(reward).all() and all(torch.isfinite(v).all() for v in obs.values())
    if i%10==0:
      data=e.scene['robot'].data
      actual=term.features()[1]
      # Independent native MuJoCo oracle for the live integrated joint state.
      q=data.joint_pos[0,term.joint_ids].cpu().numpy()
      dq=data.joint_vel[0,term.joint_ids].cpu().numpy()
      d.qpos[:]=m.qpos0;d.qvel[:]=0;d.qpos[qa]=q;d.qvel[va]=dq;mujoco.mj_forward(m,d)
      root=m.body('base_link').id;rot=d.xmat[root].reshape(3,3);p=d.xpos[root]
      for k,name in enumerate(fk.names):
        b=m.body(name).id;jp=np.zeros((3,m.nv));jr=jp.copy();mujoco.mj_jacBody(m,d,jp,jr,b)
        oracle=[rot.T@(d.xpos[b]-p),rot.T@d.xmat[b].reshape(3,3),rot.T@(jp@d.qvel),rot.T@(jr@d.qvel)]
        for j in range(4):parity[j]=max(parity[j],float(np.max(np.abs(actual[j][0,k].cpu().numpy()-oracle[j]))))
  assert max(parity)<1e-3,parity
  wrapped=RslRlVecEnvWrapper(e)
  rl=load_rl_cfg('Roban-S22-JointTracking-Flat');rl.num_steps_per_env=24
  rl.save_interval=2;rl.seed=1
  runner=load_runner_cls('Roban-S22-JointTracking-Flat')(wrapped,asdict(rl),str(out/'ppo'),device='cuda:0')
  runner.learn(num_learning_iterations=3,init_at_random_ep_len=True)
  import onnxruntime as ort
  session=ort.InferenceSession(str(out/'ppo/policy.onnx'),providers=['CPUExecutionProvider'])
  assert session.get_inputs()[0].shape==[1,91]
  assert session.get_outputs()[0].shape==[1,21]
  actor=runner.alg.actor
  obs=wrapped.get_observations()
  with torch.no_grad():expected=actor(obs,stochastic_output=False)[0:1].cpu().numpy()
  actual=session.run(None,{'obs':obs['actor'][0:1].cpu().numpy()})[0]
  error=float(np.abs(expected-actual).max());assert error<1e-4,error
  report={'status':'passed','fk_cpu_errors':worst,'live_fk_errors':parity,
    'symmetry_errors':mirror,'onnx_max_action_error':error,
    'scope':'64 environments, 60 simulation steps, 3 PPO updates; not performance validation'}
  (out/'validation.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
  e.close()


if __name__=='__main__':main()
