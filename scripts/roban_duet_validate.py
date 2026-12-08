"""Validate Roban DUET's source physics, joints, home pose, and mirror map."""
import hashlib
import json
from pathlib import Path
import numpy as np
import mujoco
from mjlab.entity import Entity
from src.assets.robots.roban import (ACTUATOR_PARAMS, ARM_JOINTS, HOME_JOINTS,
  JOINTS, LOWER_JOINTS, XML, XML_SHA256, get_spec, robot_cfg)
from src.tasks.common.mdp.symmetry import _joint_perm_sign


def digest(path):
  return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def mate(n):
  for l, r in (('leg_l','leg_r'), ('zarm_l','zarm_r'), ('l_handball','r_handball')):
    if n.startswith(l): return r+n[len(l):]
    if n.startswith(r): return l+n[len(r):]
  return n


def main():
  assert digest(XML) == XML_SHA256
  raw = mujoco.MjModel.from_xml_path(str(XML))
  entity = Entity(robot_cfg())
  model = entity.spec.compile()
  assert (raw.nq, raw.nv, raw.nu) == (28,27,21)
  assert (model.nq, model.nv, model.nu) == (28,27,21)
  assert tuple(entity.joint_names) == JOINTS
  assert tuple(entity.actuator_names) == JOINTS
  assert len(LOWER_JOINTS) == 13 and len(ARM_JOINTS) == 8
  assert np.allclose(raw.body_mass, model.body_mass, rtol=0, atol=1e-12)
  assert np.allclose(raw.body_inertia, model.body_inertia, rtol=0, atol=1e-12)
  assert np.allclose(raw.jnt_axis, model.jnt_axis, rtol=0, atol=1e-12)
  assert np.allclose(raw.jnt_range, model.jnt_range, rtol=0, atol=1e-12)
  assert np.allclose(raw.geom_pos, model.geom_pos, rtol=0, atol=1e-12)
  assert np.allclose(raw.geom_size, model.geom_size, rtol=0, atol=1e-12)
  for name in JOINTS:
    j=model.joint(name).id; low,high=model.jnt_range[j]; mid=(low+high)/2
    low=mid+(low-mid)*.9; high=mid+(high-mid)*.9
    assert low <= HOME_JOINTS[name] <= high, (name,HOME_JOINTS[name],low,high)
    i=list(entity.actuator_names).index(name)
    kp,kd,effort=ACTUATOR_PARAMS[name]
    assert np.isclose(model.actuator_gainprm[i,0],kp)
    assert np.isclose(model.actuator_biasprm[i,2],-kd)
    assert np.allclose(model.actuator_forcerange[i],[-effort,effort])
  data=mujoco.MjData(model)
  joint_ids=np.array([model.joint(n).id for n in JOINTS])
  qids=model.jnt_qposadr[joint_ids]
  data.qpos[2]=.765
  data.qpos[qids]=[HOME_JOINTS[n] for n in JOINTS]
  mujoco.mj_forward(model,data)
  heights=[float(data.site_xpos[model.site(n).id,2]) for n in ('left_foot','right_foot')]
  assert all(abs(h-.005)<.002 for h in heights), heights
  perm,sign=_joint_perm_sign(list(JOINTS))
  M=np.diag([1,-1,1]); max_pos=max_rot=0.0
  bodies=['base_link','waist_yaw_link']+[f'leg_{s}{i}_link' for s in 'lr' for i in range(1,7)]
  bodies += [f'zarm_{s}{i}_link' for s in 'lr' for i in range(1,5)]+['l_handball','r_handball']
  rng=np.random.default_rng(42)
  for _ in range(5):
    q=np.array([HOME_JOINTS[n] for n in JOINTS])+rng.uniform(-.1,.1,len(JOINTS))
    data.qpos[qids]=q; mujoco.mj_forward(model,data)
    original={n:(data.xpos[model.body(n).id].copy(),data.xmat[model.body(n).id].reshape(3,3).copy()) for n in bodies}
    data.qpos[qids]=q[perm]*sign; mujoco.mj_forward(model,data)
    for n in bodies:
      pos,rot=original[n]; j=model.body(mate(n)).id
      max_pos=max(max_pos,float(np.max(np.abs(data.xpos[j]-M@pos))))
      max_rot=max(max_rot,float(np.max(np.abs(data.xmat[j].reshape(3,3)-M@rot@M))))
  assert max_pos<1e-5 and max_rot<1e-5, (max_pos,max_rot)
  print(json.dumps({'status':'passed','source_mjcf_sha256':XML_SHA256,
    'nq_nv_nu':[model.nq,model.nv,model.nu],'body_mass_kg':sum(model.body_mass),
    'joints':list(JOINTS),'policy_action_joints':list(LOWER_JOINTS),
    'foot_site_height_m':heights,'mirror_max_position_error_m':max_pos,
    'mirror_max_rotation_matrix_error':max_rot},indent=2))

if __name__=='__main__':main()
