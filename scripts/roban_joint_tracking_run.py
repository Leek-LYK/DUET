"""Supervise one explicitly requested scratch training run; never auto-restart."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time


def main():
  parser=argparse.ArgumentParser()
  parser.add_argument('--output-dir',required=True)
  args=parser.parse_args()
  root=Path(__file__).resolve().parents[1]
  out=Path(args.output_dir).resolve();out.mkdir(parents=True,exist_ok=True)
  if (out/'launch.json').exists():
    raise RuntimeError('Run already launched; inspect its process/exit state before any new launch')
  validation=json.loads((root/'outputs/roban_joint_tracking/validation/validation.json').read_text())
  assert validation['status']=='passed'
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='7',PYTHONPATH=str(root),
           PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MUJOCO_GL='egl')
  command=[str(root/'.venv/bin/python'),'-B','-u','scripts/train.py',
    'Roban-S22-JointTracking-Flat',
    '--env.scene.num-envs','2048','--agent.max-iterations','25001',
    '--agent.save-interval','2000','--agent.seed','1','--agent.run-name','scratch_v1',
    '--agent.logger','tensorboard','--enable-nan-guard','True']
  with tarfile.open(out/'source.tar.gz','w:gz') as archive:
    archive.add(root/'src',arcname='src',filter=lambda x:None if '__pycache__' in x.name else x)
    for name in ['train.py','roban_joint_tracking_validate.py','roban_joint_tracking_run.py']:
      archive.add(root/'scripts'/name,arcname='scripts/'+name)
  manifest={'created_at':datetime.now().astimezone().isoformat(),'supervisor_pid':os.getpid(),
    'command':command,'physical_gpu':7,'route':'from_scratch','num_envs':2048,
    'planned_last_iteration':25000,'save_interval':2000,'logger':'tensorboard',
    'validation':validation,'source_sha256':hashlib.sha256((out/'source.tar.gz').read_bytes()).hexdigest(),
    'goal':'lower-body locomotion plus upper-body tracking, all 21 position targets under policy control',
    'success_scope':'training exit alone is insufficient; full-distribution held-out tracking/locomotion evaluation required'}
  start=time.time()
  with (out/'train.log').open('w') as log:
    process=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
    manifest['train_pid']=process.pid
    (out/'launch.json').write_text(json.dumps(manifest,indent=2))
    code=process.wait()
  (out/'exit.json').write_text(json.dumps({'exit_code':code,
    'finished_at':datetime.now().astimezone().isoformat(),'elapsed_seconds':time.time()-start},indent=2))
  return code


if __name__=='__main__':sys.exit(main())
