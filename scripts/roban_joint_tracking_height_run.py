"""Supervise a validated, checkpoint-preserving height-precision continuation."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tarfile
import time


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def cmdline(pid):
  try:return Path(f'/proc/{pid}/cmdline').read_bytes().decode().replace('\0',' ')
  except FileNotFoundError:return ''


def main():
  p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
  p.add_argument('--previous-active-run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
  args=p.parse_args();root=Path(__file__).resolve().parents[1];out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
  if (out/'supervisor.json').exists():raise FileExistsError('Continuation already has a supervisor record')
  validation=root/'outputs/roban_joint_tracking_v2/validation/height_precision_resume4000/validation.json'
  check=json.loads(validation.read_text());assert check['status']=='passed' and check['source_iteration']==4000
  assert args.checkpoint.name=='model_4000.pt'
  previous=json.loads(args.previous_active_run.read_text());pid=previous['train_pid'];command=cmdline(pid)
  assert 'scripts/train.py' in command and 'Roban-S22-JointTracking-V2-Flat' in command
  assert args.checkpoint.resolve().parent==Path(previous['run_dir']).resolve()
  logpath=Path(previous['output_dir'])/'train.log'
  with logpath.open('rb') as stream:stream.seek(max(0,logpath.stat().st_size-64000));tail=stream.read().decode(errors='replace')
  last=int(re.findall(r'Learning iteration (\d+)/',tail)[-1])
  record={'created_at':datetime.now().astimezone().isoformat(),'old_pid':pid,
    'source_checkpoint':str(args.checkpoint.resolve()),'source_sha256':digest(args.checkpoint),
    'last_logged_iteration':last,'last_logged_unsaved_updates_not_transferred':max(0,last-4000),
    'reason':'Matched 4k height probes show regression despite improved upper tracking; continue with explicit gradual height error scaling.',
    'validation':str(validation),'scope':'Preserves the saved learning state, not in-flight updates or environment/RNG state.'}
  (out/'handoff.json').write_text(json.dumps(record,indent=2))
  os.kill(pid,signal.SIGTERM);deadline=time.monotonic()+30
  while cmdline(pid) and time.monotonic()<deadline:time.sleep(1)
  assert not cmdline(pid),'Old training did not terminate; inspect before launching another'
  with tarfile.open(out/'source.tar.gz','w:gz') as archive:
    archive.add(root/'src',arcname='src',filter=lambda item:None if '__pycache__' in item.name else item)
    for file in (root/'scripts').glob('roban_joint_tracking*.py'):archive.add(file,arcname='scripts/'+file.name)
    archive.add(root/'scripts/train.py',arcname='scripts/train.py')
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='7',PYTHONPATH=str(root),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MUJOCO_GL='egl')
  launch=[str(root/'.venv/bin/python'),'-B','-u','scripts/roban_joint_tracking_height_resume.py',
    '--task','Roban-S22-JointTracking-V2-Flat','--checkpoint',str(args.checkpoint.resolve()),'--out',str(out)]
  state={'created_at':datetime.now().astimezone().isoformat(),'supervisor_pid':os.getpid(),
    'command':launch,'physical_gpu':7,'num_envs':2048,'source_sha256':digest(out/'source.tar.gz'),
    'status':'active','handoff':record}
  with (out/'train.log').open('w') as log:
    proc=subprocess.Popen(launch,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    state['pid']=proc.pid;(out/'supervisor.json').write_text(json.dumps(state,indent=2))
    code=proc.wait()
  state['status']='finished' if code==0 else 'failed';state['exit_code']=code;state['finished_at']=datetime.now().astimezone().isoformat()
  (out/'supervisor.json').write_text(json.dumps(state,indent=2));(out/'exit.json').write_text(json.dumps({'exit_code':code,'finished_at':state['finished_at']}))


if __name__=='__main__':main()
