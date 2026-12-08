"""Supervise distillation/formal V2 stages and an explicit saved V1 handoff."""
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


def write(path,payload):
  temp=path.with_suffix('.tmp');temp.write_text(json.dumps(payload,indent=2));temp.replace(path)


def command_line(pid):
  try:return Path(f'/proc/{pid}/cmdline').read_bytes().decode().replace('\0',' ')
  except FileNotFoundError:return ''


def main():
  p=argparse.ArgumentParser();p.add_argument('--stage',choices=['distill','formal'],required=True)
  p.add_argument('--out',type=Path,required=True);p.add_argument('--actor',type=Path)
  p.add_argument('--bootstrap-validation',type=Path);p.add_argument('--previous-active-run',type=Path)
  p.add_argument('--updates',type=int,default=2500);p.add_argument('--resume-actor',type=Path)
  p.add_argument('--teacher',type=Path,default=Path('logs/rsl_rl/2026-11-11_09-12-07-Locomotion-Continue10000-Roban_S22_21dof/model_25000.pt'))
  args=p.parse_args();root=Path(__file__).resolve().parents[1];out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
  if (out/'supervisor.json').exists():raise FileExistsError('Inspect the existing stage handle before launching another')
  mechanical=root/'outputs/roban_joint_tracking_v2/validation/mechanics_retry2/validation.json'
  assert json.loads(mechanical.read_text())['status']=='passed'
  previous=json.loads(args.previous_active_run.read_text()) if args.previous_active_run else None
  previous_start=None
  if previous and command_line(previous['train_pid']):
    previous_start=Path(f"/proc/{previous['train_pid']}/stat").read_text().split()[21]
  python=str(root/'.venv/bin/python')
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='7',PYTHONPATH=str(root),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='4',MUJOCO_GL='egl')
  if args.stage=='distill':
    command=[python,'-B','-u','scripts/roban_joint_tracking_distill.py',
      '--teacher',str(args.teacher.resolve()),'--out',str(out),'--num-envs','2048','--updates',str(args.updates)]
    if args.resume_actor:command+=['--resume-actor',str(args.resume_actor.resolve())]
    logfile=out/'distill.log'
  else:
    if not args.actor or not args.bootstrap_validation:raise ValueError('Formal training requires a validated distilled actor')
    validation=json.loads(args.bootstrap_validation.read_text())
    assert validation['passed'] and validation['actor_sha256']==digest(args.actor)
    result=json.loads((args.actor.parent/'result.json').read_text())
    assert result['supervised_gate_passed'] and not result['validation_only']
    command=[python,'-B','-u','scripts/train.py','Roban-S22-JointTracking-V2-Flat',
      '--env.scene.num-envs','2048','--agent.max-iterations','25001','--agent.save-interval','2000',
      '--agent.seed','11','--agent.run-name','distilled_v2','--agent.logger','tensorboard',
      '--agent.initial-actor-checkpoint',str(args.actor.resolve()),'--enable-nan-guard','True']
    logfile=out/'train.log'
  with tarfile.open(out/'source.tar.gz','w:gz') as archive:
    archive.add(root/'src',arcname='src',filter=lambda item:None if '__pycache__' in item.name else item)
    for file in (root/'scripts').glob('roban_joint_tracking*.py'):
      archive.add(file,arcname='scripts/'+file.name)
    archive.add(root/'scripts/train.py',arcname='scripts/train.py')
  state={'created_at':datetime.now().astimezone().isoformat(),'supervisor_pid':os.getpid(),
    'stage':args.stage,'command':command,'physical_gpu':7,'num_envs':2048,
    'mechanical_validation':str(mechanical),'source_sha256':digest(out/'source.tar.gz'),'status':'active'}
  started=time.time();handoff_done=False
  with logfile.open('w') as log:
    child=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
    state['pid']=child.pid;write(out/'supervisor.json',state)
    while child.poll() is None:
      state['heartbeat']=datetime.now().astimezone().isoformat()
      if previous and not handoff_done and previous_start and logfile.exists():
        with logfile.open('rb') as current_log:
          current_log.seek(max(0,logfile.stat().st_size-64000));tail=current_log.read().decode(errors='replace')
        run=Path(previous['run_dir']);contract_path=run/'joint_tracking_contract.json'
        checkpoint=None
        if contract_path.exists():
          try:
            ack=json.loads(contract_path.read_text())['checkpoint'];iteration=int(re.search(r'model_(\d+)',ack).group(1))
            if iteration>=10000 and (run/ack).is_file():checkpoint=run/ack
          except (json.JSONDecodeError,KeyError,AttributeError):pass
        if checkpoint and 'DISTILL ' in tail:
          pid=previous['train_pid'];cmd=command_line(pid)
          same_process=bool(cmd) and Path(f'/proc/{pid}/stat').read_text().split()[21]==previous_start
          if same_process and 'scripts/train.py' in cmd and 'Roban-S22-JointTracking-Flat' in cmd:
            handoff={'created_at':state['heartbeat'],'status':'intentional_switch_at_saved_checkpoint',
              'old_pid':pid,'old_checkpoint':str(checkpoint),'old_checkpoint_sha256':digest(checkpoint),
              'new_distill_pid':child.pid,'mechanical_validation':str(mechanical),
              'reason':'V1 8k closed-loop review found inadequate height tracking, nominal arm bias and frequent clipping; use the authorized distill-then-train route.',
              'review':str(root/'outputs/roban_joint_tracking/review_8000.json')}
            write(out/'handoff_from_v1.json',handoff)
            os.kill(pid,signal.SIGTERM)
            handoff_done=True;state['v1_handoff']=handoff
            pointer={'stage':'locomotion_distillation_v2','task':'Roban-S22-JointTracking-V2-Flat',
              'distill_pid':child.pid,'distill_output_dir':str(out),'supervisor_pid':os.getpid(),
              'num_envs':2048,'physical_gpu':7,'previous_ppo_run':previous,
              'next_actions':['Verify distillation fit and held-out locomotion/height.','Only then start joint PPO with the distilled actor.','Evaluate original heavy-load protocol and nominal empty-hand tracking.']}
            write(root/'outputs/roban_joint_tracking/active_run.json',pointer)
            write(root/'outputs/roban_joint_tracking_v2/active_run.json',pointer)
            print('V1_HANDOFF',json.dumps(handoff),flush=True)
      write(out/'supervisor.json',state);time.sleep(5)
    code=child.returncode
  state['status']='finished' if code==0 else 'failed';state['exit_code']=code
  state['finished_at']=datetime.now().astimezone().isoformat();state['elapsed_seconds']=time.time()-started
  write(out/'supervisor.json',state);write(out/'exit.json',{'exit_code':code,'finished_at':state['finished_at']})


if __name__=='__main__':main()
