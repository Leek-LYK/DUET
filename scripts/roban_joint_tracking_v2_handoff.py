"""Finish a saved V1 handoff when distillation completed before its checkpoint."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import time


def cmdline(pid):
  try:return Path(f'/proc/{pid}/cmdline').read_bytes().decode().replace('\0',' ')
  except FileNotFoundError:return ''


def main():
  p=argparse.ArgumentParser();p.add_argument('--previous-active-run',type=Path,required=True)
  p.add_argument('--distill-dir',type=Path,required=True);p.add_argument('--bootstrap-dir',type=Path,required=True)
  args=p.parse_args();root=Path(__file__).resolve().parents[1]
  assert json.loads((args.distill_dir/'exit.json').read_text())['exit_code']==0
  assert json.loads((args.distill_dir/'result.json').read_text())['supervised_gate_passed']
  old=json.loads(args.previous_active_run.read_text());pid=old['train_pid'];run=Path(old['run_dir'])
  if not cmdline(pid):raise RuntimeError('Old training is already terminal; inspect its exit record')
  started=Path(f'/proc/{pid}/stat').read_text().split()[21]
  destination=args.distill_dir/'handoff_from_v1.json'
  while True:
    command=cmdline(pid)
    if not command:raise RuntimeError('Old training ended before the planned handoff')
    assert 'scripts/train.py' in command and 'Roban-S22-JointTracking-Flat' in command
    assert Path(f'/proc/{pid}/stat').read_text().split()[21]==started
    try:
      ack=json.loads((run/'joint_tracking_contract.json').read_text())['checkpoint']
      iteration=int(re.search(r'model_(\d+)',ack).group(1))
    except (json.JSONDecodeError,KeyError,AttributeError):time.sleep(2);continue
    if iteration<10000 or not (run/ack).is_file():time.sleep(5);continue
    record={'created_at':datetime.now().astimezone().isoformat(),'status':'intentional_switch_at_saved_checkpoint',
      'old_pid':pid,'old_checkpoint':str((run/ack).resolve()),
      'old_checkpoint_sha256':hashlib.sha256((run/ack).read_bytes()).hexdigest(),
      'distillation_result':str((args.distill_dir/'result.json').resolve()),
      'reason':'V1 height and nominal tracking review did not meet the objective; proceed with the authorized distilled locomotion route.',
      'review':str(root/'outputs/roban_joint_tracking/review_8000.json')}
    with destination.open('x') as f:json.dump(record,f,indent=2)
    os.kill(pid,signal.SIGTERM)
    deadline=time.monotonic()+30
    while cmdline(pid) and time.monotonic()<deadline:time.sleep(1)
    record['old_process_terminal']=not bool(cmdline(pid));destination.write_text(json.dumps(record,indent=2))
    assert record['old_process_terminal'],'SIGTERM was sent but the old process is still live; inspect it'
    pointer={'stage':'bootstrap_evaluation_v2','task':'Roban-S22-JointTracking-V2-Flat',
      'distill_output_dir':str(args.distill_dir.resolve()),'bootstrap_output_dir':str(args.bootstrap_dir.resolve()),
      'bootstrap_pid':json.loads((args.bootstrap_dir/'launch.json').read_text())['pid'],
      'physical_gpu':7,'num_envs':2048,'previous_ppo_run':old,'handoff':record,
      'next_actions':['Wait for bootstrap closed-loop evaluation and inspect every gate.','Start formal V2 PPO only if bootstrap validation passes.','Set up task-aware V2 checkpoint evaluation with the original heavy-load protocol.']}
    for path in [root/'outputs/roban_joint_tracking/active_run.json',root/'outputs/roban_joint_tracking_v2/active_run.json']:
      path.write_text(json.dumps(pointer,indent=2))
    print(json.dumps(record),flush=True);return


if __name__=='__main__':main()
