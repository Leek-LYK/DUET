"""Validate a completed distilled actor before allowing joint PPO startup."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def means(rows):
  n=sum(r['valid_samples_before_first_done'] for r in rows)
  if not n:raise RuntimeError('No surviving samples; cannot accept bootstrap')
  return {k:sum(r['means'][k]*r['valid_samples_before_first_done'] for r in rows if r['means'])/n
          for k in next(r['means'] for r in rows if r['means'])}


def main():
  p=argparse.ArgumentParser();p.add_argument('--distill-dir',type=Path,required=True)
  p.add_argument('--out',type=Path,required=True)
  p.add_argument('--baseline-dir',type=Path,default=Path('outputs/roban_joint_tracking/evaluation_milestones_scratch_v1'))
  args=p.parse_args();root=Path(__file__).resolve().parents[1]
  result=json.loads((args.distill_dir/'result.json').read_text())
  assert result['supervised_gate_passed'] and not result['validation_only']
  actor=args.distill_dir/'actor_final.pt';assert digest(actor)==result['actor_sha256']
  args.out.mkdir(parents=True,exist_ok=True)
  if (args.out/'launch.json').exists():raise FileExistsError('Inspect existing bootstrap process before starting another')
  manifest={'started_at':datetime.now().astimezone().isoformat(),'pid':os.getpid(),
    'actor':str(actor.resolve()),'actor_sha256':digest(actor),'jobs':[]}
  (args.out/'launch.json').write_text(json.dumps(manifest,indent=2))
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='7',PYTHONPATH=str(root),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2')
  pairs={}
  for mode in ['fixed','random_stress']:
    command=[str(root/'.venv/bin/python'),'-B','-u','scripts/roban_joint_tracking_evaluate.py',
      '--checkpoint',str(actor.resolve()),'--task','Roban-S22-JointTracking-V2-Flat',
      '--load-protocol','training_v1','--seed','101','102','--warmup','2',
      '--num-envs','512' if mode=='random_stress' else '64',
      '--seconds','20' if mode=='random_stress' else '10',
      '--out',str((args.out/(mode+'.json')).resolve())]
    if mode=='random_stress':command+=['--scenario','random_distribution','--stress']
    with (args.out/(mode+'.log')).open('w') as log:
      proc=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
      job={'mode':mode,'command':command,'pid':proc.pid};manifest['jobs'].append(job)
      (args.out/'launch.json').write_text(json.dumps(manifest,indent=2))
      job['exit_code']=proc.wait()
    (args.out/'launch.json').write_text(json.dumps(manifest,indent=2))
    if job['exit_code']:raise RuntimeError(f'{mode} evaluation failed; inspect log')
    baseline=json.loads((args.baseline_dir/('baseline_'+mode+'.json')).read_text())
    candidate=json.loads((args.out/(mode+'.json')).read_text())
    assert baseline['checkpoint_sha256']==result['teacher_sha256']
    assert candidate['checkpoint_sha256']==result['actor_sha256']
    expected=18 if mode=='fixed' else 2
    assert len(baseline['results'])==len(candidate['results'])==expected
    pairs[mode]=(baseline['results'],candidate['results'])
  checks={};statistics={}
  for mode,(baseline,candidate) in pairs.items():
    b=means(baseline);c=means(candidate);statistics[mode]={'teacher':b,'distilled':c}
    checks[mode+'_survival']=all(r['survival_fraction']>=.98 for r in candidate)
    checks[mode+'_vxy']=c['vxy_error_m_s']<=1.25*b['vxy_error_m_s']+.01
    checks[mode+'_height']=c['height_error_m']<=1.5*b['height_error_m']+.005
    checks[mode+'_yaw']=c['yaw_error_rad_s']<=1.5*b['yaw_error_rad_s']+.01
    if mode=='fixed':
      old={(r['seed'],r['scenario']):r for r in baseline}
      checks['paired_references_match']=all(r['reference_sha256']==old[(r['seed'],r['scenario'])]['reference_sha256'] for r in candidate)
      checks['deep_squat_preserved']=all(r['means'] and r['means']['height_error_m']<=.04 for r in candidate if r['scenario']=='deep_squat_arms')
      checks['low_walk_height_preserved']=all(r['means'] and r['means']['height_error_m']<=.04 for r in candidate if r['scenario']=='low_walk_arms')
  report={'created_at':datetime.now().astimezone().isoformat(),'actor_sha256':digest(actor),
    'passed':all(checks.values()),'checks':checks,'statistics':statistics,
    'scope':'Bootstrap locomotion preservation only; arm corrections are still zero. Passing permits formal joint PPO, not completion of the user goal.'}
  (args.out/'bootstrap_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':main()
