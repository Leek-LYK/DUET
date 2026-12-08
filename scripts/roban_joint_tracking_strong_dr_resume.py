"""Continue checkpoint 28000 with progressive motor/reset DR and terrain."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import tarfile

import torch
import src.tasks
from src.tasks.duet.config.roban.joint_tracking_strong_dr import TASK, START_STEP
from train import TrainConfig, run_train


def main():
  parser = argparse.ArgumentParser()
  parser.add_argument('--checkpoint', type=Path, required=True)
  parser.add_argument('--out', type=Path, required=True)
  parser.add_argument('--updates', type=int, default=12000)
  parser.add_argument('--num-envs', type=int, default=2048)
  parser.add_argument('--validation', type=Path, required=True)
  args = parser.parse_args()
  if args.updates <= 0:
    raise ValueError('updates must be positive')
  if os.environ.get('CUDA_VISIBLE_DEVICES') != '7':
    raise RuntimeError('This experiment is authorized on physical GPU 7; set CUDA_VISIBLE_DEVICES=7')
  validation = json.loads(args.validation.read_text())
  assert validation['status'] == 'passed'
  source_path = args.checkpoint.resolve()
  source = torch.load(source_path, map_location='cpu', weights_only=False)
  iteration = int(source['iter'])
  counter = int(source['infos']['env_state']['common_step_counter'])
  assert iteration == 28000 and counter == START_STEP, (iteration, counter)
  assert source['actor_state_dict']['mlp.0.weight'].shape[1] == 91
  args.out.mkdir(parents=True, exist_ok=True)
  if (args.out / 'resume.json').exists():
    raise FileExistsError('This continuation output already has a resume record')
  cfg = TrainConfig.from_task(TASK)
  cfg.env.scene.num_envs = args.num_envs
  cfg.env.sim.nan_guard.enabled = True
  cfg.env.sim.nan_guard.output_dir = str(args.out.resolve() / 'nan_dumps')
  cfg.agent.seed = 11
  cfg.agent.initial_actor_checkpoint = None
  cfg.agent.logger = 'tensorboard'
  cfg.agent.upload_model = False
  cfg.agent.max_iterations = args.updates
  cfg.agent.save_interval = 1000
  stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
  root = Path(__file__).resolve().parents[1]
  experiment = root / 'logs/rsl_rl' / cfg.agent.experiment_name
  bridge_dir = experiment / f'resume_bridge_{iteration}_{stamp}'
  bridge_dir.mkdir(parents=True, exist_ok=False)
  # rsl_rl saves the last COMPLETED label, but learn() starts at that label.
  # Change only the private copy's label to avoid repeating update 25000.
  source['iter'] = iteration + 1
  bridge = bridge_dir / 'checkpoint_resume_bridge.pt'
  torch.save(source, bridge)
  cfg.agent.resume = True
  cfg.agent.load_run = '^' + re.escape(bridge_dir.name) + '$'
  cfg.agent.load_checkpoint = '^checkpoint_resume_bridge[.]pt$'
  cfg.agent.run_name = f'strong_dr_terrain_resume{iteration}'
  run_dir = experiment / f'{stamp}_{cfg.agent.run_name}'
  report = {
    'source_checkpoint': str(source_path),
    'source_sha256': hashlib.sha256(source_path.read_bytes()).hexdigest(),
    'validation': str(args.validation.resolve()),
    'bridge': str(bridge), 'task': TASK, 'run_dir': str(run_dir),
    'first_update': iteration + 1, 'last_update': iteration + args.updates,
    'additional_updates': args.updates, 'saved_common_step_counter': counter,
    'expected_final_common_step_counter': counter + args.updates * 24,
    'num_envs': args.num_envs, 'seed': 11, 'physical_gpu': 7,
    'delay_physics_steps': [0, 4], 'physics_dt': .005,
    'curriculum_relative_updates': {'DR_full': 5000, 'terrain_full': 8000},
    'scope': 'Actor, critic, normalization, Adam and curriculum counter restored. Environment and RNG restart.',
    'created_at': datetime.now().astimezone().isoformat(),
  }
  assert report['source_sha256'] == validation['source_sha256']
  with tarfile.open(args.out / 'source.tar.gz', 'w:gz') as archive:
    archive.add(root / 'src', arcname='src',
                filter=lambda item: None if '__pycache__' in item.name else item)
    for name in ('train.py', 'roban_joint_tracking_strong_dr_resume.py', 'roban_joint_tracking_strong_dr_validate.py'):
      archive.add(root / 'scripts' / name, arcname='scripts/' + name)
  (args.out / 'resume.json').write_text(json.dumps(report, indent=2))
  print('STRONG_DR_RESUME', json.dumps(report), flush=True)
  run_train(TASK, cfg, run_dir)
  report['status'] = 'finished'
  report['finished_at'] = datetime.now().astimezone().isoformat()
  (args.out / 'completed.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
  main()
