"""Continue the same V2 PPO state with a gradual height-precision curriculum.

The private bridge's iter is the NEXT update label, avoiding a repeated saved
iteration. Actor, critic, normalization and Adam states are unchanged.
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

import torch
import src.tasks
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from src.tasks.duet.config.roban.joint_tracking_v2 import height_reward_scaled,height_precision_curriculum
from train import TrainConfig,launch_training

TASK='Roban-S22-JointTracking-V2-Flat'


def configure_height_precision(cfg,start_step,ramp_iterations=1000):
  cfg.rewards['track_base_height'].func=height_reward_scaled
  cfg.rewards['track_base_height'].params['error_scale']=4.
  cfg.curriculum['height_error_scale']=CurriculumTermCfg(func=height_precision_curriculum,
    params={'start_step':start_step,'end_step':start_step+24*ramp_iterations,
            'start_scale':4.,'end_scale':12.5})


def main():
  p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
  p.add_argument('--task',choices=[TASK],default=TASK)
  p.add_argument('--out',type=Path,required=True);p.add_argument('--ramp-iterations',type=int,default=1000)
  args=p.parse_args();root=Path(__file__).resolve().parents[1]
  source=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
  iteration=int(source['iter']);counter=int(source['infos']['env_state']['common_step_counter'])
  assert iteration<25000 and counter==(iteration+1)*24
  args.out.mkdir(parents=True,exist_ok=True)
  if (args.out/'resume.json').exists():raise FileExistsError('Resume output already exists')
  cfg=TrainConfig.from_task(TASK)
  stamp=datetime.now().strftime('%Y%m%d_%H%M%S')
  bridge_dir=root/'logs/rsl_rl/DUET_Roban_JointTracking_V2'/f'height_bridge_{iteration}_{stamp}'
  bridge_dir.mkdir(parents=True)
  source['iter']=iteration+1
  bridge=bridge_dir/'checkpoint_resume_bridge.pt';torch.save(source,bridge)
  cfg.env.scene.num_envs=2048;cfg.env.seed=11
  configure_height_precision(cfg.env,counter,args.ramp_iterations)
  cfg.env.sim.nan_guard.enabled=True;cfg.env.sim.nan_guard.output_dir=str(args.out/'nan')
  cfg.agent.initial_actor_checkpoint=None
  cfg.agent.resume=True;cfg.agent.load_run='^'+re.escape(bridge_dir.name)+'$'
  cfg.agent.load_checkpoint='^checkpoint_resume_bridge[.]pt$'
  cfg.agent.max_iterations=25000-iteration;cfg.agent.save_interval=2000
  cfg.agent.seed=11;cfg.agent.logger='tensorboard';cfg.agent.run_name=f'height_precision_resume{iteration}'
  report={'source_checkpoint':str(args.checkpoint.resolve()),'source_sha256':hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
    'bridge':str(bridge),'bridge_sha256':hashlib.sha256(bridge.read_bytes()).hexdigest(),
    'next_iteration':iteration+1,'target_iteration':25000,'remaining_updates':25000-iteration,
    'saved_common_step_counter':counter,'height_error_scale':{'start':4.,'end':12.5,'ramp_iterations':args.ramp_iterations},
    'scope':'Learning-state continuation; environment/RNG states are not serialized and are reset.'}
  (args.out/'resume.json').write_text(json.dumps(report,indent=2));print('HEIGHT_RESUME',json.dumps(report),flush=True)
  launch_training(TASK,cfg)


if __name__=='__main__':main()
