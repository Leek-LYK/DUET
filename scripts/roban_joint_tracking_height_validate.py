"""Check the precision kernel and exact PPO state restoration before cutover."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch
import src.tasks
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg,load_rl_cfg,load_runner_cls
from src.tasks.common.mdp.rewards import track_base_height
from src.tasks.duet.config.roban.joint_tracking_v2 import height_reward_scaled,height_precision_curriculum
from roban_joint_tracking_height_resume import configure_height_precision,TASK


def main():
  p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True)
  p.add_argument('--out',type=Path,required=True);args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
  torch.set_num_threads(2)
  source=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
  iteration=source['iter'];counter=source['infos']['env_state']['common_step_counter']
  source['iter']=iteration+1;bridge=args.out/'bridge.pt';torch.save(source,bridge)
  cfg=load_env_cfg(TASK);cfg.scene.num_envs=64
  configure_height_precision(cfg,counter,1000)
  cfg.sim.nan_guard.output_dir=str(args.out/'nan')
  raw=ManagerBasedRlEnv(cfg=cfg,device='cuda:0');env=RslRlVecEnvWrapper(raw)
  rl=load_rl_cfg(TASK);rl.save_interval=2;rl.initial_actor_checkpoint=None
  runner=load_runner_cls(TASK)(env,asdict(rl),str(args.out/'ppo'),device='cuda:0')
  runner.load(str(bridge),strict=True,map_location='cuda:0')
  assert runner.current_learning_iteration==iteration+1
  assert raw.common_step_counter==counter
  for key,value in source['actor_state_dict'].items():
    assert torch.equal(runner.alg.actor.state_dict()[key].cpu(),value.cpu()),key
  for key,value in source['critic_state_dict'].items():
    assert torch.equal(runner.alg.critic.state_dict()[key].cpu(),value.cpu()),key
  params=raw.reward_manager.get_term_cfg('track_base_height').params
  asset=raw.scene['robot'];feet=params['asset_cfg'].site_ids
  for progress,expected_scale in [(0.,4.),(.5,8.25),(1.,12.5),(2.,12.5)]:
    raw.common_step_counter=counter+int(24*1000*progress)
    actual=height_precision_curriculum(raw,None,counter,counter+24000)
    assert abs(float(actual)-expected_scale)<1e-6
    base=track_base_height(raw,params['command_name'],params['ankle_sole_distance'],params['asset_cfg'])
    new=height_reward_scaled(raw,**params)
    error=(asset.data.root_link_pos_w[:,2]-asset.data.site_pos_w[:,feet,2].min(1).values
           +params['ankle_sole_distance']-raw.command_manager.get_command(params['command_name'])[:,0]).abs()
    assert torch.allclose(new,torch.exp(-error*expected_scale),atol=2e-7)
    if progress==0:assert torch.equal(new,base)
  raw.common_step_counter=counter;height_precision_curriculum(raw,None,counter,counter+24000)
  runner.learn(num_learning_iterations=3,init_at_random_ep_len=True)
  assert runner.current_learning_iteration==iteration+3
  assert raw.common_step_counter==counter+72
  assert all(torch.isfinite(v).all() for v in runner.alg.actor.state_dict().values())
  report={'status':'passed','source_iteration':iteration,'first_update_label':iteration+1,
    'counter_after_three_updates':raw.common_step_counter,'kernel_start_bitwise_equal':True,
    'height_length_scale_start_m':.25,'height_length_scale_end_m':.08,
    'scope':'Exact actor/critic restoration, kernel/curriculum checks and 3 PPO updates; not performance acceptance'}
  (args.out/'validation.json').write_text(json.dumps(report,indent=2));print(report,flush=True);env.close()


if __name__=='__main__':main()
