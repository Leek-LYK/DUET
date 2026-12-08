"""GPU7 first-line bring-up / fresh training for the 12-leg + 9-reference policy."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import torch
import shutil
import src.tasks
from src.tasks.duet.config.roban.waist_tracking import TASK
from roban_contact_precision import install
from train import TrainConfig, run_train


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='7'
    install()
    cfg=TrainConfig.from_task(TASK)
    assert not cfg.agent.resume and cfg.agent.initial_actor_checkpoint is None
    if args.smoke:
        cfg.env.scene.num_envs=64
        cfg.agent.max_iterations=3
    else:
        assert cfg.env.scene.num_envs==4096
    root=Path(__file__).resolve().parents[1]/'logs/rsl_rl'/cfg.agent.experiment_name
    folder=root/(datetime.now().strftime('%Y%m%d_%H%M%S')+('_smoke' if args.smoke else '_scratch'))
    folder.mkdir(parents=True)
    cfg.env.sim.nan_guard.output_dir=str(folder/'nan_dumps')
    import src.tasks.duet.config.roban.waist_tracking as task_module
    for source in (Path(__file__),Path(task_module.__file__),Path(__file__).with_name('roban_contact_precision.py')):
        shutil.copyfile(source,folder/source.name)
    print('WAIST_RUN',folder,flush=True)
    run_train(TASK,cfg,folder)
    last=cfg.agent.max_iterations-1
    payload=torch.load(folder/f'model_{last}.pt',map_location='cpu',weights_only=False)
    assert payload['iter']==last
    (folder/'completed.txt').write_text(f'{last+1} updates\n')
