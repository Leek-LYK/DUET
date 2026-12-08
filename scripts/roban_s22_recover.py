"""Resume 48K-study PPO after a failed rollout, preserving accepted checkpoints."""
import argparse
from dataclasses import fields
from datetime import datetime
from pathlib import Path
import json
import os
import subprocess
import sys

import torch
from roban_s22_48k_experiment import (
    ROOT, TASK, FocusCfg, RobanVelocityCommandMixCfg, Runner, StrongDRRunner,
    load_env_cfg, load_rl_cfg, register_mjlab_task, TrainConfig, run_train,
)

BASE = ROOT/'logs/rsl_rl/DUET_Roban_48K_Sustained'
INITIAL = {'control':49000,'focus':50000}
FINAL = 52000
NAMES = ('qpos','qvel','qacc','qacc_warmstart','sensordata')

class RecoverRunner(Runner):
    def load(self,path,*args,**kwargs):
        StrongDRRunner.load(self,path,*args,**kwargs)
        raw=self.env.unwrapped
        it=self.current_learning_iteration
        assert raw.common_step_counter==24*(it+1)
        self.current_learning_iteration=it+1
        with torch.inference_mode():
            self.env.reset()
            self.verify_first_reset(raw)
            self.verify_command_mix(raw.command_manager.get_term('twist'))
        directory=Path(self.logger.log_dir)
        guard=raw.sim.nan_guard
        previous=guard.check_and_dump

        def capture(stage, data, ids, extra):
            twist=raw.command_manager.get_term('twist')
            saved={'stage':stage,'env_ids':ids.cpu(),'iteration_last':self.current_learning_iteration,
                   'counter':raw.common_step_counter,'cmd':twist.command[ids].cpu(),
                   'mode':twist.sample_mode[ids].cpu(),'episode_step':raw.episode_length_buf[ids].cpu(),
                   'reset_buf':raw.reset_buf[ids].cpu(),'action':raw.action_manager.action[ids].cpu(),
                   **{name:getattr(data,name)[ids].cpu() for name in (*NAMES,'ctrl')},**extra}
            torch.save(saved,directory/'failure.pt')
            print('FIRST_FAILURE',stage,ids.tolist(),flush=True)

        def check(data):
            try:return previous(data)
            except FloatingPointError:
                ids=guard.detect_nans(data).nonzero().flatten()
                capture('physics',data,ids,{})
                raise
        guard.check_and_dump=check
        step=self.env.step
        def checked_step(actions):
            obs,rew,done,extra=step(actions)
            masks=[~torch.isfinite(x).flatten(1).all(1) for x in obs.values()]
            bad=torch.stack([*masks,~torch.isfinite(rew)]).any(0)
            if bad.any():
                ids=bad.nonzero().flatten()
                capture('environment_output',raw.sim.data,ids,
                        {'obs':{k:v[ids].cpu() for k,v in obs.items()},'reward':rew[ids].cpu()})
                raise FloatingPointError('Invalid rollout output saved before PPO consumption')
            return obs,rew,done,extra
        self.env.step=checked_step
        # Save the first accepted post-recovery update for a full state audit.
        first_update = it + 1
        log_iteration = self.logger.log
        def log_first_update(*args, **kwargs):
            log_iteration(*args, **kwargs)
            if kwargs['it'] == first_update:
                self.save(str(directory / f'model_{first_update}.pt'))
                self.logger.log = log_iteration
        self.logger.log = log_first_update

def worker(v,source,directory,attempt):
    from roban_contact_precision import install
    install()
    (directory/'roban_contact_precision.py').write_bytes(Path(__file__).with_name('roban_contact_precision.py').read_bytes())
    payload=torch.load(source,map_location='cpu',weights_only=False)
    it=payload['iter']
    assert source.name==f'model_{it}.pt' and it<FINAL
    assert payload['infos']['env_state']['common_step_counter']==24*(it+1)
    def finite(x):
        if isinstance(x,torch.Tensor):return bool(torch.isfinite(x).all())
        return all(finite(z) for z in (x.values() if isinstance(x,dict) else x if isinstance(x,(tuple,list)) else ()))
    assert finite(payload)
    cfg=load_env_cfg(TASK); agent=load_rl_cfg(TASK)
    cfg.scene.num_envs=2048
    twist=cfg.commands['twist']
    cls=FocusCfg if v=='focus' else RobanVelocityCommandMixCfg
    cfg.commands['twist']=cls(**{f.name:getattr(twist,f.name) for f in fields(twist)})
    cfg.sim.nan_guard.output_dir=str(directory/'nan_dumps')
    agent.experiment_name=BASE.name;agent.logger='tensorboard';agent.upload_model=False
    agent.seed=11+attempt;agent.resume=True;agent.load_run='^'+source.parent.name+'$'
    agent.load_checkpoint=f'^model_{it}[.]pt$';agent.max_iterations=FINAL-it
    agent.save_interval=100
    task=TASK+'-recover-'+v
    register_mjlab_task(task,cfg,cfg,agent,RecoverRunner)
    run_train(task,TrainConfig.from_task(task),directory)
    end=torch.load(directory/'model_52000.pt',map_location='cpu',weights_only=False)
    assert finite(end) and end['iter']==FINAL and end['infos']['env_state']['common_step_counter']==24*(FINAL+1)
    (directory/'completed.json').write_text(json.dumps({'final':FINAL,'variant':v}))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('variant',choices=INITIAL);p.add_argument('--source',type=Path)
    p.add_argument('--start-checkpoint',type=Path);p.add_argument('--directory',type=Path);p.add_argument('--attempt',type=int,default=0)
    a=p.parse_args();v=a.variant
    assert os.environ['CUDA_VISIBLE_DEVICES']=={'control':'5','focus':'6'}[v]
    if a.source:
        worker(v,a.source,a.directory,a.attempt)
        return
    source=BASE/f'20261120_101945_{v}'/f'model_{INITIAL[v]}.pt'
    if a.start_checkpoint:
        candidate=a.start_checkpoint.resolve()
        assert candidate.parent.parent==BASE and candidate.parent.name.endswith('_'+v)
        source=candidate
    # Retry only after an explicitly captured invalid environment transition.
    # A failed rollout never reaches the next optimizer update.
    for attempt in range(4):
        directory=BASE/(datetime.now().strftime('%Y%m%d_%H%M%S')+'_contact_fix_'+v)
        directory.mkdir()
        (directory/'source.json').write_text(json.dumps({'checkpoint':str(source),'seed':11+attempt,'target':FINAL}))
        (directory/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
        with (directory/'train.log').open('w') as log:
            result=subprocess.run([sys.executable,__file__,v,'--source',str(source),'--directory',str(directory),'--attempt',str(attempt)],stdout=log,stderr=subprocess.STDOUT)
        if result.returncode==0:return
        if not (directory/'failure.pt').is_file():raise RuntimeError(f'Inspect {directory}/train.log')
        latest=sorted(directory.glob('model_*.pt'))
        if latest:source=latest[-1]
    raise RuntimeError('Repeated invalid rollouts; inspect captured first failures')
if __name__=='__main__':main()
