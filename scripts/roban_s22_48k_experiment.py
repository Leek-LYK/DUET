"""48K paired PPO continuation and larger DAgger student."""
import argparse
import copy
from dataclasses import dataclass, fields
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime

import torch
from rsl_rl.modules import MLP
from torch.utils.tensorboard import SummaryWriter
from roban_joint_tracking_velocity_ablation import (
    ROOT, TASK, StrongDRRunner, VelocityAblationRunner, RobanVelocityCommandMix,
    RobanVelocityCommandMixCfg, load_env_cfg, load_rl_cfg, register_mjlab_task,
    run_train, TrainConfig,
)

SOURCE = ROOT/'logs/rsl_rl/DUET_Roban_40K_Velocity_Ablation/2026-11-19_18-06-45_command_mix/model_48000.pt'
SHA = '22d7536f1aaca126b91a21d12b55f2a977af85c5b1cb1c3bb27db26618a51d13'

class FocusMix(RobanVelocityCommandMix):
    modes = (*RobanVelocityCommandMix.modes,'pure_turn','slow_reverse')

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        ids = env_ids[self.sample_mode[env_ids]==1]
        draws = torch.rand((len(ids),4),device=self.device,generator=self._generator)
        for mode,mask in [(6,draws[:,0]<8/35),(7,(draws[:,0]>=8/35)&(draws[:,0]<12/35))]:
            slots=ids[mask]
            u=draws[mask]
            high=u[:,1]>=.5
            magnitude=(torch.where(high,.30,.15)+u[:,2]*torch.where(high,.30,.15) if mode==6
                       else torch.where(high,.20,.12)+u[:,2]*torch.where(high,.10,.08))
            self.vel_command_b[slots]=0
            self.vel_command_b[slots,2 if mode==6 else 0]=(magnitude*torch.where(u[:,3]<.5,-1.,1.) if mode==6 else -magnitude)
            self.sample_mode[slots]=mode
            self.is_heading_env[slots]=False

@dataclass(kw_only=True)
class FocusCfg(RobanVelocityCommandMixCfg):
    def build(self,env):
        return FocusMix(self,env)

class Runner(VelocityAblationRunner):
    def load(self,path,*args,**kwargs):
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==SHA
        raw=self.env.unwrapped
        if self.large:
            state=torch.load(path,map_location=self.device,weights_only=False)
            raw.common_step_counter=state['infos']['env_state']['common_step_counter']
        else:
            StrongDRRunner.load(self,path,*args,**kwargs)
            assert self.current_learning_iteration==48000
        assert raw.common_step_counter==1152024
        with torch.inference_mode():
            self.env.reset()
            self.verify_first_reset(raw)
            self.verify_command_mix(raw.command_manager.get_term('twist'))
        if self.large:
            self.distill(state)
        self.current_learning_iteration=52001 if self.large else 48001

    def distill(self,state):
        directory=Path(self.logger.log_dir)
        students=[self.alg.actor,self.alg.critic]
        teachers=[]
        for name,student in zip(['actor','critic'],students):
            weights=state[name+'_state_dict']
            teacher=copy.deepcopy(student)
            teacher.mlp=MLP(student.obs_dim,weights['mlp.6.bias'].numel(),[512,256,128],'elu').to(self.device)
            teacher.load_state_dict(weights)
            teacher.eval().requires_grad_(False)
            student.obs_normalizer.load_state_dict(teacher.obs_normalizer.state_dict())
            if name=='actor':
                student.distribution.load_state_dict(teacher.distribution.state_dict())
            teachers.append(teacher)
            print(name,'parameters teacher/student',*(sum(p.numel() for p in m.parameters()) for m in (teacher,student)),flush=True)
        opts=[torch.optim.Adam(s.mlp.parameters(),lr=0.0003) for s in students]
        with SummaryWriter(str(directory/'dagger')) as writer:
            for i in range(1,4001):
                fraction=min(1.,(i-1)/2000)
                xs=[]; ys=[]
                for _ in range(8):
                    with torch.no_grad():
                        obs=self.env.get_observations().clone()
                        targets=[m(obs) for m in teachers]
                        choose=torch.rand(len(obs),1,device=self.device)<fraction
                        self.env.step(torch.where(choose,students[0](obs),targets[0]))
                        xs.append(obs)
                        ys.append(targets)
                batch=torch.cat(xs)
                labels=[torch.cat(x) for x in zip(*ys)]
                losses=[]
                for student,opt,label in zip(students,opts,labels):
                    for idx in torch.randperm(len(batch),device=self.device).chunk(4):
                        loss=(student(batch[idx])-label[idx]).square().mean()
                        if not torch.isfinite(loss):raise FloatingPointError(i)
                        opt.zero_grad();loss.backward()
                        torch.nn.utils.clip_grad_norm_(student.mlp.parameters(),1.)
                        opt.step()
                    losses.append(loss.item())
                writer.add_scalar('actor_mse',losses[0],i)
                writer.add_scalar('critic_mse',losses[1],i)
                if i==1 or i%25==0:print('DAGGER',i,fraction,losses,flush=True)
                if i%1000==0:
                    self.current_learning_iteration=48000+i
                    self.save(str(directory/f'dagger_{i}.pt'))
        with torch.inference_mode():
            self.env.reset()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('variant',choices=['control','focus','large'])
    v=parser.parse_args().variant
    assert os.environ['CUDA_VISIBLE_DEVICES']=={'control':'5','focus':'6','large':'7'}[v]
    env=load_env_cfg(TASK); agent=load_rl_cfg(TASK)
    env.scene.num_envs=2048
    twist=env.commands['twist']
    cls=RobanVelocityCommandMixCfg if v=='control' else FocusCfg
    env.commands['twist']=cls(**{f.name:getattr(twist,f.name) for f in fields(twist)})
    agent.experiment_name='DUET_Roban_48K_Sustained'
    root=ROOT/'logs/rsl_rl'/agent.experiment_name
    directory=root/(datetime.now().strftime('%Y%m%d_%H%M%S_')+v)
    directory.mkdir(parents=True)
    env.sim.nan_guard.output_dir=str(directory/'nan_dumps')
    bridge=root/'baseline'
    bridge.mkdir(exist_ok=True)
    link=bridge/SOURCE.name
    try:link.symlink_to(SOURCE)
    except FileExistsError:assert link.resolve()==SOURCE
    agent.resume=True;agent.load_run='^baseline$';agent.load_checkpoint='^model_48000[.]pt$'
    agent.seed=11;agent.max_iterations=4000;agent.save_interval=1000
    agent.logger='tensorboard';agent.upload_model=False
    Runner.large=v=='large'
    if Runner.large:agent.actor.hidden_dims=agent.critic.hidden_dims=(1088,544,272)
    task=TASK+'-48K-'+v
    register_mjlab_task(task,env,env,agent,Runner)
    (directory/Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    run_train(task,TrainConfig.from_task(task),directory)
    expected=56000 if Runner.large else 52000
    assert (directory/f'model_{expected}.pt').is_file()
    (directory/'completed.json').write_text(json.dumps({'variant':v,'final':expected}))
if __name__=='__main__':main()
