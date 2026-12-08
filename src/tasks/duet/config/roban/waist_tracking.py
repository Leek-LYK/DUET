"""Third Roban line: independent waist and arm references, twelve locomotion joints."""
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path

import torch
from mjlab.managers import CurriculumTermCfg, EventTermCfg, RewardTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.utils.lab_api.math import matrix_from_quat, quat_apply_inverse, wrap_to_pi, yaw_quat
from src.assets.robots.roban import ACTION_SCALE, JOINTS
from src.tasks.common.mdp.actions import UpperBodyPoseAction, UpperBodyPoseActionCfg
from src.tasks.common.mdp.rewards import idle_position_anchor
from .env_cfgs import roban_duet_flat_env_cfg
from .joint_tracking_strong_dr import strong_dr_env_cfg, strong_dr_rl_cfg
from .joint_tracking_v2 import JointTrackingV2ArmAction, JointTrackingV2ArmActionCfg, JointTrackingV2Runner, height_precision_curriculum
from .velocity_command_mix import RobanVelocityCommandMix, RobanVelocityCommandMixCfg

TASK = 'Roban-S22-WaistArmTracking-V1'
LEGS = JOINTS[1:13]


class WaistResidual(UpperBodyPoseAction):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self._raw_actions = torch.zeros_like(self.traj_pos)

    @property
    def action_dim(self):
        return 1

    def process_actions(self,actions):
        self._raw_actions.copy_(actions)

    def set_torso_yaw(self,torso_yaw):
        """Chest-relative-to-pelvis goal in radians, [num_envs, 1]. None resumes sampling."""
        if torso_yaw is None:
            self.set_external_target(None)
            return
        if torso_yaw.shape != self.traj_pos.shape or not torch.isfinite(torso_yaw).all():
            raise ValueError('Expected finite torso yaw [num_envs,1]')
        self.set_external_target((-torso_yaw.to(self.traj_pos)).clamp(self._lo,self._hi))

    def advance_reference(self):
        if self._external_target is None:
            super().process_actions(self._raw_actions)
        else:
            self._goal.copy_(self._external_target)
            self._vmax.fill_(self.cfg.traj_vmax_range[1])
            self._amax.fill_(self.cfg.traj_amax_range[1])
            self._advance_trajectory()

    def apply_actions(self):
        limits = self._entity.data.soft_joint_pos_limits[:,self.joint_ids]
        target = self.traj_pos + self.cfg.residual_scale*self.raw_action.tanh()
        self._entity.set_joint_position_target(target.clamp(limits[...,0],limits[...,1]),joint_ids=self.joint_ids)

    def reset(self,env_ids=None):
        super().reset(env_ids)
        self._raw_actions[slice(None) if env_ids is None else env_ids] = 0


@dataclass(kw_only=True)
class WaistCfg(UpperBodyPoseActionCfg):
    residual_scale: float = .25

    def build(self,env):
        return WaistResidual(self,env)


class PreviewArm(JointTrackingV2ArmAction):
    def process_actions(self,actions):
        self._raw_actions.copy_(actions)

    def advance_reference(self):
        UpperBodyPoseAction.process_actions(self,self.raw_action)
        self._ref_features = None
        self._actual_cache = None


@dataclass(kw_only=True)
class PreviewArmCfg(JointTrackingV2ArmActionCfg):
    def build(self,env):
        return PreviewArm(self,env)


def advance_references(env,env_ids):
    # A step event occurs after rewards/resets and before the next observation.
    for key in ('waist_tracking','upper_body_pose'):
        env.action_manager.get_term(key).advance_reference()


class PelvisTwist(RobanVelocityCommandMix):
    modes = RobanVelocityCommandMix.modes + (
        'fast_forward', 'focused_lateral', 'focused_diagonal', 'fast_reverse',
        'hard_medium_forward',
    )

    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.pelvis_id = self.robot.find_bodies('waist_yaw_link')[0][0]
        self._focus_boundaries = torch.tensor([.30, .40, .50, .55], device=self.device)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        if self.cfg.hard_medium_fraction:
            self._sample_hard_medium_forward(env_ids)
        if not self.cfg.focus_locomotion:
            return
        # Reallocate only the native moving-command slice. Keep the existing
        # standing, fore/aft, lateral, diagonal and forward-turn slices.
        ids = env_ids[self.sample_mode[env_ids] == 1]
        draws = torch.rand((len(ids), 4), device=self.device, generator=self._generator)
        modes = torch.bucketize(draws[:, 0].contiguous(), self._focus_boundaries)
        focused = modes < len(self._focus_boundaries)
        ids, modes = ids[focused], modes[focused]
        x, y, side = draws[focused, 1:].unbind(dim=1)
        sign = torch.where(side < .5, -1., 1.)
        zero = torch.zeros_like(x)
        vx = torch.stack((.9 + .1 * x, zero, .35 + .30 * x, -.60 - .40 * x), dim=1)
        vy = torch.stack((zero, sign * (.30 + .20 * y), sign * (.20 + .20 * y), zero), dim=1)
        self.vel_command_b[ids, 0] = vx.gather(1, modes[:, None]).squeeze(1)
        self.vel_command_b[ids, 1] = vy.gather(1, modes[:, None]).squeeze(1)
        self.vel_command_b[ids, 2] = 0.
        self.is_heading_env[ids] = False
        self.sample_mode[ids] = modes + len(RobanVelocityCommandMix.modes)

    def _sample_hard_medium_forward(self, env_ids):
        terrain = self._env.scene.terrain
        hard_level = terrain.terrain_origins.shape[0] - 1
        eligible = (terrain.terrain_levels[env_ids] == hard_level) & ~self.is_standing_env[env_ids]
        ids = env_ids[eligible]
        draws = torch.rand((len(ids), 2), device=self.device, generator=self._generator)
        selected = draws[:, 0] < self.cfg.hard_medium_fraction
        ids = ids[selected]
        self.vel_command_b[ids] = 0.
        self.vel_command_b[ids, 0] = .45 + .20 * draws[selected, 1]
        self.is_heading_env[ids] = False
        self.sample_mode[ids] = self.modes.index('hard_medium_forward')

    @property
    def quat(self):
        return self.robot.data.body_link_quat_w[:,self.pelvis_id]

    def linear(self):
        return quat_apply_inverse(yaw_quat(self.quat), self.robot.data.body_link_lin_vel_w[:,self.pelvis_id])

    def angular(self):
        return quat_apply_inverse(self.quat,self.robot.data.body_link_ang_vel_w[:,self.pelvis_id])

    def yaw_rate(self):
        forward = matrix_from_quat(self.quat)[:,:,0]
        omega = self.robot.data.body_link_ang_vel_w[:,self.pelvis_id]
        derivative = torch.cross(omega,forward,dim=1)
        return (forward[:,0]*derivative[:,1]-forward[:,1]*derivative[:,0])/forward[:,:2].square().sum(1).clamp_min(1.e-5)

    def _update_command(self):
        forward = matrix_from_quat(self.quat)[:,:,0]
        self.heading_error = wrap_to_pi(self.heading_target-torch.atan2(forward[:,1],forward[:,0]))
        rate = (self.cfg.heading_control_stiffness*self.heading_error).clamp(*self.cfg.ranges.ang_vel_z)
        self.vel_command_b[:,2] = torch.where(self.is_heading_env,rate,self.vel_command_b[:,2])
        self.vel_command_b[self.is_standing_env] = 0.

    def _update_metrics(self):
        steps = self.cfg.resampling_time_range[1]/self._env.step_dt
        self.metrics['error_vel_xy'] += (self.linear()[:,:2]-self.command[:,:2]).norm(dim=1)/steps
        self.metrics['error_vel_yaw'] += (self.yaw_rate()-self.command[:,2]).abs()/steps


@dataclass(kw_only=True)
class PelvisTwistCfg(RobanVelocityCommandMixCfg):
    focus_locomotion: bool = False
    hard_medium_fraction: float = 0.

    def build(self,env):
        return PelvisTwist(self,env)


def pelvis_observation(env,kind):
    term = env.command_manager.get_term('twist')
    if kind=='gravity':
        return -matrix_from_quat(term.quat)[:,2,:]
    return term.angular() if kind=='angular' else term.linear()


def velocity_tracking(env,command_name,kind,std=None):
    term=env.command_manager.get_term(command_name)
    if kind=='linear':
        velocity=term.linear()
        err=(velocity[:,:2]-term.command[:,:2]).square().sum(1)
        if std is None:return err.sqrt()
        err=err+2*velocity[:,2].square()
    else:
        err=(term.yaw_rate()-term.command[:,2]).square()
        if std is None:return err.sqrt()
        err=err+.05*term.angular()[:,:2].square().sum(1)
    return torch.exp(-err/std**2)


def fast_forward_huber(env, command_name, max_terrain_level=None):
    """Forward speed error for near-straight commands in the upper speed range."""
    twist = env.command_manager.get_term(command_name)
    command = twist.command
    vx_target = command[:, 0]
    selected = ((vx_target >= .8) & (command[:, 1].abs() <= .1)
                & (command[:, 2].abs() <= .1))
    if max_terrain_level is not None:
        selected &= env.scene.terrain.terrain_levels <= max_terrain_level
    cost = torch.nn.functional.smooth_l1_loss(
        twist.linear()[:, 0], vx_target, beta=.2, reduction='none',
    )
    return torch.where(selected, cost, 0.)


def hard_terrain_leg_reference_error(env):
    """Per-environment leg action deviation set by the optional training reference."""
    return env.hard_terrain_leg_reference_error


def fast_leg_reference_error(env):
    """Per-environment leg deviation from the trained fast-walking reference."""
    return env.fast_leg_reference_error


def hard_terrain_straight_drift(env, command_name, hard_level):
    """Penalize lateral and heading errors during straight hard-ground walking."""
    twist = env.command_manager.get_term(command_name)
    command = twist.command
    selected = ((env.scene.terrain.terrain_levels == hard_level) & (command[:, 0] >= .35)
                & (command[:, 1].abs() <= .1) & (command[:, 2].abs() <= .1))
    lateral = torch.nn.functional.smooth_l1_loss(
        twist.linear()[:, 1], command[:, 1], beta=.15, reduction='none',
    )
    heading = torch.nn.functional.smooth_l1_loss(
        twist.yaw_rate(), command[:, 2], beta=.20, reduction='none',
    )
    return torch.where(selected, lateral + .25 * heading, 0.)


def hard_terrain_fall(env, hard_level):
    """Count physical terminations on hard terrain; timeout truncations are separate."""
    return ((env.scene.terrain.terrain_levels == hard_level)
            & env.termination_manager.terminated).float()


def hard_medium_forward_error(env, command_name, hard_level):
    twist = env.command_manager.get_term(command_name)
    command = twist.command
    vx = command[:, 0]
    selected = ((env.scene.terrain.terrain_levels == hard_level) & (vx >= .35) & (vx <= .75)
                & (command[:, 1].abs() <= .1) & (command[:, 2].abs() <= .1))
    error = torch.nn.functional.smooth_l1_loss(twist.linear()[:, 0], vx, beta=.15, reduction='none')
    return torch.where(selected, error, 0.)


def idle_motion(env,command_name,command_threshold):
    term=env.command_manager.get_term(command_name)
    return (term.linear()[:,:2].square().sum(1)*(term.command[:,:2].norm(dim=1)<=command_threshold)
            + .5*term.yaw_rate().square()*(term.command[:,2].abs()<=command_threshold))


class PelvisAnchor(idle_position_anchor):
    def _anchor_pose(self,env,asset):
        term=env.command_manager.get_term('twist')
        return asset.data.body_link_pos_w[:,term.pelvis_id],term.quat


def pelvis_idle_drift(env):
    anchor = env.reward_manager.get_term_cfg('idle_position_anchor').func
    twist = env.command_manager.get_term('twist')
    position = twist.robot.data.body_link_pos_w[:,twist.pelvis_id,:2]
    return (position-anchor.anchor_xy).norm(dim=1)*anchor.was_lin_idle


def waist_reference(env,velocity=False):
    term=env.action_manager.get_term('waist_tracking')
    return term.traj_vel if velocity else term.traj_pos


def waist_error(env,velocity=False):
    term=env.action_manager.get_term('waist_tracking')
    data=env.scene['robot'].data
    actual=data.joint_vel if velocity else data.joint_pos
    return (actual[:,term.joint_ids]-waist_reference(env,velocity)).abs().squeeze(1)


def waist_reward(env,velocity=False):
    return torch.exp(-waist_error(env,velocity)/(1.5 if velocity else .15))


def action_cost(env,upper=False,second=False):
    am=env.action_manager
    def select(a):
        return torch.cat((a[:,:1],a[:,13:]),dim=1).tanh() if upper else a[:,1:13]
    diff=select(am.action)-select(am.prev_action)
    if second:diff=diff-select(am.prev_action)+select(am.prev_prev_action)
    return diff.square().sum(1)


def waist_env_cfg(play=False):
    cfg=strong_dr_env_cfg(play)
    if not play:
        cfg.scene.num_envs=4096
    original=roban_duet_flat_env_cfg(play)
    if not play:
        cfg.curriculum.update(original.curriculum)
        cfg.rewards['track_base_height'].params['error_scale']=4.
        cfg.curriculum['height_error_scale']=CurriculumTermCfg(func=height_precision_curriculum,
            params=dict(start_step=4001*24,end_step=5001*24,start_scale=4.,end_scale=12.5))
        cfg.curriculum['command_vel'].params['velocity_stages'][-1]['lin_vel_x']=(-1.,1.1)
        cfg.commands['base_height']=original.commands['base_height']
    twist=cfg.commands['twist'] if play else original.commands['twist']
    cfg.commands['twist']=PelvisTwistCfg(**{f.name:getattr(twist,f.name) for f in fields(twist)})
    for name in ('terrain_assignment','reset_base','reset_robot_joints','motor_physics'):
        cfg.events[name].params['start_step']=-8000*24 if play else 0
    cfg.curriculum['strong_dr'].params['start_step']=-8000*24 if play else 0
    leg=cfg.actions['joint_pos']
    leg.actuator_names=LEGS
    leg.scale={n:ACTION_SCALE[n] for n in LEGS}
    previous=cfg.actions['upper_body_pose']
    arm=PreviewArmCfg(**{f.name:getattr(previous,f.name) for f in fields(previous)})
    if not play:
        source=original.actions['upper_body_pose']
        for key in ('init_ratio','clean_fraction_stages','ratio_stages'):
            setattr(arm,key,getattr(source,key))
    waist=WaistCfg(entity_name='robot',joint_names=(JOINTS[0],),
        workspace_limits={JOINTS[0]:(-math.pi/3,math.pi/3)},traj_vmax_range=(.3,1.2),
        traj_amax_range=(1.,3.),ratio_stages=arm.ratio_stages,init_ratio=arm.init_ratio,
        clean_fraction_stages=arm.clean_fraction_stages)
    cfg.actions={'waist_tracking':waist,'joint_pos':leg,'upper_body_pose':arm}
    cfg.events['next_upper_reference']=EventTermCfg(func=advance_references,mode='step')
    for group in cfg.observations.values():
        for key,kind in [('base_ang_vel','angular'),('projected_gravity','gravity'),('base_lin_vel','linear')]:
            if key in group.terms:
                group.terms[key].func=pelvis_observation
                group.terms[key].params={'kind':kind}
        for key in ('pos','vel'):
            group.terms['waist_reference_'+key]=ObservationTermCfg(func=waist_reference,params={'velocity':key=='vel'})
    for kind,metric in [('linear','lin_vel_track_error'),('angular','yaw_track_error')]:
        for term in (cfg.rewards['track_'+kind+'_velocity'],cfg.metrics[metric]):
            term.func=velocity_tracking
            term.params['kind']=kind
    cfg.rewards['idle_base_motion'].func=idle_motion
    cfg.rewards['idle_position_anchor'].func=PelvisAnchor
    cfg.metrics['idle_root_drift'].func=pelvis_idle_drift
    pose=cfg.rewards['pose'].params
    pose['asset_cfg'].joint_names=LEGS
    for key in ('std_standing','std_walking','std_running','std_squatting'):
        pose[key].pop(JOINTS[0])
    cfg.rewards['joint_vel_l2'].params['asset_cfg'].joint_names=LEGS
    for velocity,label,weight in [(False,'pos',1.),(True,'vel',.25)]:
        cfg.rewards['waist_'+label]=RewardTermCfg(func=waist_reward,weight=weight,params={'velocity':velocity})
        cfg.metrics['waist_'+label+'_error']=MetricsTermCfg(func=waist_error,params={'velocity':velocity})
    for upper in (False,True):
        for second,key in [(False,'action_rate_l2'),(True,'action_smoothness_l2')]:
            term=cfg.rewards[('upper_' if upper else '')+key]
            term.func=action_cost
            term.params={'upper':upper,'second':second}
    return cfg


def waist_rl_cfg():
    cfg=strong_dr_rl_cfg()
    cfg.experiment_name='DUET_Roban_WaistArmTracking_V1'
    cfg.max_iterations=30000
    cfg.seed=11
    cfg.save_interval=500
    return cfg


class WaistRunner(JointTrackingV2Runner):
    def save(self,path,infos=None):
        MjlabOnPolicyRunner.save(self,path,infos)
        folder=Path(path).parent
        self.export_policy_to_onnx(str(folder),'policy.onnx')
        raw=self.env.unwrapped
        am=raw.action_manager
        order=am.get_term('waist_tracking').joint_names+list(am.get_term('joint_pos').target_names)+am.get_term('upper_body_pose').joint_names
        assert tuple(order)==JOINTS
        om=raw.observation_manager
        dims={g:sum(d[0] for d in om.group_obs_term_dim[g]) for g in ('actor','critic')}
        assert dims=={'actor':93,'critic':116}
        contract=dict(task=TASK,checkpoint=Path(path).name,action_order=order,obs_dims=dims,
            observation_order=om.active_terms,observation_term_dims=om.group_obs_term_dim,
            waist_residual_scale=.25,arm_residual_scale=.75,leg_scales={k:ACTION_SCALE[k] for k in LEGS},
            waist_reference='MJCF joint radians = negative chest relative to pelvis yaw',
            locomotion_frame='horizontal pelvis heading; yaw rate = derivative of pelvis heading',
            upper_target='soft_limit_clip(current_reference + scale * tanh(action))',
            reference_timing='the reference observed at policy tick k is held for all four physics steps of action k',
            policy_dt=raw.step_dt,physics_dt=raw.physics_dt)
        (folder/'joint_tracking_contract.json').write_text(json.dumps(contract,indent=2))
