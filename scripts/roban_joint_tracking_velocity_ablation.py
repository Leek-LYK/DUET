"""Resume Roban 40K for velocity reward and command-sampling ablations."""
import argparse
from dataclasses import fields
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path

import torch
from mjlab.managers import RewardTermCfg
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, register_mjlab_task

import src.tasks
from src.assets.robots.roban import JOINTS
from src.tasks.duet.config.roban.joint_tracking_strong_dr import (
    AMP_ARMATURE, TASK, StrongDRRunner, progress,
)
from src.tasks.duet.config.roban.velocity_command_mix import RobanVelocityCommandMix, RobanVelocityCommandMixCfg
from train import TrainConfig, run_train

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'logs/rsl_rl/2026-11-17_20-13-09-JointTracking-V2-StrongDR-Terrain-Roban_S22_21dof/model_40000.pt'
SOURCE_SHA = '6fcd49aec7f20e4778386f80814e085aa829134c23852ddb17f36a921d627946'
EXPERIMENT = 'DUET_Roban_40K_Velocity_Ablation'
GPUS = {'control': '5', 'split': '7', 'command_mix': '6'}


def track_horizontal_velocity(env, command_name, std):
    error = env.command_manager.get_command(command_name)[:, :2] - env.scene['robot'].data.root_link_lin_vel_b[:, :2]
    return torch.exp(-error.square().sum(dim=1) / std**2)


def independent_vertical_velocity(env, std):
    vz = env.scene['robot'].data.root_link_lin_vel_b[:, 2]
    return torch.expm1(-2 * vz.square() / std**2)


class VelocityAblationRunner(StrongDRRunner):
    def load(self, path, load_cfg=None, strict=True, map_location=None):
        infos = super().load(path, load_cfg, strict, map_location)
        raw = self.env.unwrapped
        assert self.current_learning_iteration == 40000 and raw.common_step_counter == 960024
        self.current_learning_iteration = 40001
        # Wrapper construction resets before the checkpoint counter is loaded.
        with torch.inference_mode():
            self.env.reset()
            self.verify_first_reset(raw)
            twist = raw.command_manager.get_term('twist')
            if isinstance(twist, RobanVelocityCommandMix):
                self.verify_command_mix(twist)
        return infos

    def verify_first_reset(self, raw):
        _, strength, terrain_cap = progress(raw)
        assert (strength, terrain_cap) == (1., 9)
        robot = raw.scene['robot']
        assert tuple(robot.joint_names) == JOINTS
        ctrl = torch.cat([actuator.global_ctrl_ids for actuator in robot.actuators])
        dofs = [raw.sim.mj_model.jnt_dofadr[raw.sim.mj_model.joint('robot/' + n).id] for n in JOINTS]
        sim = raw.sim
        baseline = torch.tensor([AMP_ARMATURE[n] for n in JOINTS], device=raw.device)
        kp = sim.model.actuator_gainprm[:, ctrl, 0] / sim.get_default_field('actuator_gainprm')[ctrl, 0]
        kd = sim.model.actuator_biasprm[:, ctrl, 2] / sim.get_default_field('actuator_biasprm')[ctrl, 2]
        armature = sim.model.dof_armature[:, dofs] / baseline
        terrain = raw.scene.terrain
        levels = terrain.terrain_levels
        delays = torch.stack([a._delay_buffers['position'].current_lags for a in robot.actuators])
        assert torch.equal(delays, delays[:1].expand_as(delays))
        assert int(delays.min()) == 0 and int(delays.max()) == 4
        assert int(levels.max()) == 9
        assert torch.equal(terrain.env_origins, terrain.terrain_origins[levels, terrain.terrain_types])
        evidence = {'counter': raw.common_step_counter, 'strength': strength, 'terrain_cap': terrain_cap,
                    'terrain_counts': levels.bincount(minlength=10).tolist(),
                    'delay_counts': delays[0].long().bincount(minlength=5).tolist()}
        for name, values, low, high in [('kp', kp, .8, 1.2), ('kd', kd, .8, 1.2),
                                        ('armature', armature, .5, 1.5)]:
            lo, hi = float(values.min()), float(values.max())
            assert low - 1e-5 <= lo < low + .1 and high - .1 < hi <= high + 1e-5, (name, lo, hi)
            evidence[name] = [lo, hi]
        (Path(self.logger.log_dir) / 'first_reset.json').write_text(json.dumps(evidence, indent=2))
        print('FULL_DR_FIRST_RESET', json.dumps(evidence), flush=True)

    def verify_command_mix(self, twist):
        mode = twist.sample_mode
        cmd = twist.command
        assert torch.equal(mode == 0, twist.is_standing_env)
        assert torch.equal(mode == 1, twist.is_heading_env & ~twist.is_standing_env)
        # The base command term zeros its standing slots on the first update.
        for number, zero_axes, active_axes in ((2, [1, 2], [0]), (3, [0, 2], [1]),
                                               (4, [2], [0, 1]), (5, [1], [0, 2])):
            sample = cmd[mode == number]
            assert len(sample) > 0
            assert (sample[:, zero_axes] == 0.).all() and (sample[:, active_axes].abs() >= .15).all()
        for axis, bounds in enumerate((twist.cfg.ranges.lin_vel_x, twist.cfg.ranges.lin_vel_y,
                                        twist.cfg.ranges.ang_vel_z)):
            assert (cmd[:, axis] >= bounds[0]).all() and (cmd[:, axis] <= bounds[1]).all()
        counts = dict(zip(twist.modes, mode.bincount(minlength=len(twist.modes)).tolist()))
        (Path(self.logger.log_dir) / 'first_command_mix.json').write_text(json.dumps(counts, indent=2))
        print('FIRST_COMMAND_MIX', json.dumps(counts), flush=True)

    def save(self, path, infos=None):
        super().save(path, infos)
        contract_file = Path(path).parent / 'joint_tracking_contract.json'
        contract = json.loads(contract_file.read_text())
        contract['velocity_reward_mode'] = ('split' if 'vertical_velocity' in
                                            self.env.unwrapped.reward_manager.active_terms else 'control')
        if isinstance(self.env.unwrapped.command_manager.get_term('twist'), RobanVelocityCommandMix):
            contract['command_sampling'] = 'stratified_velocity_mix'
        contract_file.write_text(json.dumps(contract, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('variant', choices=GPUS)
    parser.add_argument('--num-envs', type=int, default=2048)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES')
    if (not args.smoke and gpu != GPUS[args.variant]) or gpu not in GPUS.values():
        parser.error('Use the assigned physical GPU via CUDA_VISIBLE_DEVICES.')
    if not 64 <= args.num_envs <= 2048:
        parser.error('Expected 64–2048 environments.')
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest() == SOURCE_SHA
    env = load_env_cfg(TASK)
    agent = load_rl_cfg(TASK)
    env.scene.num_envs = args.num_envs
    if args.variant == 'split':
        horizontal = env.rewards['track_linear_velocity']
        horizontal.func = track_horizontal_velocity
        env.rewards['vertical_velocity'] = RewardTermCfg(
            func=independent_vertical_velocity, weight=horizontal.weight,
            params={'std': horizontal.params['std']},
        )
    if args.variant == 'command_mix':
        twist = env.commands['twist']
        env.commands['twist'] = RobanVelocityCommandMixCfg(
            **{field.name: getattr(twist, field.name) for field in fields(twist)}
        )
    root = ROOT / 'logs/rsl_rl' / EXPERIMENT
    run_dir = root / f'{datetime.now():%Y-%m-%d_%H-%M-%S}_{args.variant}{"_smoke" if args.smoke else ""}'
    run_dir.mkdir(parents=True, exist_ok=False)
    checkpoint_dir = root / 'source_40000'
    checkpoint_dir.mkdir(exist_ok=True)
    link = checkpoint_dir / SOURCE.name
    try:
        link.symlink_to(SOURCE)
    except FileExistsError:
        assert link.resolve() == SOURCE.resolve()
    env.sim.nan_guard.output_dir = str(run_dir / 'nan_dumps')
    agent.experiment_name = EXPERIMENT
    agent.seed = 11
    agent.logger = 'tensorboard'
    agent.upload_model = False
    agent.resume = True
    agent.load_run = '^source_40000$'
    agent.load_checkpoint = '^model_40000[.]pt$'
    agent.save_interval = 1000
    agent.max_iterations = 2 if args.smoke else 8000
    task = f'{TASK}-Velocity-{args.variant}'
    register_mjlab_task(task, env, env, agent, VelocityAblationRunner)
    manifest = {'variant': args.variant, 'gpu': gpu, 'num_envs': args.num_envs, 'seed': agent.seed,
                'source_sha256': SOURCE_SHA, 'first_update': 40001,
                'last_update': 40000 + agent.max_iterations,
                'final_counter': 960024 + agent.num_steps_per_env * agent.max_iterations,
                'smoke': args.smoke, 'pid': os.getpid()}
    (run_dir / 'launch.json').write_text(json.dumps(manifest, indent=2))
    (run_dir / Path(__file__).name).write_bytes(Path(__file__).read_bytes())
    if args.variant == 'command_mix':
        mix_source = ROOT / 'src/tasks/duet/config/roban/velocity_command_mix.py'
        (run_dir / mix_source.name).write_bytes(mix_source.read_bytes())
    print('VELOCITY_ABLATION_RUN', run_dir, flush=True)
    run_train(task, TrainConfig.from_task(task), run_dir)
    final = torch.load(run_dir / f"model_{manifest['last_update']}.pt", map_location='cpu', weights_only=False)
    assert final['iter'] == manifest['last_update']
    assert final['infos']['env_state']['common_step_counter'] == manifest['final_counter']
    (run_dir / 'completed.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
