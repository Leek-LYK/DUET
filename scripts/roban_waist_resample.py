"""Resume all three ranks together after a recorded numerical fault."""
import argparse
from copy import deepcopy
import json
import math
import os
import pickle
import re
from pathlib import Path
import subprocess
import sys
from datetime import datetime

import torch

from roban_waist_numerics import (
    guard_rollout, load_recovery_checkpoint, named_tensors, nonfinite_fields, synchronized_snapshot,
)

RECOVERY_INTERVAL = 10
MAX_RETRIES_WITHOUT_PROGRESS = 3


def load_actor_state(path):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    state = payload['actor_state_dict']
    if not state or nonfinite_fields(named_tensors(state)):
        raise ValueError(f'Invalid actor state in {path}')
    return state


def warm_start_actor(runner, path):
    runner.alg.actor.load_state_dict(load_actor_state(path))
    for parameter in runner.alg.actor.parameters():
        runner.alg.optimizer.state.pop(parameter, None)


def track_near_one_mps(runner):
    """Track pelvis-frame response to near-straight, near-1 m/s commands."""
    twist = runner.env.unwrapped.command_manager.get_term('twist')
    samples = []
    act = runner.alg.act

    def act_and_measure(obs):
        command = twist.command
        target = command[:, 0]
        actual = twist.linear()[:, 0]
        selected = ((target >= 0.9) & (target <= 1.1 + 1e-6)
                    & (command[:, 1].abs() <= 0.1) & (command[:, 2].abs() <= 0.1))
        totals = torch.stack((target, actual, (target - actual).abs(), selected.float()))
        samples.append(torch.where(selected, totals, 0.).sum(dim=1))
        return act(obs)

    runner.alg.act = act_and_measure

    def write(it):
        target, actual, error, count = torch.stack(samples).sum(dim=0).tolist()
        samples.clear()
        writer = runner.logger.writer
        writer.add_scalar('Locomotion/forward_near_1mps_samples', count, it)
        if count:
            writer.add_scalar('Locomotion/forward_near_1mps_command', target / count, it)
            writer.add_scalar('Locomotion/forward_near_1mps_actual', actual / count, it)
            writer.add_scalar('Locomotion/forward_near_1mps_mae', error / count, it)

    return write


def anchor_terrain_legs(runner, reference_actor, hard_level, fast_actor=None, fast_level=None):
    """Retain hard-ground and fast-walking leg actions in their training regimes."""
    env = runner.env.unwrapped
    twist = env.command_manager.get_term('twist')
    terrain = env.scene.terrain
    env.hard_terrain_leg_reference_error = torch.zeros(env.num_envs, device=runner.device)
    if fast_actor is not None:
        env.fast_leg_reference_error = torch.zeros_like(env.hard_terrain_leg_reference_error)
    act = runner.alg.act

    def act_with_reference(obs):
        actions = act(obs)
        command = twist.command
        selected = (terrain.terrain_levels == hard_level) & (command[:, 0] < .8)
        with torch.no_grad():
            reference = reference_actor(obs)
            # The waist is action 0, and the 12 leg actions occupy 1:13.
            error = (actions[:, 1:13] - reference[:, 1:13]).square().mean(dim=1)
            env.hard_terrain_leg_reference_error.copy_(torch.where(selected, error, 0.))
            if fast_actor is not None:
                fast = ((terrain.terrain_levels == fast_level) & (command[:, 0] >= .8)
                        & (command[:, 1].abs() <= .1) & (command[:, 2].abs() <= .1))
                reference = fast_actor(obs)
                error = (actions[:, 1:13] - reference[:, 1:13]).square().mean(dim=1)
                env.fast_leg_reference_error.copy_(torch.where(fast, error, 0.))
        return actions

    runner.alg.act = act_with_reference


def retain_fast_actions(runner, reference, steps):
    """Rehearse the reference directly on the high-speed PPO observations."""
    from tensordict import TensorDict

    if runner.is_distributed:
        raise ValueError('Fast-action rehearsal is implemented for a single training worker')
    algorithm = runner.alg
    update = algorithm.update
    actor = algorithm.actor
    optimizer = torch.optim.SGD(actor.parameters(), lr=.005)

    def update_and_rehearse():
        raw = algorithm.storage.observations['actor'].flatten(0, 1)
        command = raw[:, 6:9]
        selected = ((command[:, 0] >= .8) & (command[:, 1].abs() <= .1)
                    & (command[:, 2].abs() <= .1)).nonzero(as_tuple=True)[0]
        if not len(selected):
            return update()
        selected = selected[::math.ceil(len(selected) / 512)]
        obs = TensorDict({'actor': raw[selected].detach().clone()}, batch_size=[len(selected)])
        losses = update()
        with torch.no_grad():
            target = reference(obs)
        optimizer.zero_grad(set_to_none=True)
        for index in range(steps):
            loss = (actor(obs) - target).square().mean()
            if index == 0:
                losses['fast_reference_mse_before'] = float(loss.detach())
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.)
            if not torch.isfinite(norm):
                raise FloatingPointError('Non-finite Roban PPO parameter gradient during fast-action rehearsal')
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            losses['fast_reference_mse_after'] = float((actor(obs) - target).square().mean())
        if not math.isfinite(losses['fast_reference_mse_after']):
            raise FloatingPointError('Non-finite Roban PPO parameter output after fast-action rehearsal')
        return losses

    algorithm.update = update_and_rehearse


def worker(source, folder, attempt, stop_iteration, terrain_level, num_envs,
           terrain_size, focus_locomotion, forward_huber_weight, hard_terrain_fraction,
           hard_terrain_columns, hard_reference, hard_reference_weight,
           fast_reference, fast_reference_weight, hard_repair_rewards, initial_actor,
           hard_medium_fraction, fast_distillation_steps, hard_medium_track_weight):
    from mjlab.managers import RewardTermCfg
    from roban_waist_train import TASK, TrainConfig, install, run_train
    from src.tasks.duet.config.roban.waist_tracking import (
        WaistRunner, fast_forward_huber, fast_leg_reference_error, hard_medium_forward_error, hard_terrain_fall,
        hard_terrain_leg_reference_error, hard_terrain_straight_drift,
    )

    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    install()
    cfg = TrainConfig.from_task(TASK)
    cfg.env.scene.num_envs = num_envs
    cfg.agent.seed += 3 * attempt
    terrain_generator = cfg.env.scene.terrain.terrain_generator
    if terrain_size is not None:
        terrain_generator.size = (terrain_size, terrain_size)
    if focus_locomotion:
        twist = cfg.env.commands['twist']
        twist.focus_locomotion = True
        twist.ranges.lin_vel_x = (-1., 1.)
        cfg.env.curriculum['command_vel'].params['velocity_stages'][-1]['lin_vel_x'] = (-1., 1.)
    if hard_medium_fraction:
        cfg.env.commands['twist'].hard_medium_fraction = hard_medium_fraction
    if forward_huber_weight:
        cfg.env.rewards['fast_forward_huber'] = RewardTermCfg(
            func=fast_forward_huber, weight=-forward_huber_weight, params={'command_name': 'twist'},
        )
    if terrain_level is not None:
        rows = terrain_generator.num_rows
        if not 0 <= terrain_level < rows:
            raise ValueError(f'Terrain level must be in [0, {rows - 1}]')
        cfg.env.events['terrain_assignment'].params['fixed_level'] = terrain_level
        cfg.env.curriculum['strong_dr'].params['fixed_level'] = terrain_level
    if hard_terrain_fraction:
        cfg.env.events['terrain_assignment'].params['hard_fraction'] = hard_terrain_fraction
        cfg.env.curriculum['strong_dr'].params['hard_fraction'] = hard_terrain_fraction
        if hard_terrain_columns is not None:
            if any(not 0 <= col < terrain_generator.num_cols for col in hard_terrain_columns):
                raise ValueError(f'Hard terrain columns must be in [0, {terrain_generator.num_cols - 1}]')
            cfg.env.events['terrain_assignment'].params['hard_columns'] = hard_terrain_columns
        if forward_huber_weight:
            cfg.env.rewards['fast_forward_huber'].params['max_terrain_level'] = terrain_level
        cfg.agent.save_interval = 100
    if hard_reference:
        cfg.env.rewards['hard_terrain_leg_reference'] = RewardTermCfg(
            func=hard_terrain_leg_reference_error, weight=-hard_reference_weight,
        )
    if fast_reference:
        cfg.env.rewards['fast_leg_reference'] = RewardTermCfg(
            func=fast_leg_reference_error, weight=-fast_reference_weight,
        )
    if hard_repair_rewards:
        hard_level = terrain_generator.num_rows - 1
        cfg.env.rewards['hard_terrain_straight_drift'] = RewardTermCfg(
            func=hard_terrain_straight_drift, weight=-1.5,
            params={'command_name': 'twist', 'hard_level': hard_level},
        )
        cfg.env.rewards['hard_terrain_fall'] = RewardTermCfg(
            func=hard_terrain_fall, weight=-120., params={'hard_level': hard_level},
        )
    if hard_medium_track_weight:
        cfg.env.rewards['hard_medium_forward_error'] = RewardTermCfg(
            func=hard_medium_forward_error, weight=-hard_medium_track_weight,
            params={'command_name': 'twist', 'hard_level': terrain_generator.num_rows - 1},
        )
    cfg.agent.resume = True
    cfg.agent.load_run = re.escape(source.parent.name) + '$'
    cfg.agent.load_checkpoint = re.escape(source.name) + '$'
    cfg.env.sim.nan_guard.output_dir = str(folder / f'nan_dumps_rank{rank}')
    state = torch.load(source, map_location='cpu', weights_only=False)
    start = int(state['iter']) + 1
    counter = state['infos']['env_state']['common_step_counter']
    del state
    cfg.agent.max_iterations = stop_iteration - start
    load = WaistRunner.load

    def restore(self, path):
        assert Path(path).resolve() == source
        result = load(self, path)
        assert self.current_learning_iteration == start - 1
        assert self.env.unwrapped.common_step_counter == counter
        self.current_learning_iteration = start
        if initial_actor:
            warm_start_actor(self, initial_actor)
            print('WARM_ACTOR', rank, initial_actor, flush=True)
        if terrain_level is not None:
            # The wrapper did an initial reset before the checkpoint counter was loaded.
            # Reset again so the first collected transition uses the restored DR stage.
            self.env.reset()
            terrain = self.env.unwrapped.scene.terrain
            valid = terrain.terrain_levels == terrain_level
            if hard_terrain_fraction:
                valid |= terrain.terrain_levels == rows - 1
            assert bool(valid.all())
            if hard_terrain_columns is not None:
                hard_types = terrain.terrain_types[terrain.terrain_levels == rows - 1]
                assert bool(torch.isin(hard_types, torch.tensor(hard_terrain_columns, device=self.device)).all())
            assert torch.equal(terrain.env_origins,
                               terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types])
            if hard_terrain_fraction:
                print('TERRAIN_LEVEL_COUNTS', rank,
                      torch.bincount(terrain.terrain_levels, minlength=rows).tolist(), flush=True)
            else:
                print('FIXED_TERRAIN', rank, terrain_level,
                      'tiles', torch.bincount(terrain.terrain_types).tolist(), flush=True)
        if focus_locomotion:
            twist = self.env.unwrapped.command_manager.get_term('twist')
            assert twist.cfg.ranges.lin_vel_x == (-1., 1.)
            assert bool((twist.command[:, 0].abs() <= 1.).all())
            counts = torch.bincount(twist.sample_mode, minlength=len(twist.modes)).tolist()
            print('COMMAND_MIX', rank, dict(zip(twist.modes, counts)), flush=True)
        print('RESTORED', rank, start, counter, flush=True)
        if hard_reference:
            def make_reference(path):
                actor = deepcopy(self.alg.actor)
                actor.load_state_dict(load_actor_state(path))
                return actor.requires_grad_(False).eval()
            fast_actor = make_reference(fast_reference) if fast_reference else None
            anchor_terrain_legs(self, make_reference(hard_reference), rows - 1, fast_actor, terrain_level)
            if fast_distillation_steps:
                retain_fast_actions(self, fast_actor, fast_distillation_steps)
        guard_rollout(self, folder, rank)
        log = self.logger.log
        write_forward_tracking = (
            track_near_one_mps(self) if rank == 0 and terrain_level is not None else None
        )

        def log_and_snapshot(*args, **kwargs):
            it = self.current_learning_iteration
            if it in (start, stop_iteration - 1) or it % RECOVERY_INTERVAL == 0:
                synchronized_snapshot(self, folder, rank)
            log(*args, **kwargs)
            if write_forward_tracking is not None:
                write_forward_tracking(it)

        self.logger.log = log_and_snapshot
        return result

    WaistRunner.load = restore
    run_train(TASK, cfg, folder)


def supervise(source, updates, terrain_level, num_envs=2048, terrain_size=None,
              focus_locomotion=False, workers=3, forward_huber_weight=None,
              hard_terrain_fraction=0., hard_terrain_columns=None,
              hard_reference=None, hard_reference_weight=0.,
              fast_reference=None, fast_reference_weight=0., hard_repair_rewards=False,
              initial_actor=None, hard_medium_fraction=0., fast_distillation_steps=0,
              hard_medium_track_weight=0.):
    state = load_recovery_checkpoint(source)
    initial_iteration = int(state['iter'])
    saved_iteration = initial_iteration
    del state
    stop_iteration = 30000 if updates is None else initial_iteration + 1 + updates
    if stop_iteration <= initial_iteration + 1:
        raise ValueError('The stop iteration must leave at least one update')
    root = source.parent.parent
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    name = 'resample' if terrain_level is None else f'terrain{terrain_level}_posttrain'
    if focus_locomotion:
        name += '_locomotion_focus'
    if forward_huber_weight is not None:
        weight = f'{forward_huber_weight:g}'.replace('.', 'p')
        name = f'forward_huber_{weight}'
    if hard_terrain_fraction:
        name += '_mixed_l3_l9'
    if hard_terrain_columns is not None:
        name += '_focused_tiles'
    if hard_reference:
        name += '_leg_anchor'
    if fast_reference:
        name += '_fast_anchor'
    if hard_repair_rewards:
        name += '_hard_repair'
    if initial_actor:
        name += '_warm_actor'
    if hard_medium_fraction:
        name += '_hard_medium'
    if fast_distillation_steps:
        name += '_fast_rehearsal'
    if hard_medium_track_weight:
        name += '_medium_tracking'
    attempt = 0
    stalled_retries = 0
    while True:
        resume_from_iteration = saved_iteration
        folder = root / f'{stamp}_{name}_{attempt:03d}'
        folder.mkdir()
        (folder / 'resume.json').write_text(json.dumps({
            'checkpoint': str(source),
            'initial_checkpoint_iteration': initial_iteration,
            'attempt_checkpoint_iteration': resume_from_iteration,
            'final_checkpoint_iteration': stop_iteration - 1,
            'terrain_level': terrain_level,
            'terrain_size_m': terrain_size,
            'focus_locomotion': focus_locomotion,
            'attempt': attempt,
            'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'environments_per_gpu': num_envs,
            'workers': workers,
            'forward_huber_weight': forward_huber_weight,
            'hard_terrain_fraction': hard_terrain_fraction,
            'hard_terrain_columns': hard_terrain_columns,
            'hard_reference': str(hard_reference) if hard_reference else None,
            'hard_reference_weight': hard_reference_weight,
            'fast_reference': str(fast_reference) if fast_reference else None,
            'fast_reference_weight': fast_reference_weight,
            'hard_repair_rewards': hard_repair_rewards,
            'initial_actor': str(initial_actor) if initial_actor else None,
            'warm_start_applied': bool(initial_actor and saved_iteration == initial_iteration),
            'hard_medium_fraction': hard_medium_fraction,
            'fast_distillation_steps': fast_distillation_steps,
            'hard_medium_track_weight': hard_medium_track_weight,
            'recovery_interval': RECOVERY_INTERVAL,
        }, indent=2))
        print('TRAIN_RUN', folder, flush=True)
        cmd = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
               f'--nproc-per-node={workers}', __file__, str(source), '--worker', str(folder),
               '--attempt', str(attempt), '--stop-iteration', str(stop_iteration),
               '--num-envs', str(num_envs)]
        if terrain_level is not None:
            cmd += ['--terrain-level', str(terrain_level)]
        if terrain_size is not None:
            cmd += ['--terrain-size', str(terrain_size)]
        if focus_locomotion:
            cmd += ['--focus-locomotion']
        if forward_huber_weight is not None:
            cmd += ['--forward-huber-weight', str(forward_huber_weight)]
        if hard_terrain_fraction:
            cmd += ['--hard-terrain-fraction', str(hard_terrain_fraction)]
        if hard_terrain_columns is not None:
            cmd += ['--hard-terrain-columns', *map(str, hard_terrain_columns)]
        if hard_reference:
            cmd += ['--hard-reference', str(hard_reference),
                    '--hard-reference-weight', str(hard_reference_weight)]
        if fast_reference:
            cmd += ['--fast-reference', str(fast_reference),
                    '--fast-reference-weight', str(fast_reference_weight)]
        if hard_repair_rewards:
            cmd += ['--hard-repair-rewards']
        if initial_actor and saved_iteration == initial_iteration:
            cmd += ['--initial-actor', str(initial_actor)]
        if hard_medium_fraction:
            cmd += ['--hard-medium-fraction', str(hard_medium_fraction)]
        if fast_distillation_steps:
            cmd += ['--fast-distillation-steps', str(fast_distillation_steps)]
        if hard_medium_track_weight:
            cmd += ['--hard-medium-track-weight', str(hard_medium_track_weight)]
        with (folder / 'train.log').open('w') as out:
            status = subprocess.run(cmd, stdout=out, stderr=subprocess.STDOUT).returncode
        if status == 0:
            final = load_recovery_checkpoint(folder / f'model_{stop_iteration - 1}.pt')
            assert final['iter'] == stop_iteration - 1
            print('TRAIN_COMPLETE', folder, final['iter'], final['infos']['env_state'], flush=True)
            return
        log = (folder / 'train.log').read_text(errors='replace')
        physics_fault = ('FloatingPointError: Non-finite Roban physics;' in log and
                         any(folder.glob('nan_dumps_rank*/nan_dump_*.npz')))
        recorded_fault = ('RecoverableNumericalError:' in log and
                          any(folder.glob('numerical_fault_rank*.pt')))
        if not (physics_fault or recorded_fault):
            raise SystemExit(status)
        candidate = folder / 'recovery.pt'
        if candidate.is_file():
            try:
                checkpoint = load_recovery_checkpoint(candidate)
                candidate_iteration = int(checkpoint['iter'])
                del checkpoint
            except (OSError, RuntimeError, ValueError, EOFError, pickle.UnpicklingError) as error:
                print('Ignoring invalid recovery checkpoint:', error, flush=True)
            else:
                if saved_iteration < candidate_iteration < stop_iteration - 1:
                    source = candidate
                    saved_iteration = candidate_iteration
                    stalled_retries = 0
        if saved_iteration == resume_from_iteration:
            stalled_retries += 1
        if stalled_retries >= MAX_RETRIES_WITHOUT_PROGRESS:
            raise RuntimeError(f'Numerical faults repeatedly prevented progress from {source}')
        attempt += 1
        print('Physics fault' if physics_fault else 'Numerical fault',
              'resampling from', source, 'attempt', attempt, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--attempt', type=int, default=0)
    parser.add_argument('--updates', type=int)
    parser.add_argument('--stop-iteration', type=int, default=30000)
    parser.add_argument('--terrain-level', type=int)
    parser.add_argument('--num-envs', type=int, default=2048)
    parser.add_argument('--terrain-size', type=float, help='Side length of one square tile in metres')
    parser.add_argument('--focus-locomotion', action='store_true')
    parser.add_argument('--workers', type=int, choices=(1, 3), default=3)
    parser.add_argument('--forward-huber-weight', type=float,
                        help='Magnitude of the additional forward speed error penalty')
    parser.add_argument('--hard-terrain-fraction', type=float, default=0.,
                        help='Probability of the highest level on eligible terrain columns')
    parser.add_argument('--hard-terrain-columns', nargs='+', type=int,
                        help='Terrain columns eligible for the highest level (default all)')
    parser.add_argument('--hard-reference', type=Path, help='Reference actor checkpoint for low-speed hard terrain')
    parser.add_argument('--hard-reference-weight', type=float, default=0.)
    parser.add_argument('--fast-reference', type=Path, help='Reference actor checkpoint for fast commands on the base level')
    parser.add_argument('--fast-reference-weight', type=float, default=0.)
    parser.add_argument('--hard-repair-rewards', action='store_true',
                        help='Add hard-ground drift and physical fall costs')
    parser.add_argument('--initial-actor', type=Path, help='Warm start the actor while preserving critic state')
    parser.add_argument('--hard-medium-fraction', type=float, default=0.,
                        help='Fraction of moving hard-ground commands sampled between .45 and .65 m/s')
    parser.add_argument('--fast-distillation-steps', type=int, default=0,
                        help='Extra actor-only rehearsal steps on high-speed rollout observations')
    parser.add_argument('--hard-medium-track-weight', type=float, default=0.,
                        help='Additional hard-ground forward error cost on medium commands')
    args = parser.parse_args()
    if args.num_envs <= 0:
        parser.error('--num-envs must be positive')
    if args.terrain_size is not None and not args.terrain_size > 2:
        parser.error('--terrain-size must leave space inside the 1 m edge margin')
    if args.forward_huber_weight is not None and (
        not math.isfinite(args.forward_huber_weight) or args.forward_huber_weight < 0
    ):
        parser.error('--forward-huber-weight must be finite and nonnegative')
    if not 0 <= args.hard_terrain_fraction < 1:
        parser.error('--hard-terrain-fraction must be in [0, 1)')
    if args.hard_terrain_fraction and args.terrain_level is None:
        parser.error('--hard-terrain-fraction requires a base --terrain-level')
    if args.hard_terrain_columns is not None and not args.hard_terrain_fraction:
        parser.error('--hard-terrain-columns requires a positive --hard-terrain-fraction')
    if args.hard_reference:
        args.hard_reference = args.hard_reference.resolve()
        if (not args.hard_terrain_fraction or not math.isfinite(args.hard_reference_weight)
                or args.hard_reference_weight <= 0):
            parser.error('--hard-reference requires hard terrain sampling and a positive finite weight')
    elif args.hard_reference_weight:
        parser.error('--hard-reference-weight requires --hard-reference')
    if args.fast_reference:
        args.fast_reference = args.fast_reference.resolve()
        if (not args.hard_reference or not math.isfinite(args.fast_reference_weight)
                or args.fast_reference_weight <= 0):
            parser.error('--fast-reference requires a hard-terrain reference and a positive finite weight')
    elif args.fast_reference_weight:
        parser.error('--fast-reference-weight requires --fast-reference')
    if args.hard_repair_rewards and not args.hard_terrain_fraction:
        parser.error('--hard-repair-rewards requires hard terrain sampling')
    if not 0 <= args.hard_medium_fraction <= 1:
        parser.error('--hard-medium-fraction must be in [0, 1]')
    if args.hard_medium_fraction and not args.hard_terrain_fraction:
        parser.error('--hard-medium-fraction requires hard terrain sampling')
    if args.fast_distillation_steps < 0:
        parser.error('--fast-distillation-steps must be nonnegative')
    if args.fast_distillation_steps and not args.fast_reference:
        parser.error('--fast-distillation-steps requires --fast-reference')
    if args.fast_distillation_steps and not args.worker and args.workers != 1:
        parser.error('--fast-distillation-steps requires one worker')
    if not math.isfinite(args.hard_medium_track_weight) or args.hard_medium_track_weight < 0:
        parser.error('--hard-medium-track-weight must be finite and nonnegative')
    if args.hard_medium_track_weight and not args.hard_medium_fraction:
        parser.error('--hard-medium-track-weight requires medium hard terrain commands')
    if args.initial_actor:
        args.initial_actor = args.initial_actor.resolve()
    if args.worker:
        worker(args.source.resolve(), args.worker, args.attempt, args.stop_iteration,
               args.terrain_level, args.num_envs, args.terrain_size, args.focus_locomotion,
               args.forward_huber_weight, args.hard_terrain_fraction, args.hard_terrain_columns,
               args.hard_reference, args.hard_reference_weight, args.fast_reference, args.fast_reference_weight,
               args.hard_repair_rewards, args.initial_actor, args.hard_medium_fraction, args.fast_distillation_steps,
               args.hard_medium_track_weight)
    else:
        supervise(args.source.resolve(), args.updates, args.terrain_level, args.num_envs,
                  args.terrain_size, args.focus_locomotion, args.workers, args.forward_huber_weight,
                  args.hard_terrain_fraction, args.hard_terrain_columns,
                  args.hard_reference, args.hard_reference_weight, args.fast_reference, args.fast_reference_weight,
                  args.hard_repair_rewards, args.initial_actor, args.hard_medium_fraction, args.fast_distillation_steps,
                  args.hard_medium_track_weight)
