"""Numerical fault capture and recovery checkpoint validation for waist training."""
import math

import torch


class RecoverableNumericalError(FloatingPointError):
    """A numerical fault with a saved diagnostic and a checkpoint to roll back to."""


def named_tensors(value, name=''):
    if isinstance(value, torch.Tensor):
        yield name, value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from named_tensors(child, f'{name}/{key}')
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from named_tensors(child, f'{name}/{index}')


def nonfinite_fields(tensors):
    flags = {}
    for name, value in tensors:
        if value.is_floating_point() or value.is_complex():
            flags.setdefault(value.device, []).append((name, torch.isfinite(value).all()))
    invalid = []
    for checks in flags.values():
        names, finite = zip(*checks)
        invalid.extend(name for name, ok in zip(names, torch.stack(finite).tolist()) if not ok)
    return invalid


def load_recovery_checkpoint(path):
    state = torch.load(path, map_location='cpu', weights_only=False)
    for key in ('actor_state_dict', 'critic_state_dict', 'optimizer_state_dict'):
        if not state.get(key):
            raise ValueError(f'Missing {key} in {path}')
    if not state['optimizer_state_dict'].get('state'):
        raise ValueError(f'Missing optimizer moments in {path}')
    invalid = nonfinite_fields(named_tensors(state))
    if invalid:
        raise ValueError(f'Non-finite checkpoint {path}: {invalid}')
    return state


def save_fault(runner, folder, rank, kind, **details):
    path = folder / f'numerical_fault_rank{rank}.pt'
    tmp = path.with_suffix('.tmp')
    torch.save({
        'kind': kind,
        'rank': rank,
        'iteration': runner.current_learning_iteration,
        'common_step_counter': runner.env.unwrapped.common_step_counter,
        **details,
    }, tmp)
    tmp.replace(path)
    return path


def guard_rollout(runner, folder, rank):
    env = runner.env
    manager = env.unwrapped.observation_manager
    step = env.step
    get_obs = env.get_observations
    update = runner.alg.update

    def check(tensors):
        invalid = nonfinite_fields(tensors.items())
        if not invalid:
            return
        failures = {}
        for name in invalid:
            tensor = tensors[name]
            indices = (~torch.isfinite(tensor)).nonzero()[:16]
            fields = []
            if name.startswith('obs/'):
                group = name.removeprefix('obs/')
                columns = set(indices[:, -1].tolist())
                offset = 0
                for term, shape in zip(manager.active_terms[group], manager.group_obs_term_dim[group]):
                    end = offset + math.prod(shape)
                    if any(offset <= column < end for column in columns):
                        fields.append(term)
                    offset = end
            rows = indices[:, 0].unique()[:8]
            failures[name] = {
                'indices': indices.cpu(),
                'observation_terms': fields,
                'env_ids': rows.cpu(),
                'values': tensor[rows].detach().cpu(),
            }
        path = save_fault(runner, folder, rank, 'rollout', tensors=failures)
        raise RecoverableNumericalError(f'Non-finite rollout tensors {invalid}; saved {path}')

    def checked_step(actions):
        check({'actions': actions, 'critic_value': runner.alg.transition.values})
        obs, rewards, dones, extras = step(actions)
        tensors = {f'obs/{group}': tensor for group, tensor in obs.items()}
        check({**tensors, 'rewards': rewards})
        return obs, rewards, dones, extras

    def checked_observations():
        obs = get_obs()
        check({f'obs/{group}': tensor for group, tensor in obs.items()})
        return obs

    def checked_update(*args, **kwargs):
        try:
            return update(*args, **kwargs)
        except FloatingPointError as error:
            if not str(error).startswith('Non-finite Roban PPO '):
                raise
            path = save_fault(runner, folder, rank, 'ppo_update', reason=str(error))
            raise RecoverableNumericalError(f'{error}; saved {path}') from error

    env.step = checked_step
    env.get_observations = checked_observations
    runner.alg.update = checked_update
    runner.cfg['check_for_nan'] = False


def synchronized_snapshot(runner, folder, rank):
    state = runner.alg.save()
    invalid = nonfinite_fields(named_tensors(state))
    if invalid:
        save_fault(runner, folder, rank, 'checkpoint', fields=invalid)
    failed = bool(invalid)
    if torch.distributed.is_initialized():
        failed_across_ranks = torch.tensor(int(failed), device=runner.device)
        torch.distributed.all_reduce(failed_across_ranks, op=torch.distributed.ReduceOp.MAX)
        failed = bool(failed_across_ranks.item())
    if failed:
        raise RecoverableNumericalError('A rank detected a non-finite checkpoint state')
    if rank == 0:
        state.update(iter=runner.current_learning_iteration, infos={'env_state': {
            'common_step_counter': runner.env.unwrapped.common_step_counter}})
        tmp = folder / 'recovery.tmp'
        torch.save(state, tmp)
        tmp.replace(folder / 'recovery.pt')
