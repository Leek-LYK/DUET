"""Continue the 48K Roban command_mix policy at a nominal height of 0.800 m."""

import argparse
from dataclasses import fields
import json
import math
import os
from pathlib import Path
import shutil

import torch

from roban_contact_precision import install
from roban_s22_48k_experiment import (
    ROOT, SHA, SOURCE, TASK, RobanVelocityCommandMixCfg, Runner, TrainConfig,
    load_env_cfg, load_rl_cfg, register_mjlab_task, run_train,
)


RUN_ROOT = ROOT / 'logs/rsl_rl/DUET_Roban_48K_NominalHeight'
HEIGHT_TASK = TASK + '-CommandMix-NominalHeight0800'
FIRST_UPDATE = 48001
LAST_UPDATE = 52000
NOMINAL_HEIGHT = 0.8


class NominalHeightRunner(Runner):
    large = False

    def load(self, path, *args, **kwargs):
        super().load(path, *args, **kwargs)
        raw = self.env.unwrapped
        height = raw.command_manager.get_term('base_height')
        # The command manager samples both bands on reset, then selects the
        # active target on the first environment step.
        squat, walk = height._squat_target, height._walk_target
        is_nominal = squat == NOMINAL_HEIGHT
        assert torch.equal(is_nominal, walk == NOMINAL_HEIGHT)
        assert (is_nominal | ((squat >= 0.56) & (squat <= 0.765))).all()
        assert (is_nominal | ((walk >= 0.65) & (walk <= 0.765))).all()
        nominal_count = int(is_nominal.sum())
        assert 0 < nominal_count < raw.num_envs
        assert self.current_learning_iteration == FIRST_UPDATE
        evidence = {
            'nominal_height_m': height.nominal_height,
            'sampled_height_range_m': height.cfg.height_range,
            'walk_min_height_m': height.cfg.walk_min_height,
            'nominal_env_count': nominal_count,
            'num_envs': raw.num_envs,
            'counter': raw.common_step_counter,
        }
        directory = Path(self.logger.log_dir)
        (directory / 'first_height_reset.json').write_text(json.dumps(evidence, indent=2))
        print('FIRST_HEIGHT_RESET', json.dumps(evidence), flush=True)

        log = self.logger.log

        def save_first_update(**metrics):
            log(**metrics)
            if metrics['it'] == FIRST_UPDATE:
                assert all(math.isfinite(value) for value in metrics['loss_dict'].values())
                assert (height.command == NOMINAL_HEIGHT).any()
                assert raw.common_step_counter == (FIRST_UPDATE + 1) * self.cfg['num_steps_per_env']
                self.save(str(directory / f'model_{FIRST_UPDATE}.pt'))
                self.logger.log = log

        self.logger.log = save_first_update

    def save(self, path, infos=None):
        super().save(path, infos)
        contract_path = Path(path).parent / 'joint_tracking_contract.json'
        contract = json.loads(contract_path.read_text())
        height = self.env.unwrapped.command_manager.get_term('base_height')
        contract.update(
            task=HEIGHT_TASK,
            nominal_height_m=height.nominal_height,
            sampled_height_range_m=height.cfg.height_range,
        )
        contract_path.write_text(json.dumps(contract, indent=2))


def training_config(run_dir):
    env = load_env_cfg(TASK)
    env.scene.num_envs = 2048
    twist = env.commands['twist']
    env.commands['twist'] = RobanVelocityCommandMixCfg(
        **{field.name: getattr(twist, field.name) for field in fields(twist)}
    )
    env.commands['base_height'].nominal_height = NOMINAL_HEIGHT
    env.sim.nan_guard.output_dir = str(run_dir / 'nan_dumps')

    agent = load_rl_cfg(TASK)
    agent.experiment_name = RUN_ROOT.name
    agent.seed = 11
    agent.logger = 'tensorboard'
    agent.upload_model = False
    agent.resume = True
    agent.load_run = '^baseline$'
    agent.load_checkpoint = '^model_48000[.]pt$'
    agent.max_iterations = LAST_UPDATE - FIRST_UPDATE + 1
    agent.save_interval = 1000
    return TrainConfig(env=env, agent=agent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES')
    if gpu not in ('6', '7') or run_dir.parent != RUN_ROOT or run_dir.name == 'baseline':
        parser.error('Use GPU 6 or 7 and a run directory under the nominal-height experiment.')

    run_dir.mkdir(parents=True, exist_ok=True)
    bridge = RUN_ROOT / 'baseline' / SOURCE.name
    bridge.parent.mkdir(exist_ok=True)
    if not bridge.is_symlink():
        bridge.symlink_to(SOURCE)
    assert bridge.resolve() == SOURCE

    install()
    config = training_config(run_dir)
    register_mjlab_task(HEIGHT_TASK, config.env, config.env, config.agent, NominalHeightRunner)
    manifest = {
        'source_checkpoint': str(SOURCE),
        'source_sha256': SHA,
        'nominal_height_m': NOMINAL_HEIGHT,
        'first_update': FIRST_UPDATE,
        'last_update': LAST_UPDATE,
        'physical_gpu': int(gpu),
        'num_envs': config.env.scene.num_envs,
        'seed': config.agent.seed,
        'pid': os.getpid(),
        'contact_precision_fix': True,
    }
    with (run_dir / 'launch.json').open('x') as stream:
        json.dump(manifest, stream, indent=2)
    for name in (Path(__file__).name, 'roban_contact_precision.py'):
        shutil.copyfile(Path(__file__).with_name(name), run_dir / name)
    run_train(HEIGHT_TASK, config, run_dir)

    last_checkpoint = run_dir / f'model_{LAST_UPDATE}.pt'
    checkpoint = torch.load(last_checkpoint, map_location='cpu', weights_only=False)
    assert checkpoint['iter'] == LAST_UPDATE
    assert checkpoint['infos']['env_state']['common_step_counter'] == (
        LAST_UPDATE + 1
    ) * config.agent.num_steps_per_env
    (run_dir / 'completed.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
