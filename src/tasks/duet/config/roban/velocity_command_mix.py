"""Keep the native twist distribution while adding explicit velocity tasks."""
from dataclasses import dataclass

import torch
from mjlab.tasks.velocity.mdp.velocity_command import (
    UniformVelocityCommand, UniformVelocityCommandCfg,
)


class RobanVelocityCommandMix(UniformVelocityCommand):
    # The conditional probabilities apply only to non-standing samples.
    modes = ('standing', 'original', 'fore_aft', 'lateral', 'diagonal', 'forward_turn')

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not cfg.heading_command or cfg.init_velocity_prob != 0.:
            raise ValueError('The Roban command mix expects heading commands and no reset velocity injection.')
        self.sample_mode = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._boundaries = torch.tensor([.50, .65, .80, .90], device=self.device)
        self._generator = torch.Generator(device=self.device).manual_seed(torch.initial_seed() + 61019)

    @staticmethod
    def _signed_velocity(unit_sample, limits, minimum):
        # Independent direction and magnitude. Slightly favor larger commands
        # while retaining the original directional limits.
        positive = unit_sample >= 0.
        limit = torch.where(positive, limits[1], -limits[0])
        magnitude = minimum + (limit - minimum) * unit_sample.abs().pow(.65)
        return torch.where(positive, magnitude, -magnitude)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        moving = ~self.is_standing_env[env_ids]
        draws = torch.rand((len(env_ids), 4), generator=self._generator, device=self.device)
        mode = torch.bucketize(draws[:, 0].contiguous(), self._boundaries) + 1
        mode = torch.where(moving, mode, 0)
        self.sample_mode[env_ids] = mode

        selected = mode >= 2
        ids = env_ids[selected]
        mode = mode[selected]
        draws = 2. * draws[selected, 1:] - 1.
        vx = self._signed_velocity(draws[:, 0], self.cfg.ranges.lin_vel_x, .20)
        vy = self._signed_velocity(draws[:, 1], self.cfg.ranges.lin_vel_y, .16)
        yaw = self._signed_velocity(draws[:, 2], self.cfg.ranges.ang_vel_z, .20)
        self.vel_command_b[ids, 0] = torch.where(mode == 3, 0., vx)
        self.vel_command_b[ids, 1] = torch.where((mode == 3) | (mode == 4), vy, 0.)
        self.vel_command_b[ids, 2] = torch.where(mode == 5, yaw, 0.)
        self.is_heading_env[ids] = False


@dataclass(kw_only=True)
class RobanVelocityCommandMixCfg(UniformVelocityCommandCfg):
    def build(self, env):
        return RobanVelocityCommandMix(self, env)
