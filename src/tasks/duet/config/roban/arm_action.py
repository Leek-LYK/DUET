"""Roban arm action with separate left/right stationary-arm sampling."""
from dataclasses import dataclass
import torch
from src.tasks.common.mdp.actions import UpperBodyPoseAction, UpperBodyPoseActionCfg


class RobanUpperBodyPoseAction(UpperBodyPoseAction):
  def __init__(self, cfg, env):
    super().__init__(cfg, env)
    if not all(n.startswith(('zarm_l', 'zarm_r')) for n in self.joint_names):
      raise ValueError(f'Unexpected Roban arm joints: {self.joint_names}')
    self._arm_group = torch.tensor([0 if n.startswith('zarm_l') else 1
                                    for n in self.joint_names],
                                   device=self.device, dtype=torch.long)
    self._num_groups = 2


@dataclass(kw_only=True)
class RobanUpperBodyPoseActionCfg(UpperBodyPoseActionCfg):
  def build(self, env):
    return RobanUpperBodyPoseAction(self, env)
