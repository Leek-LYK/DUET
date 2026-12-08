"""DUET runner preserving a Roban-specific ONNX metadata contract."""
import math
import os
import torch
from mjlab.rl.exporter_utils import attach_metadata_to_onnx
from mjlab.rl.runner import MjlabOnPolicyRunner
from src.assets.robots.roban import XML_SHA256
from src.tasks.duet.rl import DuetOnPolicyRunner
from src.tasks.duet.rl.export_metadata import build_deploy_metadata


class RobanDuetRunner(DuetOnPolicyRunner):
  def __init__(self, env, train_cfg, log_dir=None, device='cpu'):
    super().__init__(env, train_cfg, log_dir, device)
    guard = self.env.unwrapped.sim.nan_guard
    if guard.enabled:
      check_and_dump = guard.check_and_dump

      def stop_on_invalid_physics(data):
        if check_and_dump(data):
          raise FloatingPointError('Non-finite Roban physics; first-failure states dumped by NanGuard')
        return False

      guard.check_and_dump = stop_on_invalid_physics

    update = self.alg.update

    def checked_update(*args, **kwargs):
      losses = update(*args, **kwargs)
      if any(not math.isfinite(float(v)) for v in losses.values()):
        raise FloatingPointError(f'Non-finite Roban PPO loss at iteration {self.current_learning_iteration}: {losses}')
      finite = [torch.isfinite(p).all() for net in (self.alg.actor, self.alg.critic)
                for p in net.parameters()]
      if not bool(torch.stack(finite).all()):
        raise FloatingPointError(f'Non-finite Roban PPO parameter at iteration {self.current_learning_iteration}')
      return losses

    self.alg.update = checked_update

  def save(self, path: str, infos=None):
    MjlabOnPolicyRunner.save(self, path, infos)
    policy_dir = os.path.dirname(path)
    filename = 'policy.onnx'
    self.export_policy_to_onnx(policy_dir, filename)
    meta = build_deploy_metadata(self.env.unwrapped, 'local')
    meta.update(task='DUET-Roban-S22-21Dof', robot_root_body='base_link',
                source_mjcf_sha256=XML_SHA256,
                height_reference='base_link above foot sole')
    attach_metadata_to_onnx(os.path.join(policy_dir, filename), meta)
