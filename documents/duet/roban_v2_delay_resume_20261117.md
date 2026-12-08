# Roban V2 motor-target delay continuation, 2026-11-17

This experiment continues the 91-observation / 21-action full-body policy
`Roban-S22-JointTracking-V2-Flat`. The source is
`logs/rsl_rl/2026-11-13_00-00-38-JointTracking-V2-HeightPrecision-Roban_S22_21dof/model_25000.pt`,
SHA-256 `9e13a15b55b4f1d767554decf6ab49525356a0b5f345b2df6b2322cc507be811`.
Its 21 position actuators had no target delay. Observation delay settings in
the saved YAML are separate and do not implement motor-target latency.

The new task is `Roban-S22-JointTracking-V2-Delay-Flat`. It buffers the final
PD position targets for all 21 joints at the 200 Hz physics loop. At each
episode reset, each environment draws one uniform integer lag from 0 through
4 inclusive; all joints in that environment share that lag. The lag is held
until the next reset. Thus the training distribution is 0, 5, 10, 15 and 20 ms.
Current joint feedback remains current, and all original gains, torque limits,
arm residual authority, observation dimensions and tracking rewards are retained.

This follows LejuLab-Train commit
[`845f373949d9084e59510f96cf4c82a2089f0781`](https://github.com/LejuRobotics/LejuLab-Train/blob/845f373949d9084e59510f96cf4c82a2089f0781/source/leju_robot/leju_robot/actuators/actuator_pd.py),
whose delayed actuator advances its command history at physics frequency and
samples lag on reset. Its
[`assets/leju.py`](https://github.com/LejuRobotics/LejuLab-Train/blob/845f373949d9084e59510f96cf4c82a2089f0781/source/leju_robot/leju_robot/assets/leju.py)
sets RobanS17 `min_delay=0`, `max_delay=4`. Reference source copies are under
`outputs/roban_joint_tracking_delay/reference_lejulab_845f373949d9/`.

mjlab also writes controls after resetting environments, without taking a
physics step. The task-local actuator wrapper gates history updates using
`env._sim_step_counter`; these extra writes cannot shorten the delay of other
environments. Reset rows clear their history and initialize with their first
new target, with no target leakage from the previous episode.

Only the positive x command endpoint changes: `[-1.0, 1.0]` becomes
`[-1.0, 1.1] m/s`. Lateral commands remain `[-0.5, 0.5] m/s`, yaw commands
remain `[-1.0, 1.0] rad/s`. The mature height reward scale is pinned at 12.5;
the completed early height curriculum is not restarted.

The continuation restores actor, critic, observation normalization, Adam state
and `common_step_counter=600024`. A private checkpoint copy changes only the
iteration label from 25000 (last completed) to 25001 (next update). Exactly
15000 updates cover labels 25001 through 40000; the expected final common
step counter is 960024. Simulator state and RNG start afresh, consistent with
the existing checkpoint format. The source checkpoint is preserved.

The run uses physical GPU 7, 2048 environments, seed 11, 24 policy steps per
update, fixed learning rate 0.0001 and entropy coefficient 0.002. It saves every
1000 iterations and at completion, and uses TensorBoard with W&B disabled.

Run directory:
`logs/rsl_rl/2026-11-17_14-40-56-JointTracking-V2-Delay0to20ms-Vx1p1-Roban_S22_21dof/`.
Launch record, source archive, resume provenance and stdout are in
`outputs/roban_joint_tracking_delay/resume25000_20261117_144043/`.
The current process record is `outputs/roban_joint_tracking_delay/active_run.json`.

TensorBoard listens on the server's `127.0.0.1:6009`. From the client:

```bash
ssh -N -L 6009:127.0.0.1:6009 liyinkun@172.16.40.32
```

Then open <http://127.0.0.1:6009>. VS Code port forwarding for 6009 also works.

Bounded validation passed on GPU 7 with 64 environments and 3 PPO updates.
The actual simulator control matched all five delay values exactly, including
target arrival inside the four-substep policy interval. Partial-reset isolation
and non-physics write handling passed. Restored actor, critic, normalizers and
optimizer tensors matched the source exactly; PPO continued with finite values
and correct counters. See
`outputs/roban_joint_tracking_delay/validation_20261117/validation.json`.
These checks validate the implementation and resume path; policy performance
under delay and hardware robustness still require evaluation after training.
