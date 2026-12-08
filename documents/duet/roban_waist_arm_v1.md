# Roban 第三条主线 · 腰臂参考跟踪 V1

任务 `Roban-S22-WaistArmTracking-V1` 使用 12 个腿关节执行 locomotion，腰和双臂的 9 个目标采用独立参考加策略残差。48K StrongDR 指令采样策略作为评测基准。正式训练从随机权重和零课程计数开始。

| Actor 输出索引（从 0 开始） | 关节 | 电机位置目标 |
|---|---|---|
| 0 | 腰 yaw | 当前腰参考 + 0.25 × tanh(action)，再裁剪到关节软限位 |
| 1–12 | 左腿 1–6、右腿 1–6 | 默认姿态 + 关节尺度 × action，训练端叠加既有编码器偏置模型 |
| 13–20 | 左臂 1–4、右臂 1–4 | 当前手臂参考 + 0.75 × tanh(action)，再裁剪到关节软限位 |

Actor 93 维，critic 116 维。每次导出的 joint_tracking_contract.json 列出完整观测顺序与各项宽度。策略频率 50 Hz。各参考在观测前准备好，当前动作和同一份参考组合，目标在四个 5 ms 的物理步内保持。电机端共享每环境 0–4 物理步的目标时延。速度指令和奖励使用骨盆水平航向，腰参考和反馈使用模型关节空间。胸部相对骨盆向左转动对应负的腰关节参考。

仿真上层可向 `env.action_manager.get_term('waist_tracking').set_torso_yaw(goal)` 传入形状为 `[num_envs,1]` 的胸相对骨盆角度目标（rad），设置为 None 可恢复训练发生器。新目标经轨迹整形进入后续观测。V1 的腰参考工作区为 ±60°，外部目标模式的参考速度上限为 1.2 rad/s，加速度上限为 3 rad/s。双臂沿用 `upper_body_pose.set_external_target`，上层按策略周期提供连续的双臂参考轨迹。正式训练对腰臂使用程序生成的轨迹。

GPU7 正式首发使用 2048 个环境、seed 11、每轮 24 个策略步、48,000 次更新。训练入口为 `scripts/roban_waist_train.py`，使用本地 TensorBoard，并在创建环境前加载 Roban 凸碰撞修正。Roban 原有速度、高度、推扰和手臂课程与 StrongDR 课程同时从新任务的第 0 轮计数。新增腰部参考幅度沿用手臂课程。StrongDR 在第 500、2000、5000 轮分别达到 25%、50%、100%，地形等级上限在第 2000、5000、8000 轮分别达到 2、5、9。

[首发训练目录](../../logs/rsl_rl/DUET_Roban_WaistArmTracking_V1/20261120_160820_scratch) · [接口数值验证](../../logs/rsl_rl/DUET_Roban_WaistArmTracking_V1/verify_interface.log)
