# Roban S22 · StrongDR 40K 使用与续训

[下载 PPO checkpoint](model_40000.pt) · [Roban 模型与电机参数](../../../../src/assets/robots/roban/__init__.py) · [完整训练沿革](../../../../documents/duet/roban_s22_0_to_48k_training_reference.md)

任务为 `Roban-S22-JointTracking-V2-StrongDR-Terrain`。策略控制腰和双腿共 13 个关节，同时输出双臂 8 个跟踪残差，**完整输出为 21 维**。外部提供移动速度、高度和双臂参考，腰 yaw 由策略控制。本目录的 `model_40000.pt` 包含 Actor、Critic、观测归一化、Adam 状态与课程计数。直接续训请看末节。

## 快速检查模型

在本目录用 DUET 训练环境运行。以下示例加载确定性 Actor，输入默认站姿、双臂参考保持默认的第一帧。

```python
import hashlib
from pathlib import Path

import torch
from tensordict import TensorDict
from rsl_rl.models import MLPModel

path = Path("model_40000.pt")
assert hashlib.sha256(path.read_bytes()).hexdigest() == "6fcd49aec7f20e4778386f80814e085aa829134c23852ddb17f36a921d627946"
state = torch.load(path, map_location="cpu", weights_only=True)
assert state["iter"] == 40000
assert state["infos"]["env_state"]["common_step_counter"] == 960024
assert state["optimizer_state_dict"]["state"] and state["critic_state_dict"]
obs = torch.zeros(1, 91)
obs[0, 5] = -1.0
obs[0, 74] = 0.765
batch = TensorDict({"actor": obs}, batch_size=[1])
actor = MLPModel(
    batch, obs_groups={"actor": ["actor"]}, obs_set="actor", output_dim=21,
    hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True,
    distribution_cfg={"class_name": "rsl_rl.modules:GaussianDistribution",
                      "init_std": 1.0, "std_type": "scalar"},
)
actor.load_state_dict(state["actor_state_dict"], strict=True)
actor.eval()
with torch.inference_mode():
    actions = actor(batch).numpy()
assert actions.shape == (1, 21) and torch.isfinite(torch.from_numpy(actions)).all()
print(actions)
```

## 控制指令与输入

以下以单机器人为例。每 **20 ms** 输入一次原始物理量，`obs` 为 float32 `[1, 91]`。切片从 0 开始，右端不含。模型内部完成归一化。

| 切片 | 内容 |
|---|---|
| [0:3] | 胸部根链接 `base_link` 局部 XYZ 角速度，rad/s |
| [3:6] | 胸部局部的单位重力向量。R 为胸部到世界的旋转矩阵时取 `R.T @ [0, 0, -1]` |
| [6:9] | 机体速度指令 `[vx, vy, wz]`，单位 m/s、m/s、rad/s |
| [9:11] | 步态相位 `[sin(θ), cos(θ)]`。θ = 2π × ((k × 0.02) mod 0.6) / 0.6，k 从重置后的 0 开始，每个策略周期加 1。三维速度指令范数小于 0.1 时两项均置零 |
| [11:32] | 21 个实测关节角减默认角，rad |
| [32:53] | 21 个关节速度，默认速度全零，rad/s |
| [53:74] | 上一帧原始 Actor 输出，重置时全零 |
| [74] | 高度指令，m。胸部根链接相对较低侧脚底的高度，模型中按根部 Z 减较低脚底 site 的 Z 再加 0.005 m 计算 |
| [75:83] | 上一周期保持的双臂参考角减默认臂姿，rad |
| [83:91] | 上一周期保持的双臂参考速度，rad/s |

- `vx` 前正后负，范围 **[−1.0, +1.1]**。左移 `vy` 为正，范围 **[−0.5, +0.5]**。左转 `wz` 为正，范围 **[−1.0, +1.0]**。例如前走给 `[0.5, 0, 0]`，右移给 `[0, -0.3, 0]`，原地左转给 `[0, 0, 0.4]`。
- 名义站高 **0.765 m**。近静止高度范围 **0.560–0.765 m**，三维速度指令范数大于 0.1 时用 **0.650–0.765 m**。下蹲时先将速度置零，再平滑降低高度指令，起身时逐步升回站高。
- 双臂初始参考取默认臂姿，参考速度为零。只测行走时持续保持这组参考。跟踪时以 50 Hz 提供连续的 8 维绝对关节角，顺序为左臂 1–4、右臂 1–4。

## 关节顺序与输出解码

`actions` 为 float32 `[1, 21]`。取 `import numpy as np

a = actions[0]`。观测、动作和控制目标都按下表顺序排列。关节名中的序号按升序展开。

| 索引 | 关节 | 默认角 rad |
|---|---|---|
| 0 | waist_yaw_joint | 0 |
| 1–6 | leg_l1_joint … leg_l6_joint | −0.477, −0.059, −0.330, 0.621, −0.271, 0 |
| 7–12 | leg_r1_joint … leg_r6_joint | +0.477, +0.059, +0.330, 0.621, −0.271, 0 |
| 13–16 | zarm_l1_joint … zarm_l4_joint | 0, 0, 0, −0.15 |
| 17–20 | zarm_r1_joint … zarm_r4_joint | 0, 0, 0, −0.15 |

**时序**：先用缓存参考推理，再推进一帧双臂参考。用新参考生成电机目标，缓存原始动作和新参考供下一次推理。以下为控制循环片段，`q_default`、`kp` 和 `limit` 均为按关节顺序排列的 21 维数组。

```python
import numpy as np

a = actions[0]
scale = 0.25 * limit[:13] / kp[:13]
waist_legs = q_default[:13] + scale * a[:13]
arms = np.clip(q_ref_new + 0.75 * np.tanh(a[13:]), arm_soft_lo, arm_soft_hi)
q_target = np.concatenate([waist_legs, arms])
dq_ref_held = (q_ref_new - q_ref_held) / 0.02
q_ref_held = q_ref_new.copy()
previous_action = a.copy()
```

软限位以 [MJCF](../../../../src/assets/robots/roban/mjcf/biped_s17_verified_handball_fixedhead.xml) 的关节区间中点为中心，取原区间宽度的 90%。标称仿真用零编码器偏置。复现训练时，腰腿目标需减去对应偏置。标称位置 PD 每 **5 ms** 更新一次，保持同一目标四步。自定义力矩控制按 `clip(kp * (q_target - q) - kd * dq, -limit, limit)` 计算。复现时延时，每个机器人全关节共享 0–4 个物理步的位置目标延迟，即 0–20 ms。

| 关节，两侧同值 | Kp | Kd | 力矩上限 N·m |
|---|---:|---:|---:|
| 腰 | 40.1792 | 3.5579 | 80 |
| 腿 1 | 90.1792 | 3.5579 | 150 |
| 腿 2、4 | 150.0984 | 8.3088 | 150 |
| 腿 3 | 40.1792 | 3.5579 | 70 |
| 腿 5、6 | 34.2506 | 2.9072 | 74 |
| 臂 1 | 14.2506 | 1.9072 | 14.1 |
| 臂 2、3、4 | 14.2506 | 1.9072 | 37 |

## 从 40K 继续 PPO 训练

在 DUET 仓库根目录执行以下命令，将随仓库提供的权重复制到训练入口读取的路径。若目标已经存在，保留现有文件并校验其哈希。

```bash
ckpt=logs/rsl_rl/2026-11-17_20-13-09-JointTracking-V2-StrongDR-Terrain-Roban_S22_21dof/model_40000.pt
mkdir -p "$(dirname "$ckpt")"
cp -n exported/Roban/01_Locomotion/20261118_StrongDR_40000/model_40000.pt "$ckpt"
echo "6fcd49aec7f20e4778386f80814e085aa829134c23852ddb17f36a921d627946  $ckpt" | sha256sum -c -
```

确认哈希通过且 GPU 可用后，下面两条命令**任选一条**。第一条沿用原奖励与采样，第二条使用后续 48K 的分层速度指令采样。脚本按分支检查物理 GPU 编号，其他机器需先按可用卡调整脚本的 `GPUS` 映射和环境变量。

```bash
CUDA_VISIBLE_DEVICES=5 PYTHONPATH=. python scripts/roban_joint_tracking_velocity_ablation.py control
```

```bash
CUDA_VISIBLE_DEVICES=6 PYTHONPATH=. python scripts/roban_joint_tracking_velocity_ablation.py command_mix
```

两条入口默认各跑 2,048 个环境，seed 11，每轮 24 步，新增 8,000 轮。确认首轮从 **40001** 开始，恢复的 `common_step_counter=960024`，首个有效重置的 DR 强度为 1、地形上限为 9。环境和随机数流重新初始化。结果写入 `logs/rsl_rl/DUET_Roban_40K_Velocity_Ablation/`，每 1,000 轮保存，目标为 `model_48000.pt`。

[续训入口及恢复检查](../../../../scripts/roban_joint_tracking_velocity_ablation.py) · [StrongDR 课程和参数](../../../../documents/duet/roban_strong_dr_resume_20261117.md) · [双臂残差实现](../../../../src/tasks/duet/config/roban/joint_tracking_v2.py)
