# Roban S22 从零训练到 48K 基准的参考说明

48K 基准是 2026-11-19 启动的 **StrongDR `command_mix`** 组。训练从零建立一个 13 动作平地教师，再用教师蒸馏初始化 21 动作 V2。V2 的 PPO 更新标签从 0 开始，经平地联合训练、高度奖励校准、平地电机时延、强化 DR 与地形、指令采样后训练五段，最终得到 `model_48000.pt`。教师自身的 25K PPO 标签与 2,500 次监督更新分别计数。

- 基准权重 [model_48000.pt](../../logs/rsl_rl/DUET_Roban_40K_Velocity_Ablation/2026-11-19_18-06-45_command_mix/model_48000.pt)，SHA-256 `22d7536f1aaca126b91a21d12b55f2a977af85c5b1cb1c3bb27db26618a51d13`。
- 评测模型 [policy.onnx](../../logs/rsl_rl/DUET_Roban_40K_Velocity_Ablation/2026-11-19_18-06-45_command_mix/policy.onnx)，SHA-256 `b97b18454ed26bb8ad63b5e9dc6da1d823f88642117d7453b4f08bf68eb3e6f7`。

下文以保存的 `params/env.yaml`、`params/agent.yaml`、启动与续训记录、归档源码和实际 checkpoint 为准。正文中的代码路径以 DUET 仓库根目录为起点。训练记录位于被 Git 忽略的 `logs/` 和 `outputs/`，在 GitHub 克隆后需另外提供这些文件才能打开相应证据链接。

## 1. 实际训练顺序

| 阶段 | 训练方式与实际保留区间 | num_envs | seed | 交接点 |
| --- | --- | ---: | --- | --- |
| 平地教师从零开始，11 月 10 日 | 13 动作 PPO，随机初始化，后续从保存的 10K 接起 | 4096 | 1 | 教师 `model_10000.pt` |
| 平地教师续训，11 月 11 日 | 同任务继续 10001–25000，共 15000 次更新 | 4096 | 1 | 13 动作教师 `model_25000.pt` |
| V2 蒸馏，11 月 12 日 | 固定 13 动作教师，在线采样监督训练 2500 次 | 2048 | 11 | `actor_final.pt` |
| V2 平地联合 PPO，11 月 12 日 | 蒸馏 Actor 与映射后的教师 Critic 初始化，PPO 从标签 0 训练，保存的 4K 交给下一段 | 2048 | 11 | V2 `model_4000.pt` |
| V2 高度精度续训，11 月 13 日 | 完整学习状态恢复，4001–25000，共 21000 次更新 | 2048 | 11 | V2 HeightPrecision `model_25000.pt` |
| V2 Delay 平地续训，11 月 17 日 | 加电机目标延迟和前进上限，保留 25001–28000，共 3000 次更新 | 2048 | 11 | Delay `model_28000.pt` |
| V2 StrongDR 地形续训，11 月 17–18 日 | 逐步增加电机和初始状态 DR、地形难度，28001–40000，共 12000 次更新 | 2048 | 11 | StrongDR `model_40000.pt` |
| V2 StrongDR 指令采样，11 月 19 日 | 从满强度 DR 开始，换速度指令采样器，40001–48000，共 8000 次更新 | 2048 | 11 | `command_mix/model_48000.pt` |

同期另有一条 **JointTracking V1 随机初始化对照**，用 2048 环境、seed 1 从零训练 21 动作 PPO，保存到 10K 后结束。V1 8K 在 1152 个配对固定工况中的高度平均误差为 60.4 mm，13 动作教师为 18.3 mm。V1 的上肢原始动作约 48.8% 落入硬截断区间，名义手端位置误差也高于教师。切换到 V2 时保存了 V1 10K，蒸馏使用 **13 动作教师 25K**。[V1 正式启动](../../outputs/roban_joint_tracking/scratch_20261112_174311/launch.json) · [V1 8K 复盘](../../outputs/roban_joint_tracking/review_8000.json) · [V1 交接](../../outputs/roban_joint_tracking_v2/distill_20261112_213726/handoff_from_v1.json)

## 2. 公共仿真、策略和 PPO 设置

| 策略 | Actor 输入 → 输出 | 双臂控制 | PPO 初始化 |
| --- | --- | --- | --- |
| 早期平地教师 | 67 → 13 | 由独立参考直接提供 PD 目标 | 随机初始化 |
| JointTracking V1 | 91 → 21 | 8 维策略残差叠加到独立参考 | 随机初始化 |
| JointTracking V2 | 91 → 21 | 8 维策略残差叠加到独立参考 | 蒸馏初始化 Actor，映射教师 Critic |

21 维联合动作从 JointTracking V1 开始。V2 延续同一输出维度，主要改动是用教师蒸馏初始化 Actor、扩大上肢残差的可调范围并改为平滑限幅，以及提高上肢跟踪奖励权重、收紧部分误差尺度。

- **仿真。** mjlab + MuJoCo-Warp，物理步长 5 ms，`decimation=4`，策略每 20 ms 运行一次，分别为 200 Hz 和 50 Hz。回合上限 20 s，基座倾角超过 60° 判为摔倒。StrongDR 阶段增加地形边缘超时。`NanGuard` 开启，训练记录使用本地 TensorBoard。
- **机器人。** Roban S22 共 21 个位置执行器，浮动根为胸部 `base_link`。教师 Actor 67 输入、13 输出，Critic 90 输入。13 个动作按腰、左腿 6、右腿 6 排列，位置目标为默认关节角加缩放后的策略动作。双臂 8 个关节由独立参考发生器直接提供 PD 目标。
- **V1/V2 控制接口。** Actor 91 输入、21 输出，Critic 114 输入。相较教师，Actor 多出 8 个上肢上一帧动作、8 个参考关节位置偏差、8 个参考关节速度。动作前 13 维仍生成腰腿位置目标，后 8 维给双臂残差。V1 用 `0.25 * clamp(a, -1, 1)`，V2 用 `0.75 * tanh(a)`，均在加到独立参考后裁剪至软关节限位。参考时钟独立推进，关节和关键点误差在胸部坐标系中计算。StrongDR 保持这套 I/O，地形高度图与随机化参数未加入策略输入。[模型与 PD 配置](../../src/assets/robots/roban/__init__.py) · [48K 接口合同](../../logs/rsl_rl/DUET_Roban_40K_Velocity_Ablation/2026-11-19_18-06-45_command_mix/joint_tracking_contract.json)
- **PPO。** Actor 与 Critic 各用 ELU MLP `512 → 256 → 128`，各自做观测归一化，Actor 使用高斯探索。每个环境每轮采样 24 个策略步，4096 环境为 98304 条 transition，2048 环境为 49152 条。每轮 5 个 epoch、4 个 mini-batch，`gamma=0.99`、`lambda=0.95`、PPO clip 0.2、value loss 系数 1、启用 value clip，最大梯度范数 1，Adam。左右镜像同时用于样本增强和镜像损失，镜像损失系数 1。
- **学习率与熵。** 教师和 V1 的初始 LR 为 `1e-3`，KL 自适应目标 0.01。教师 10K 续训的保存配置记 LR 为 `3.8443359375e-4`，仍使用 adaptive。教师和 V1 的熵系数保持 0.01 到 1500 轮，再经 1000 轮降到 0.004。V2 正式 PPO 至 48K 全程使用固定 LR `1e-4`，运行时熵系数 0.002。快照里的 `algorithm.entropy_coef: 0.01` 是配置初值，runner 用 `entropy_schedule` 覆盖它。[熵调度实现](../../src/tasks/duet/rl/runner.py)

### 位置执行器基准

下表是各阶段模型的名义 PD 值。StrongDR 随机化 Kp、Kd，力矩上限与动作缩放仍使用名义配置。腰腿动作缩放为 `0.25 * 力矩上限 / 名义 Kp`。

| 关节组 | Kp | Kd | 力矩上限 N·m |
| --- | ---: | ---: | ---: |
| 腰 | 40.1792 | 3.5579 | 80 |
| 双腿 1 | 90.1792 | 3.5579 | 150 |
| 双腿 2、4 | 150.0984 | 8.3088 | 150 |
| 双腿 3 | 40.1792 | 3.5579 | 70 |
| 双腿 5、6 | 34.2506 | 2.9072 | 74 |
| 双臂 1 | 14.2506 | 1.9072 | 14.1 |
| 双臂 2、3、4 | 14.2506 | 1.9072 | 37 |

## 3. 13 动作教师，0 到 25K

首段从随机策略启动 `Roban-S22-21Dof-Duet-Flat`，`resume=false`，4096 个平地环境，每 2000 标签保存。首段 `max_iterations=25001` 是计划，TensorBoard 实际记录为标签 0–10524。次日以已保存的 10K 做 resume bridge，第二段的 TensorBoard 覆盖 10001–25000。两段的环境、动作、reward 和 DR 课程配置一致，最终教师 checkpoint 的 `iter=25000`、`common_step_counter=600024`，哈希与 V2 蒸馏记录吻合。首段仍保留 YAML 与 TensorBoard，10K 桥接权重及早期启动脚本当前未保留，因而无法重新核对 10K 权重哈希或逐张量验证当时的恢复。[首段配置](../../logs/rsl_rl/2026-11-10_23-57-53-Locomotion-Initial-Roban_S22_21dof/params/agent.yaml) · [10K 续训配置](../../logs/rsl_rl/2026-11-11_09-12-07-Locomotion-Continue10000-Roban_S22_21dof/params/agent.yaml) · [教师 25K 权重](../../logs/rsl_rl/2026-11-11_09-12-07-Locomotion-Continue10000-Roban_S22_21dof/model_25000.pt)

### 平地课程

速度和高度命令各每 3–8 s 重采样。速度的非站立组为航向控制，heading 刚度 0.5，yaw 角速度按配置范围裁剪。下表使用教师 PPO 轮数表示，配置里每轮对应 24 个公共策略步。速度范围在后续节点各用 500 轮线性过渡，站立比例、行走高度下限与名义高度比例按节点切换，站立/蹲姿高度下限单独线性插值。

| 轮数 | vx 范围 m/s | vy 范围 m/s | yaw 范围 rad/s | 站立比例 / 名义高度比例 | 行走高度下限 m | 站蹲高度下限节点 m |
| ---: | --- | --- | --- | --- | ---: | ---: |
| 0 | −0.30～0.60 | ±0.20 | ±0.40 | 20% / 50% | 0.735 | 0.735 |
| 1500 | −0.50～1.00 | ±0.40 | ±0.80 | 25% / 40% | 0.735 | 0.735 |
| 3000 | — | — | — | 30% / 30% | 0.700 | 0.700 |
| 3500 | −0.75～1.00 | ±0.45 | ±0.90 | — | — | — |
| 5000 | ±1.00 | ±0.50 | ±1.00 | 30% / 20% | 0.675 | 0.600 |
| 6000 | — | — | — | — | — | 0.560 |
| 7000 | — | — | — | 30% / 10% | 0.650 | — |

名义高度和采样上限为 0.765 m。训练时使用胸部到较低脚底的高度，包含 5 mm 足底补偿。名义高度切片在站蹲和行走两种工况中固定该值，其余样本按对应高度区间采样，速度命令范数超过 0.1 时用行走目标。

双臂参考幅度和动态强度在 0、1500、3000、5000、7000 轮的比例为 0.15、0.15、0.50、0.75、1.00，节点间插值。低幅度臂参考环境的比例在相同节点由 50% 经 40%、30%、20% 降至 10%，该组课程比例上限为 0.10。每次换目标时，左右臂各有 20% 概率将当前参考姿态设为目标。满强度参考发生器的速度上限采样区间为 `[0.3,3.5] rad/s`，加速度上限为 `[1,20] rad/s²`，停顿概率 50%、时长 0.2–2.5 s。双臂各关节目标由任务按工作空间采样，1 号关节范围 `[−1.6,0.8]` rad，2 号关节左 `[−0.2,1.3]`、右 `[−1.3,0.2]` rad，3 号 `[−1,1]` rad，4 号 `[−1.8,−0.05]` rad，并受模型软限位约束。推扰幅值另外按 0、1000、3000、5000 轮的 0.10、0.30、0.65、1.00 倍线性放大。上述配置在教师 10K 续训前已达到成熟分布。[平地环境快照](../../logs/rsl_rl/2026-11-10_23-57-53-Locomotion-Initial-Roban_S22_21dof/params/env.yaml) · [课程实现](../../src/tasks/common/mdp/curriculums.py)

## 4. 教师蒸馏和 V2 平地 PPO，0 到 25K

### 蒸馏初始化

使用教师 25K，哈希 `bbdb93f9db2cb0967c533ce9dccfc4f0499fa75079c8e3b071ef813a28dd9483`。学生在 V2 平地环境中采样，按教师所需的 67 维观测取出对应字段，用冻结教师对当前状态标注前 13 个动作。上肢残差置零，双臂由原参考驱动。环境有 reward 配置，蒸馏更新的目标是前 13 个动作的均方误差。

- 2048 环境、seed 11，每次更新采样 8 步，共 2500 次。Adam LR `1e-3`，每批 4 个 epoch，样本随机打散后分 4 批。
- 前约 500 次由教师控制腰腿，随后约 1500 次把学生接管概率由 0 线性升至 1，最后约 500 次由学生控制并继续用教师对访问状态标注。保存时上肢残差输出头均值为零，前 13 维的探索标准差从教师继承，后 8 维初始化为 0.15。
- 完成记录显示末段采样动作 MSE 为 0.00230。通过固定工况和随机扰动的闭环验证后进入 PPO。[蒸馏入口](../../scripts/roban_joint_tracking_distill.py) · [蒸馏结果](../../outputs/roban_joint_tracking_v2/distill_20261112_213726/result.json) · [闭环验证](../../outputs/roban_joint_tracking_v2/bootstrap_20261112_215718/bootstrap_validation.json)

### V2 平地联合训练，0 到 4K

任务为 `Roban-S22-JointTracking-V2-Flat`。Actor 加载蒸馏权重与归一化。Critic 将教师的 90 维旧输入按语义映射到 114 维，新增输入列起始为零，输出层 bias 加 5，适应新增上肢奖励。PPO 的 Adam 重新初始化，标签和课程计数从 0 开始。

训练从成熟平地分布起步。速度范围 `vx ±1.0 m/s`、`vy ±0.5 m/s`、`yaw ±1.0 rad/s`，30% 站立，10% 固定名义高度 0.765 m，站蹲下限 0.56 m、行走下限 0.65 m。臂参考和推扰从满强度运行，手部负载加入 25% 无额外配重组。新的 0.75 rad 残差与上肢跟踪权重见第 7 节。原运行保存间隔为 2000，计划到 25K，后在高度跟踪复查后切换到已保存的 4K。启动记录之后的最后日志标签为 4471，其中 471 次更新未进入后续 checkpoint。[正式启动](../../outputs/roban_joint_tracking_v2/formal_20261112_220724/supervisor.json) · [4K 交接](../../outputs/roban_joint_tracking_v2/height_precision_20261113_000025/handoff.json)

### 高度精度续训，4K 到 25K

从保存的 `model_4000.pt` 恢复 Actor、Critic、两个观测归一化、Adam 及公共步计数 96024。私有 bridge 只把已完成标签 4000 改为下一更新标签 4001，新增 21000 次。原始高度奖励为 `2 * exp(-4 * abs(height_error))`，高度精度续训把指数系数从 4 线性增加到 12.5，计数区间 `96024–120024`，即约 1000 轮，随后固定。等效长度尺度由 0.25 m 降到 0.08 m，权重上限仍为 2。速度、高度目标采样和扰动分布沿用。

阶段末 `iter=25000`、`common_step_counter=600024`。正式评估的 1152 个名义与 1024 个原重载随机试验中均无首次摔倒。高度平均误差为 3.0 mm 和 4.5 mm。此处的文件仍是平地、无电机目标延迟的 21 动作策略。[恢复与高度课程](../../outputs/roban_joint_tracking_v2/height_precision_20261113_000025/resume.json) · [25K 报告](../../outputs/roban_joint_tracking_v2/final_model25000/report.json)

## 5. 25K 到 40K 的两次续训

### 25K 到 28K，平地电机目标延迟

任务 `Roban-S22-JointTracking-V2-Delay-Flat`。从 V2 HeightPrecision 25K 恢复学习状态，续训从标签 25001 开始，保存间隔 1000。每个 episode reset 独立为每个环境均匀抽取整数 0–4 个**物理步**，该环境全身 21 关节共用，并在整个回合保持。五档为 0、5、10、15、20 ms。缓冲的是送给 PD 的最终位置目标，关节反馈保持当前，观测 YAML 的 delay lag 仍为零。缓冲以真实物理步推进，reset 引起的额外写入不推进其他环境的延迟线。

命令的正向 vx 上限从 1.0 提到 1.1 m/s，其他速度范围、平地基础 DR、reward 权重与输入输出保持原设定。高度指数系数固定 12.5，成熟分布继续生效。启动时计划 15000 次更新到 40K，实际在日志标签 28463 暂停后转入 StrongDR。下一段加载的保存点是 28K，公共步计数 672024，后续未保存的 463 轮没有进入基准。[Delay 说明](roban_v2_delay_resume_20261117.md) · [暂停记录](../../outputs/roban_joint_tracking_delay/resume25000_20261117_144043/pause.json)

### 28K 到 40K，StrongDR 与盲走地形

任务 `Roban-S22-JointTracking-V2-StrongDR-Terrain`。恢复 Delay 28K 的学习状态，更新标签 28001–40000，保存间隔 1000。增加电机增益、转子等效惯量、复位状态与地形随机化。保持 Delay 的位置目标时延、速度和高度配置、基础 DR 与完整 reward。电机和复位参数在 reset 时生效。

| 新增 PPO 更新数 | 新增参数 DR 强度 s | 地形等级上限 |
| ---: | ---: | ---: |
| 0 | 0 | 0 |
| 500 | 0.25 | 0 |
| 2000 | 0.50 | 2 |
| 5000 | 1.00 | 5 |
| 8000 | 1.00 | 9 |
| 12000（40K 完成） | 1.00 | 9 |

课程起点为公共步计数 672024，平均每次 PPO 更新推进 24 步。两个课程分开线性插值，地形上限取整数，每次重置在 0 到上限间均匀采样等级。最后约 4000 次更新覆盖完整等级分布。40K 权重的公共步计数为 960024。[StrongDR 完成记录](../../outputs/roban_joint_tracking_strong_dr/resume28000_20261117_201256/completed.json) · [当时源码归档](../../outputs/roban_joint_tracking_strong_dr/resume28000_20261117_201256/source.tar.gz)

**新增电机和初始状态 DR**

- Kp、Kd 各自按环境和关节乘 `U(1−0.2s, 1+0.2s)`，满强度为 `[0.8,1.2]` 倍。
- Armature 基础值从 0.003 随 s 插值到逐关节 AMP 参考值，再乘 `U(1−0.5s, 1+0.5s)`，按绝对值写入。满强度的参考值为腰 0.03178707，腿 1/2/4 为 0.0493，腿 3 为 0.03178707，腿 5/6 为 0.036，臂 1 为 0.015，臂 2/3/4 为 0.018。
- 出生点相对地块中心 x/y 各 ±0.7 m，yaw ±3.14 rad，这两项从 StrongDR 起点覆盖全范围。roll/pitch 扰动为 ±0.1s rad，根线速度三轴与角速度三轴的扰动各为 ±0.3s m/s 和 ±0.3s rad/s。
- 默认关节角乘 `U(1−0.5s, 1+0.5s)`，裁剪到 0.9 软限位，关节速度按默认零值初始化。基础 DR 继续开启，包括脚底摩擦、编码器偏置、载荷、质心和推扰。

**地形配置**

地形生成 seed 11，10 行难度 × 8 列类型，每块 12 m × 12 m，中央 2.4 m 平台出生。类型分配为平地 25%、粗糙粗/细各 12.5%、上/下坡各 12.5%、网格 25%。类型分配固定，回合间重采样等级，0 级各类均平坦。L9 粗糙两档采样间距 0.4/0.2 m，高度 ±0.04 m，坡度最大 0.30（约 16.7°），网格单元 0.75 m、高度 ±0.05 m。靠近地块边缘 1 m 时按超时截断。接触约束容量 `njmax` 从平地的 300 增至 512。[StrongDR 配置](../../src/tasks/duet/config/roban/joint_tracking_strong_dr.py) · [专题说明](roban_strong_dr_resume_20261117.md)

## 6. 40K 到 48K，选定的 command_mix 组

40K 的闭环评估发现平移命令普遍欠速，特别是横移和组合命令。三组都从同一个 StrongDR 40K 恢复学习状态，各训练 8000 次，2048 环境、seed 11，每 1000 标签保存。`control` 继续原配置，`split` 将平面速度追踪与垂直速度惩罚拆开，**`command_mix` 保留原耦合速度 reward，只换速度命令采样器**，最后选为基准。[40K 闭环评估](../../outputs/roban_onnx_evaluation_20261119/report.md) · [48K 锁定的续训入口](../../logs/rsl_rl/DUET_Roban_40K_Velocity_Ablation/2026-11-19_18-06-45_command_mix/roban_joint_tracking_velocity_ablation.py)

| 速度模式 | 全部样本的设计比例 | 采样语义 |
| --- | ---: | --- |
| 站立 | 30% | 三轴速度为 0 |
| 原航向分布 | 35% | 沿用原来的 vx、vy 和 heading 控制 |
| 纯前后走 | 10.5% | 只有 vx，最低幅值 0.20 m/s |
| 纯横移 | 10.5% | 只有 vy，最低幅值 0.16 m/s |
| 斜走 | 7% | vx 和 vy 同时采样，yaw 为 0 |
| 边走边转 | 7% | vx 和恒定 yaw 角速度同时采样，vy 为 0，yaw 最低幅值 0.20 rad/s |

显式移动模式会关闭 heading 控制，正负方向各半。幅值由均匀随机量的 0.65 次幂映射到各方向的上下限，略偏向较大速度。整体命令上限仍是 `vx [−1.0,+1.1]`、`vy ±0.5`、`yaw ±1.0`，仍是 3–8 s 重采样。显式模式没有单独的低速纯原地转向。48K 运行 YAML 保留了 twist 的范围，但仅凭 YAML 看不出使用了自定义采样类，需同时对照保留的采样源码和首次采样记录。[采样器](../../logs/rsl_rl/DUET_Roban_40K_Velocity_Ablation/2026-11-19_18-06-45_command_mix/velocity_command_mix.py) · [首次采样计数](../../logs/rsl_rl/DUET_Roban_40K_Velocity_Ablation/2026-11-19_18-06-45_command_mix/first_command_mix.json)

加载 40K 后的第一次有效 reset 已验证 `strength=1.0`、地形上限 9、时延覆盖 0–4 步，Kp/Kd 和 armature 采样贴近全范围边界。延续到 `iter=48000` 后公共计数为 1152024。三组的同种子 CPU MuJoCo 闭环对照每组 2994 回合。指令采样组在名义平地上的平面速度平均误差为 0.1057 m/s，原配置续训组为 0.1102 m/s。组合 DR 平地两组近似持平，分别为 0.1304 和 0.1303 m/s。选定依据是倒走、横移及困难地形的综合表现，低速与高难地形仍有限制。[首次有效 reset](../../logs/rsl_rl/DUET_Roban_40K_Velocity_Ablation/2026-11-19_18-06-45_command_mix/first_reset.json) · [完成记录](../../logs/rsl_rl/DUET_Roban_40K_Velocity_Ablation/2026-11-19_18-06-45_command_mix/completed.json) · [基准评测摘要](roban_s22_training.md#当前-roban-后训练基准)

## 7. Reward 设置

所有阶段的 `scale_rewards_by_dt=true`，表中列的是配置权重，实际每步贡献乘策略步长 0.02 s。教师阶段只有基础项，V1 和 V2 增加上肢项。V2 4K 后提高高度精度，25K 到最终 `command_mix` 保持该成熟配置。

| 基础项 | 权重 | 主要设置 |
| --- | ---: | --- |
| `track_linear_velocity` | +1.5 | 机体系 `exp(−((vx−cmd_x)² + (vy−cmd_y)² + 2 vz²)/0.5²)` |
| `track_angular_velocity` | +1.75 | yaw 误差与 0.05 倍 roll/pitch 角速度平方合计，指数核 std `√0.5` |
| `track_base_height` | +2.0 | 胸部到低脚底。指数系数教师、V1、早期 V2 为 4，V2 4K 后逐步到 12.5 |
| `pose` | +1.0 | 腰腿姿态约束，静站、走、跑采用不同标准差，低姿目标下向下蹲姿态容差插值 |
| `body_orientation_l2` / `body_ang_vel` | −2.5 / −0.05 | 胸部倾斜与角速度，姿态惩罚在低于 0.57 m 的高度目标下乘 0.30，到 0.70 m 恢复全强度 |
| `idle_base_motion` / `idle_position_anchor` | −1.0 / −5.0 | 命令范数阈值 0.1，静止姿态锚定的 xy/yaw 死区 0.025 m / 0.02 rad |
| `com_support` / `idle_feet_still` | −1.0 / −0.25 | 支撑域约束与静止时足部稳定 |
| `feet_distance` | −0.75 | 横向脚距 0.20–0.35 m |
| `foot_gait` / `feet_air_time` | +0.5 / +0.05 | 相位周期 0.6 s、两脚偏置 0/0.5，空中时间阈值 0.4 s |
| `foot_clearance` / `foot_slip` | −1.0 / −0.25 | 摆脚高度目标 0.10 m，脚滑惩罚保持激活 |
| `is_terminated` / `self_collisions` / `joint_pos_limits` | −200 / −0.25 / −10 | 终止、自碰撞（50 N 阈值）、软关节限位 |
| `action_rate_l2` / `action_smoothness_l2` | −0.10 / −0.02 | 一阶、二阶动作差。V1/V2 中这两项只作用在腰腿 13 维 |
| `joint_vel_l2` / `joint_acc_l2` | −1e−4 / −2.5e−7 | 关节速度和加速度正则 |

上肢六个跟踪项均使用 `exp(−error/σ)`。关节误差是双臂 8 个关节的平均绝对差，笛卡尔项使用胸部坐标系下左右臂各 3 个关键点的误差。姿态使用旋转角距离。

| 上肢项 | V1 权重 / σ | V2 至 48K 权重 / σ |
| --- | --- | --- |
| 关节位置 `upper_q` | 0.2667 / 0.50 rad | 0.60 / 0.15 rad |
| 关节速度 `upper_dq` | 0.1333 / 3.0 rad/s | 0.30 / 3.0 rad/s |
| 关键点位置 `upper_pos` | 0.5333 / 0.30 m | 1.20 / 0.05 m |
| 关键点旋转 `upper_rot` | 0.5333 / 0.40 rad | 1.20 / 0.20 rad |
| 关键点线速度 `upper_vel` | 0.2667 / 1.0 m/s | 0.60 / 1.0 m/s |
| 关键点角速度 `upper_angvel` | 0.2667 / 3.0 rad/s | 0.60 / 3.0 rad/s |
| 跟踪权重合计 | 2.0 | 4.5 |
| 上肢一阶／二阶动作差 | −0.05 / −0.01，作用于原始动作 | −0.10 / −0.02，作用于 `tanh(a)` |

三项基础跟踪权重合计 5.25。上肢加权总量由 2.0 加至 4.5，同时收紧关节位置、关键点位置及旋转的误差尺度。V2 后续阶段通过修改高度指数系数提高高度精度，最终选中的 48K 仍使用原平面/垂直耦合速度奖励。[共享奖励实现](../../src/tasks/common/mdp/rewards.py) · [V1 上肢奖励](../../src/tasks/duet/config/roban/joint_tracking.py) · [V2 上肢奖励](../../src/tasks/duet/config/roban/joint_tracking_v2.py) · [48K 运行配置](../../logs/rsl_rl/DUET_Roban_40K_Velocity_Ablation/2026-11-19_18-06-45_command_mix/params/env.yaml)

## 8. 基础 DR 与观测扰动

以下为教师平地环境已有的基础配置。V1 延用。V2 起把手部负载改成含空载切片，成熟推扰自 V2 蒸馏和正式 PPO 开始就按 1.0 倍运行。StrongDR 的强度 s 只控制第 5 节新增项。

| 项目 | 触发 | 取值及沿用方式 |
| --- | --- | --- |
| 脚底接触摩擦 | startup | 绝对值 `[0.3,1.6]`，两脚接触几何体共享采样 |
| 编码器位置偏置 | startup | ±0.015 rad |
| 胸部质心偏移 | startup | x/y/z 各 ±0.10、±0.06、±0.05 m |
| 左右手 handball 质心偏移 | startup | 三轴各 ±0.05 m |
| 胸部附加质量 | reset | 加 `[−0.5,+2.0]` kg |
| 每手附加质量 | reset | 教师/V1 为 `[0.25,1.75]` kg。V2 至 48K 每次 reset 以 25% 概率双手均保持名义质量，其余每手独立加 `[0,1.75]` kg |
| 根位姿、速度与关节状态 | reset | 平地阶段出生 x/y 各 ±0.50 m、yaw ±3.14 rad，根速度和关节状态沿默认值。StrongDR 后使用第 5 节的复位范围 |
| 速度型推扰 | interval | 每 3–5 s 对根速度施加扰动。满强度 x/y/z 为 ±0.7/±0.7/±0.3 m/s，roll/pitch/yaw 为 ±0.4/±0.4/±0.6 rad/s。推扰后重置站立锚点。早期教师/V1 走幅值课程 |
| Actor 观测噪声 | 每次观测 | IMU 角速度 ±0.20 rad/s、投影重力 ±0.05、关节角 ±0.01 rad、关节速度 ±1.5 rad/s，均匀加性噪声 |

## 9. 续训计数与交接证据

`common_step_counter` 是每个环境同步前进的策略步计数。它每次 PPO 更新增加 24，用于命令、推扰、高度及 StrongDR 课程。V2 标签从 0 起，保存的标签 `N` 表示第 `N+1` 次更新已完成。V2 后续段恢复 Adam、网络及归一化、公共计数，在下一标签更新。模拟器状态与随机数流重新初始化。4K、25K、28K 的续训用私有 bridge 调整标签，40K→48K 在 runner 加载后把下一标签设为 40001。各段源 checkpoint 保持可单独核验。

| 交接点 | 含义 | 公共策略步计数 | checkpoint SHA-256 |
| --- | --- | ---: | --- |
| [教师 25K](../../logs/rsl_rl/2026-11-11_09-12-07-Locomotion-Continue10000-Roban_S22_21dof/model_25000.pt) | 蒸馏用 13 动作策略 | 600024 | `bbdb93f9db2cb0967c533ce9dccfc4f0499fa75079c8e3b071ef813a28dd9483` |
| V2 4K | 初始平地 PPO，转高度精度 | 96024 | `28b975e93e645ee9e6652e8dbfa174a171470b8e513170ed8f4deb8581ff17f6` |
| [V2 25K](../../logs/rsl_rl/2026-11-13_00-00-38-JointTracking-V2-HeightPrecision-Roban_S22_21dof/model_25000.pt) | 高度奖励课程结束后的平地策略 | 600024 | `9e13a15b55b4f1d767554decf6ab49525356a0b5f345b2df6b2322cc507be811` |
| [Delay 28K](../../logs/rsl_rl/2026-11-17_14-40-56-JointTracking-V2-Delay0to20ms-Vx1p1-Roban_S22_21dof/model_28000.pt) | 平地时延后训练交接点 | 672024 | `a86edcc3684f174fd87bbff666b446ea0a232586f0eb035aa5f5f35d7a3aa087` |
| [StrongDR 40K](../../logs/rsl_rl/2026-11-17_20-13-09-JointTracking-V2-StrongDR-Terrain-Roban_S22_21dof/model_40000.pt) | 强化随机化完成，48K 三组共用起点 | 960024 | `6fcd49aec7f20e4778386f80814e085aa829134c23852ddb17f36a921d627946` |
| command_mix 48K | 当前选定基准 | 1152024 | `22d7536f1aaca126b91a21d12b55f2a977af85c5b1cb1c3bb27db26618a51d13` |

教师 25K、V2 25K、28K、40K、48K 的哈希、计数和网络维数从现存 checkpoint 复核。V2 4K 的数值来自原始交接记录，现存快照未保留该中间权重。记录中的旧运行名和目前整理后的目录名有差异，上表用权重哈希与阶段合同识别。选择训练输入时应核对阶段和哈希，两个 25K 分别是蒸馏教师和 Delay 的全身 PPO 起点。

复核入口按阶段依次是 `scripts/train.py`、`scripts/roban_joint_tracking_distill.py`、`scripts/train.py` 的 V2 初始化、`scripts/roban_joint_tracking_height_resume.py`、`scripts/roban_joint_tracking_delay_resume.py`、`scripts/roban_joint_tracking_strong_dr_resume.py` 和 `scripts/roban_joint_tracking_velocity_ablation.py command_mix`。当前 V2 配置已整合了 4K 开始的高度课程。要对照历史手动交接，使用当时归档的源码与运行 YAML，并读取续训记录里的具体源权重和更新范围。[V2 正式训练源码归档](../../outputs/roban_joint_tracking_v2/formal_20261112_220724/source.tar.gz) · [高度续训配置](../../logs/rsl_rl/2026-11-13_00-00-38-JointTracking-V2-HeightPrecision-Roban_S22_21dof/params/agent.yaml) · [48K 启动记录](../../logs/rsl_rl/DUET_Roban_40K_Velocity_Ablation/2026-11-19_18-06-45_command_mix/launch.json)
