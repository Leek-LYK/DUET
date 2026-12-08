# Roban 强化 DR 后训练（2026-11-17）

任务：`Roban-S22-JointTracking-V2-StrongDR-Terrain`。
物理 GPU 7，2048 环境，seed 11。用户确认新增 12000 次 PPO 更新，编号
28001–40000，每 1000 轮保存一次，完成时再保存。训练源为：

```text
logs/rsl_rl/2026-11-17_14-40-56-JointTracking-V2-Delay0to20ms-Vx1p1-Roban_S22_21dof/model_28000.pt
SHA-256: a86edcc3684f174fd87bbff666b446ea0a232586f0eb035aa5f5f35d7a3aa087
```

Actor、Critic、观测归一化与 Adam 状态完整恢复；环境和 RNG 重新初始化。
源文件不修改。私有 bridge 仅将最后完成标签 28000 改为下一更新标签 28001。
恢复的 `common_step_counter=672024`，预期最终为 `960024`。
原来暂停在 28463 轮的进程已在新配置验证通过后结束；这 463 次尚未保存的更新
不转入本实验，交接记录保存在新运行的 `handoff.json`。

## 课程

课程读取 checkpoint 内的 common_step_counter，按本次新增更新数计算；恢复训练
不会从头开始课程。参数仅在 episode reset 时重采样、更新，不在 episode 中途
突然修改电机或搬动地形。

| 新增更新数 | 全局标签约 | 参数 DR 强度 | 地形最高等级 |
|---:|---:|---:|---:|
| 0 | 28001 | 0 | 0，全平地 |
| 500 | 28501 | 0.25 | 0，全平地 |
| 2000 | 30001 | 0.5 | 2 |
| 5000 | 33001 | 1.0 | 5 |
| 8000 | 36001 | 1.0 | 9，完整地形分布 |
| 12000 | 40000完成 | 1.0 | 9 |

参数强度在节点间线性插值；地形等级上限在节点间插值后取整，每次 reset 在
0 到当前上限内均匀采样。25% 环境固定为平地类型，其余覆盖粗糙、坡面和网格。
末尾约 4000 轮在完整分布训练。

## 电机与初始状态

- Kp 和 Kd 独立、逐环境逐关节采样；范围由 `1±0.2*strength` 扩展，最终为
  默认 DUET gains 的 `[0.8,1.2]`。
- Armature 基础值从旧模型的 0.003 逐渐过渡到本机 LejuLab RobanS17 AMP
  的逐关节基础值；随机范围由 `1±0.5*strength` 扩展，最终为基础值的
  `[0.5,1.5]`。使用绝对值赋值，反复 reset 不会累计缩放。
- 最终 roll/pitch 初始扰动 `±0.1 rad`；根部三轴线速度和三轴角速度分别为
  `±0.3 m/s` 与 `±0.3 rad/s`。x/y 出生偏移 `±0.7m`，yaw `±3.14rad`。
- 关节初始姿态乘 `[0.5,1.5]`，再限制在软关节限位内；初始关节速度仍为0。
- 上述新状态扰动同样按 strength 扩展。原有手部负载、CoM、躯干负载、编码器
  偏置、摩擦与推扰继续沿用。

| 关节 | AMP armature 基础值 |
|---|---:|
| waist | 0.03178707 |
| 左右 leg 1、2、4 | 0.0493 |
| 左右 leg 3 | 0.03178707 |
| 左右 leg 5、6 | 0.036 |
| 左右 arm 1 | 0.015 |
| 左右 arm 2、3、4 | 0.018 |

AMP 基础值与初始状态范围来源为 `lejulab_train` 仓库中的
`source/leju_robot/leju_robot/assets/leju.py`
及其 velocity_amp 的 `velocity_amp_env_cfg.py`。本实验将参数改为 reset 触发以实现
课程，而 AMP 对 gain/armature 默认使用 startup 触发。

## 地形

80 个 12m×12m 地块，10 行难度、8 列类型；地形 seed 固定11。每个 episode
出生于中央 2.4m 宽的平坦区。第0行所有类型严格为平地，难度随行增加。

- 粗糙：两种空间尺度，最终高度范围 `[-0.04,0.04]m`。
- 坡面：正、反方向的中心平台坡面，最终梯度0.3（约16.7度）。
- 网格：0.75m 网格单元，最终单元高度范围 `[-0.05,0.05]m`，使用 heightfield
  表示以控制几何体数量。边缘网格通过 heightfield 三角形插值。
- 保留25%平地。距离当前地块边缘1m时按 timeout 截断并重置，防止跨入未开放难度。

这些上限是本次 Roban 盲走后训练的设定，没有复制 AMP 最剧烈的20cm粗糙地形
或15cm网格。网络不增加地形扫描输入，Actor/Critic 仍为91/114维。

地形初始化实测需要320条约束，超过旧平地配置的300；新任务使用 `njmax=512`。
物理 dt=0.005s、decimation=4、数值保护保持启用。

## 保留的策略合同与验证

网络、reward、动作和命令配置与旧 delay 任务逐项相等。仍为21动作，双臂使用
`clip(q_ref + 0.75*tanh(action), joint_limits)`，前进上限1.1m/s，0–4物理步
目标时延。学习率1e-4固定，熵系数0.002；使用本地 TensorBoard，W&B禁用。

GPU7 的64环境验证通过：五个课程端点的实际 Kp/Kd、armature、关节姿态缩放与
地形等级符合设定；部分环境重置不改变其他环境参数；完整学习状态恢复逐项
tensor相等；初始化与最终分布共4次PPO更新均有限。验证不代表地形跟踪性能
或真机鲁棒性已经达标。

## 运行记录

```text
logs/rsl_rl/2026-11-17_20-13-09-JointTracking-V2-StrongDR-Terrain-Roban_S22_21dof/
outputs/roban_joint_tracking_strong_dr/resume28000_20261117_201256/
outputs/roban_joint_tracking_strong_dr/validation/validation.json
outputs/roban_joint_tracking_strong_dr/active_run.json
```

新运行保存了源码归档、实际 env/agent YAML、resume记录和stdout。
TensorBoard 仅监听服务器本地6010端口：

```bash
ssh -N -L 6010:127.0.0.1:6010 liyinkun@172.16.40.32
```

然后打开 <http://127.0.0.1:6010>，或使用VS Code端口转发。
