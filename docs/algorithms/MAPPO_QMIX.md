# MAPPO 与 QMIX 实验结果

本页记录 `mappo_ff` 与 `qmix` 的训练、评估和性能优化。2026-12-01 的实测支持在 QMIX 六人 Spread 与 Tag 中增加每回合的学习更新次数。MAPPO 保留原 rollout 长度，并复用同一 rollout 内的 critic 预测。LBF 和 RWARE 已完成接入，本轮调整后的策略还没有提高采集率或评估交付量。

## 场景与对比协议

| 场景 | 条件 | MAPPO 配置 | QMIX 配置 |
|---|---|---|---|
| Spread 三人正式基准 | 3 人、3 目标，单回合 50 步，`local_ratio=0.5` | [spread.yaml](../../configs/algorithms/mappo/spread.yaml) | [spread.yaml](../../configs/algorithms/qmix/spread.yaml) |
| Spread 六人 | 6 人、6 目标，单回合 50 步，`local_ratio=0.5` | [spread6.yaml](../../configs/algorithms/mappo/spread6.yaml) | [spread6.yaml](../../configs/algorithms/qmix/spread6.yaml) |
| Tag | 3 名追捕者、1 名逃避者、2 个障碍，单回合 50 步 | [tag.yaml](../../configs/algorithms/mappo/tag.yaml) | [tag.yaml](../../configs/algorithms/qmix/tag.yaml) |
| LBF | `Foraging-8x8-2p-1f-coop-v3`，`sight=8`，单回合最多 50 步 | [lbf.yaml](../../configs/algorithms/mappo/lbf.yaml) | [lbf.yaml](../../configs/algorithms/qmix/lbf.yaml) |
| RWARE | `rware-tiny-2ag-v2`，`sensor_range=1`，个体环境奖励，单回合最多 500 步 | [rware.yaml](../../configs/algorithms/mappo/rware.yaml) | [rware.yaml](../../configs/algorithms/qmix/rware.yaml) |

配对实验包含两种算法、后四个场景、前后两个版本和三个训练种子（`0`、`1`、`2`），共 **48 次 CPU 训练**。每次训练 **12,000 个联合交互步**，每个检查点评估 32 回合，测试种子为 `10000–10031`。一个联合步指全部智能体提交动作后调用一次环境 `step`。同一算法、场景和种子配对时只改表中的训练参数，其余配置和 `benchmark_id` 一致。表中均值先按回合汇总，再对三个独立训练种子等权平均。

Spread 的 YAML 正式预算为每种子 **500,000 步**，下表是 12,000 步的改动筛选结果。三人 Spread 和局部视野 LBF（`sight=2`）保留独立配置，本轮配对数据覆盖六人 Spread 与完整视野 LBF。环境奖励、测试指标和比较条件见 [实验协议](../experiments/README.md)。

## 策略效果的单因素对比

Spread 的最终覆盖率越高越好，最终最近目标距离和每步碰撞对数越低越好。Tag 的逃避回报越高越好，捕获成功率和逃避方越界步占比越低越好。Tag 训练中两方都更新。MAPPO 使用各自的环境奖励，QMIX 为追捕者和逃避者分别维护学习器和回放，按阵营聚合奖励。以下 Tag 前后对比均固定**规则追捕方**，只评估学习到的逃避方。

| 算法与场景 | 单一参数 前 → 后 | 策略指标 前 → 后 | 采用结果与理由 |
|---|---|---|---|
| MAPPO · 六人 Spread | `rollout_steps` 256 → 128 | 覆盖率 2.78% → 1.74%，目标距离 0.526 → 0.805，碰撞对/步 0.497 → 0.502 | 用 256。缩短 rollout 会更频繁地更新策略，本轮三个种子的最终目标距离均增加。 |
| MAPPO · Tag | `rollout_steps` 256 → 128 | 逃避回报 −91.19 → −319.15，被捕率 95.83% → 42.71%，越界步占比 18.25% → 68.79% | 用 256。虽然被捕更少，逃避者更多时间在边界外，三个种子的回报均下降。 |
| MAPPO · LBF | `rollout_steps` 256 → 128 | 采集率 0% → 0%，成功率 0% → 0%，平均个体回报 0 → 0 | 用 256。缩短 rollout 的评估指标均持平。 |
| MAPPO · RWARE | `rollout_steps` 500 → 250 | 每百步交付量 0 → 0，回合交付量 0 → 0，平均个体回报 0 → 0 | 用 500。更频繁更新没有提高评估交付量。 |
| QMIX · 六人 Spread | `updates_per_episode` 1 → 2 | 覆盖率 0.52% → 1.04%，目标距离 2.153 → 1.155，碰撞对/步 0.194 → 0.262 | 用 2。相同交互预算下多做一次回放更新，三个种子的目标距离均改善，平均距离下降 46.38%。碰撞增加，覆盖率的绝对提升为 0.52 个百分点。 |
| QMIX · Tag | `updates_per_episode` 1 → 2 | 逃避回报 −203.05 → −161.11，被捕率 81.25% → 86.46%，越界步占比 49.29% → 41.71% | 用 2。三个种子的逃避回报均改善，平均增加 41.94，越界减少 7.58 个百分点。被捕率增加 5.21 个百分点。 |
| QMIX · LBF | `updates_per_episode` 1 → 2 | 采集率 0% → 0%，成功率 0% → 0%，平均个体回报 0 → 0 | 用 1。增加回放更新没有改善评估采集。 |
| QMIX · RWARE | `updates_per_episode` 4 → 8 | 每百步交付量 0 → 0，回合交付量 0 → 0，平均个体回报 0 → 0 | 用 4。训练中出现正回报的回合略多，但评估仍无交付。 |

增加 QMIX 的 `updates_per_episode` 会在相同交互预算下增加梯度更新，也会更早到达按学习器更新数计算的目标网络同步点。这两个变化都来自同一配置项，实验测到的是它们的合并作用。墙钟时间在并行作业中采集，计算资源争用使其适合作为运行记录，稳定耗时应单独计时。

| 任务 | 算法 | 正训练回报回合数 前 → 后 |
|---|---|---:|
| LBF | MAPPO | 1/720 → 0/720 |
| LBF | QMIX | 1/720 → 1/720 |
| RWARE | MAPPO | 2/72 → 0/72 |
| RWARE | QMIX | 2/72 → 4/72 |

这里按回合内个体回报之和大于零计数，分母是三个训练种子的完成回合总数。成功反馈稀少可以解释额外更新为什么可能无效，采集和交付是否改善仍以同条件评估为准。若继续测试，可优先比较探索策略如何增加正回报样本，再单独调整更新次数。

## Tag 对照逃避策略

对每个种子的检查点，固定其中的**已训练追捕者**，用相同的 32 个测试种子依次评估训练、随机和规则逃避策略。采用当前默认参数对应的检查点，即 MAPPO `rollout_steps=256` 和 QMIX `updates_per_episode=2`。这个实验的追捕方与上表的规则追捕方不同。MAPPO 和 QMIX 两行组的追捕策略也不同，适合在各组内比较三种逃避者。

| 固定追捕者 | 逃避者 | 平均逃避回报 ↑ | 被捕率 ↓ | 越界步占比 ↓ |
|---|---|---:|---:|---:|
| MAPPO | 训练策略 | −33.56 | 52.08% | 14.04% |
| MAPPO | 随机策略 | −56.26 | 33.33% | 32.44% |
| MAPPO | 规则策略 | −25.50 | 17.71% | 29.98% |
| QMIX | 训练策略 | −143.35 | 20.83% | 47.31% |
| QMIX | 随机策略 | −51.90 | 19.79% | 32.29% |
| QMIX | 规则策略 | −21.88 | 11.46% | 27.21% |

在 MAPPO 组内，学习的逃避者比随机策略回报高、越界少，被捕率却更高。在 QMIX 组内，学习的逃避者比两种对照越界更多、回报更低。两组里规则逃避者的回报最高、被捕率最低，后续可以它作为明确的超越目标。

## MAPPO 采样阶段 critic 复用

一次环境交互后算出的下一状态价值，可以作为同一 rollout 内下一步的当前价值。遇到回合结束、重新采样或参数更新就重新计算。该改动减少采样阶段重复前向，训练目标和采样预算使用原有定义。

| 场景 | critic 前向数 前 → 后 | 调用数降幅 | 单次总训练耗时 前 → 后（秒） |
|---|---:|---:|---:|
| 六人 Spread | 2,048 → 1,048 | 48.83% | 13.68 → 6.15 |
| Tag | 2,048 → 1,048 | 48.83% | 4.38 → 4.18 |
| LBF | 2,048 → 1,048 | 48.83% | 2.52 → 2.03 |
| RWARE | 2,048 → 1,027 | 49.85% | 2.33 → 1.97 |

四个场景分别在 CPU 上以种子 11 跑 1,024 联合步。逐项检查了模型权重、归一化状态、训练回报和更新日志，前后完全一致。调用次数是直接验证的收益。耗时是单次观测，包含初始化和其他训练开销，不能用 48.83% 的调用数降幅推算整个训练的加速幅度。实现和场景验证见 [MAPPO 训练循环](../../src/teamwork/algorithms/mappo/trainer.py) 和 [场景测试](../../tests/algorithms/test_mappo_scenarios.py)。

## MAPPO 局部观测校验复用

训练循环每步校验一次智能体集合、观测形状和有限值，复制快照后将张量交给 actor。模型初始化时预先记录 actor 分组，采样时直接按组堆叠快照，省去再次校验、转换和逐组查找成员。公开推理入口仍校验调用方传入的观测。

| 场景 | 每次联合步数 | 配对种子数 | 总训练时间中位数 前 → 后 | 耗时下降 | 更快的配对 |
|---|---:|---:|---:|---:|---:|
| 六人 Spread | 2,048 | 5 | 13.317 → 11.500 秒 | 13.64% | 4/5 |
| Tag | 2,048 | 5 | 7.598 → 7.496 秒 | 1.35% | 3/5 |

在同一 CPU 进程预热两个版本，逐种子交替执行顺序。每对使用相同的场景、配置和种子，时间包含环境采样和学习更新。六人 Spread 的降幅更明显，因为每个联合步有更多张量要处理。Tag 的收益较小，且部分配对变慢。LBF 和 RWARE 分别在 1,024 步上做单对一致性验证。四个场景的配对检查点权重、价值归一化统计、回报 CSV 和更新 CSV 前后均完全一致。 [观测分组实现](../../src/teamwork/algorithms/mappo/networks.py) · [训练采样实现](../../src/teamwork/algorithms/mappo/trainer.py)

## QMIX 回放序列批处理

训练时先对整批回放一次性生成上一动作编码并执行输入投影。GRU 仍按时间顺序更新每个智能体自己的隐状态，最后批量把隐状态投影成动作 Q 值。这样把每个时刻重复的小矩阵运算合并成批量运算，保留原来的网络参数、检查点和在线推理路径。

| 合成回放的观测形状 `[批量, 时序, 智能体, 观测维度]` | 单次学习更新中位耗时 前 → 后 | 耗时降低 | 更新速度倍数 |
|---|---:|---:|---:|
| 六人 Spread `[16, 51, 6, 36]` | 100.40 → 69.45 毫秒 | 30.8% | 1.45× |
| RWARE `[8, 501, 2, 71]` | 601.32 → 295.97 毫秒 | 50.8% | 2.03× |

用环境和配置的实际张量尺寸构造固定合成回放，两边使用相同初始权重。CPU 单线程运行，预热 4 对，再交替计时 20 对。计时包括在线网络与目标网络展开、mixer、TD 损失、反向传播和优化器更新。首步参数、梯度与诊断量在浮点容差内一致，测试还将批处理输出与逐步推理逐项对照。结果量化的是**单次学习更新**，环境采样、端到端训练时间和任务得分需要分别测量。 [回放展开实现](../../src/teamwork/algorithms/qmix/learner.py) · [数值回归测试](../../tests/algorithms/test_qmix.py)

## 复现与产物

在仓库根目录安装并使用 [项目 Python 环境](../guides/SETUP.md)。下例复现已采用的 QMIX 六人 Spread 配置和固定规则追捕者的 Tag 评估，输出目录需为新目录。正式训练使用 YAML 中的预算，省略 `--steps` 即可。

```powershell
$py = '.\.venv\Scripts\python.exe'
$run = 'runs/reproduce-mappo-qmix'
& $py -m teamwork.cli train --config configs/algorithms/qmix/spread6.yaml --device cpu --steps 12000 --seed 0 --out "$run/spread6-qmix-s0"
& $py -m teamwork.cli evaluate --checkpoint "$run/spread6-qmix-s0/model.pt" --episodes 32 --seed 10000 --out "$run/spread6-qmix-s0/eval.json"
& $py -m teamwork.cli train --config configs/algorithms/qmix/tag.yaml --device cpu --steps 12000 --seed 0 --out "$run/tag-qmix-s0"
& $py -m teamwork.cli evaluate --checkpoint "$run/tag-qmix-s0/model.pt" --team prey --opponent rule --episodes 32 --seed 10000 --out "$run/tag-qmix-s0/eval.json"
```

复现单因素实验时，复制相应的 YAML 到两个临时文件，按上表填写前后参数并设置 `checkpoint_interval: 0`，以同样方式运行种子 0、1、2。每个版本和种子使用各自的 `--out` 目录。测试用的 `--opponent rule` 指规则追捕者，匹配三种逃避策略的实验需要固定训练检查点里的追捕者。

原始和汇总产物在本机 `runs/owned-marl-20261201/`，`runs/` 由 Git 忽略。`benchmark.py` 通过训练和评估 API 跑配对实验，`tag_controls.py` 对同一检查点替换三种逃避方，`summarize_experiments.py` 生成汇总。每次运行的 `config.json`、`model.pt`、`eval.json` 和 `ablation.json` 在 `experiments/` 内。主汇总是 `ablation_summary.csv`，逐种子数据在 `ablation_per_seed.csv`，对比图是 `ablation_comparison.png`。Tag 对照在 `tag_prey_summary.csv` 和 `tag_prey_per_seed.csv`。

计算优化记录包括 critic 调用的 `critic-cache/summary.json`、MAPPO 观测校验的 `mappo-actor-validation/summary.json` 和 QMIX 回放的 `qmix-compute/results.json`。最近两项的目录中各有用于测量的 `benchmark.py`。

场景接入验证包含六个观测和六个目标、Tag 双方参数更新、团队回报隔离、检查点重载及公共 CLI 评估。该轮全仓 121 项测试通过，采用的配置与相关场景随后复验 17 项通过。加入 MAPPO 观测校验复用和 QMIX 回放批处理后，全仓 124 项测试通过，其中包括 3 项新的循环展开数值对照。Ruff 检查通过。测试入口见 [MAPPO Tag](../../tests/algorithms/test_mappo_tag.py)、[QMIX Tag](../../tests/algorithms/test_qmix_tag.py) 和 [QMIX 场景](../../tests/algorithms/test_qmix_scenarios.py)。
