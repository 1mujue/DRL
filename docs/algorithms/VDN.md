# VDN 接入与使用

五个场景的正式实验都通过[统一入口](../experiments/README.md#vdn-与-mat-dec-五场景实验)运行。为便于比较，[基准版](../experiments/vdn_mat_dec/baseline-results.md)和[最终版](../experiments/vdn_mat_dec/final-results.md)在每个场景中使用相同的 200 个评估种子。下文以默认配置为例，介绍训练、评估和回放流程。

[VDN](https://arxiv.org/abs/1706.05296) 将各智能体的动作价值相加，得到团队的联合动作价值。执行时，每个智能体只根据自己的局部观测选择动作。可直接使用[默认配置](../../configs/algorithms/vdn.yaml)开始训练。

## 方法

默认情况下，每个智能体都有独立的价值网络，结构为 `观测维度 → hidden_size → hidden_size → 动作数`。两个隐藏层均使用 ReLU，默认 `hidden_size=64`。不同智能体的观测维度和动作数量可以不同。

联合 Q 值等于各智能体所选动作的 Q 值之和。训练目标和损失函数如下。

```text
Q_tot = sum_i Q_i(o_i, a_i)
y = r_team + gamma * (1 - terminated) * sum_i max_a Q_i_target(o_i_next, a)
loss = SmoothL1(Q_tot, y)
```

在合作任务中，回放池按时间步保存整支队伍的观测、动作、奖励和下一步观测。每次采样都保留同一时间步内各智能体之间的对应关系。联合损失通过一次反向传播更新所有价值网络。优化器使用 Adam，梯度范数上限为 10。默认每训练 500 个联合步同步一次目标网络。

如果回合因超时而截断，训练时仍会根据最后一次观测估计后续价值。如果任务已经终止，后续价值记为零。

默认配置采用 ε-greedy 探索，ε 在前 5 万步内从 1.0 线性降至 0.05。评估时，各智能体默认选择局部 Q 值最高的动作。调用 `Policy.act(..., deterministic=False)` 时，ε 固定为 0.05。

策略只使用自身观测，不读取其他智能体的观测、`env.state()` 或 `task_snapshot()`。默认基准采用前馈网络，不使用循环网络或 Double DQN。

## 训练与评估

注册名为 `vdn`，配置为 `configs/algorithms/vdn.yaml`。沿用已有 `Algorithm.train`、`Algorithm.load_policy` 和 `Policy.act` 接口，CLI、公共评估器和绘图器可以直接调用。

按[安装指南](../guides/SETUP.md)配置并激活 Python 环境，然后在项目根目录运行以下命令。

```bash
# 训练 512 步，越过默认的 256 步预热期，检查参数是否更新。
python -m teamwork.cli train --config configs/algorithms/vdn.yaml --steps 512 --out runs/vdn_spread_check
python -m teamwork.cli evaluate --checkpoint runs/vdn_spread_check/model.pt --episodes 5 --out runs/vdn_spread_check/eval.json --gif runs/vdn_spread_check/demo.gif
python -m teamwork.cli plot --csv runs/vdn_spread_check/episodes.csv --out runs/vdn_spread_check/training_curve.png

# 三人 Spread 的训练预算为 50 万联合步，正式结果见五场景实验报告。
python -m teamwork.cli train --config configs/algorithms/vdn.yaml --seed 0 --out runs/vdn_spread_s0

# 六人 Spread 设有 6 个目标，训练预算同样为 50 万联合步。
python -m teamwork.cli train --config configs/algorithms/vdn/spread6.yaml --out runs/vdn_spread6_s0

# 切换到其他合作场景后重新训练。
python -m teamwork.cli train --config configs/algorithms/vdn.yaml --env lbf --steps 512 --out runs/vdn_lbf_check
python -m teamwork.cli train --config configs/algorithms/vdn.yaml --env rware --steps 512 --out runs/vdn_rware_check
```

请为每次训练指定一个尚不存在的输出目录，以免覆盖之前的结果。如果训练步数不足以完成预热，或回放池中的经验不足一个批次，程序仍可能保存模型。可检查 `updates` 是否大于 0，确认参数已更新。

也可以在 Python 中直接调用训练和评估接口。

```python
from pathlib import Path
import yaml

from teamwork.experiments.runner import run_training
from teamwork.evaluation.evaluator import evaluate, save_result

config = yaml.safe_load(Path("configs/algorithms/vdn.yaml").read_text(encoding="utf-8"))
config["total_steps"] = 512
checkpoint = run_training(config, "runs/vdn_api_check")
result = evaluate(config["env"], checkpoint=checkpoint, episodes=5)
save_result(result, "runs/vdn_api_check/eval.json")
```

`run_training` 会通过注册表调用 `VDNAlgorithm.train`，并额外生成公共 `training.json`。直接调用 `make_algorithm("vdn").train(config, out)` 也能获得模型路径。

如果需要统一管理训练任务、模型和评估结果，可以使用项目提供的 SDK。

```python
from teamwork.api import AlgorithmAPI, TrainingRequest

with AlgorithmAPI("runs/vdn_sdk") as api:
    record = api.train(TrainingRequest("vdn", steps=512), timeout=120)
    evaluation = api.evaluate(record["run_id"], {"episodes": 5})
```

使用 `api.submit_training(...)` 提交后台任务后，可通过 `api.status(run_id)` 查询进度。VDN 按 `log_frequency` 指定的间隔报告步数，并在训练结束时更新进度。

SDK 的 `parameters` 只接受参数列表中的数值型超参数。要修改 `team_reward` 等字符串选项，请通过上面的 Python 接口传入完整配置。

随机种子的取值范围为 `0` 到 `2**32 - 1`。训练默认使用 `cpu`。如果本机支持 CUDA，也可以指定 `cuda` 或 `cuda:N`。数值型超参数不能使用布尔值或数字字符串。如果局部观测的维度与模型不符，或观测中包含 NaN 或无穷值，`Policy.act` 会报错。

## Tag 双方联合训练

`configs/algorithms/vdn/tag.yaml` 设有 3 名追捕者、1 名逃避者和 2 个障碍物，每局最多 50 步。双方在同一环境中训练，各自维护回放池并根据本方奖励更新策略。下面的命令先训练双方，再让训练好的逃避方与规则追捕者对局。

```bash
python -m teamwork.cli train --config configs/algorithms/vdn/tag.yaml --out runs/vdn-tag-seed0
python -m teamwork.cli evaluate --checkpoint runs/vdn-tag-seed0/model.pt --team prey --opponent rule --episodes 200 --seed 1870000000 --out runs/vdn-tag-seed0/prey-rule.json
```

运行 `python scripts/run_tag_benchmark.py --workers 10 --out runs/tag-baseline` 可批量训练并评估 VDN 和 MAT-Dec。默认情况下，每种算法使用种子 0–4 分别训练 5 个模型，每个模型训练 10 万联合步。

每个模型都用种子 1870000000–1870000199 评估。追捕方和逃避方各自与规则对手和随机对手对局，另有一组对局使用同一检查点中的双方策略。这样可以固定追捕方，比较它面对训练得到的逃避者、规则逃避者和随机逃避者时的捕获率。

## 评估条件与验证方法

### 合作任务中的奖励与比较条件

默认设置 `team_reward: mean` 将各智能体奖励的平均值作为团队奖励，即 `r_team = mean_i(r_i)`。设置为 `sum` 时改用总和。VDN 会在配置、模型和来源记录中保存聚合方式。环境原始奖励和公共评估指标保持不变。

Spread 的默认奖励包含每个智能体的碰撞惩罚，LBF 和 RWARE 也可能分别向各智能体提供奖励。因此，比较不同算法前应先统一团队奖励的计算方式。公共 `compare` 命令会检查奖励的聚合方式和缩放系数。

VDN 支持 Spread、LBF 和 RWARE。自定义合作环境需要提供每个智能体的最终观测，并让所有智能体同时结束回合。LBF 和 RWARE 的公共适配器暂不支持生成 GIF，可用 Spread 检查回放功能。

### 输出与检查

| 文件 | 内容 |
|---|---|
| `model.pt` | 各智能体的网络权重、完整配置、实际步数、更新次数、平均损失 |
| `config.json` | 合并默认值后的实际配置及环境参数 |
| `episodes.csv` | 已完成回合的原始个体回报，与公共绘图兼容 |
| `updates.csv` | 每次更新时的累计步数、更新编号、损失和探索率 ε |
| `vdn_training.json` | 实际步数、回合数、更新次数和损失汇总 |
| `provenance.json` | 算法来源、奖励公式、设备、源码 SHA-256、相关包版本 |
| `training.json` | 公共入口记录的预算、种子与训练耗时 |
| `eval.json` | 调用公共评估器后生成的逐回合指标与统计 |

检查点可用于加载策略并进行评估。由于没有保存优化器、回放池和随机数生成器的状态，无法从检查点完整恢复训练。短程测试只验证训练、保存、加载、评估和绘图流程，不能据此判断模型是否收敛。

```bash
python -m pytest -q tests/algorithms/test_vdn.py
```

测试涵盖联合 TD 目标的手算校验、终止和截断时的价值估计、可加团队奖励下的策略学习、参数更新、固定种子复现、局部决策、无效配置检查，以及三个合作场景的训练与评估。未安装相应依赖时，测试会跳过 LBF 和 RWARE。
