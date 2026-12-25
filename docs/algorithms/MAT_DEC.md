# MAT-Dec 接入与使用

五个场景的正式实验都通过[统一入口](../experiments/README.md#vdn-与-mat-dec-五场景实验)运行。为便于比较，[基准版](../experiments/vdn_mat_dec/baseline-results.md)和[最终版](../experiments/vdn_mat_dec/final-results.md)在每个场景中使用相同的 200 个评估种子。下文以默认配置为例，介绍训练、评估和回放流程。

命令行中的算法名为 `mat_dec`，训练参数见[默认配置](../../configs/algorithms/mat_dec.yaml)。训练时，Transformer 根据所有智能体的联合观测估计价值。执行时，每个智能体只根据自己的观测选择动作。

本项目采用 [MAT 论文](https://arxiv.org/abs/2205.14953)和[作者代码](https://github.com/PKU-MARL/Multi-Agent-Transformer/tree/be3ff49c8264d454c1fe2c41582aa2bfc98498c8)中的独立 actor 分支。下文说明模型结构及项目所做的调整。

## 方法

官方 [`ma_transformer.py`](https://github.com/PKU-MARL/Multi-Agent-Transformer/blob/be3ff49c8264d454c1fe2c41582aa2bfc98498c8/mat/algorithms/mat/algorithm/ma_transformer.py) 中的 `Decoder(dec_actor=True)` 分支为每个智能体使用局部 MLP actor。各智能体可以独立选取动作，无需等待其他智能体先做出选择。训练时，Transformer 编码器根据联合观测估计各智能体的价值。

```text
执行：agent_i 自己的局部观测 → MLP actor_i → 自己的动作
训练：各 agent 局部观测 → 观测嵌入 → Transformer encoder → 每个 agent 的价值估计
                    回报、价值、GAE → PPO 更新 actor 与 critic
```

默认情况下，每个智能体都有独立的 actor。当所有智能体的观测空间和动作空间完全一致时，可设置 `share_actor: true` 共享参数。即使共享参数，每个 actor 仍然只接收自己的局部观测。

执行时，`MATDecPolicy.act` 只调用对应智能体的 actor，不调用 critic，也不读取全局状态、评估快照或其他智能体已经选择的动作。critic 仅在训练时使用各智能体的联合观测，无需调用 `env.state()`。

## 训练与评估

按[安装指南](../guides/SETUP.md)配置并激活 Python 环境，然后在项目根目录运行以下命令。

```bash
# 训练 512 个联合步，默认配置下优化器会更新 32 次。
python -m teamwork.cli train --config configs/algorithms/mat_dec.yaml --steps 512 --out runs/mat_dec_spread_check
python -m teamwork.cli evaluate --checkpoint runs/mat_dec_spread_check/model.pt --episodes 5 --out runs/mat_dec_spread_check/eval.json --gif runs/mat_dec_spread_check/demo.gif
python -m teamwork.cli plot --csv runs/mat_dec_spread_check/episodes.csv --out runs/mat_dec_spread_check/training_curve.png

# 三人 Spread 的训练预算为 50 万联合步，正式结果见五场景实验报告。
python -m teamwork.cli train --config configs/algorithms/mat_dec.yaml --seed 0 --out runs/mat_dec_spread_s0

# 六人 Spread 设有 6 个目标，训练预算同样为 50 万联合步。
python -m teamwork.cli train --config configs/algorithms/mat_dec/spread6.yaml --out runs/mat_dec_spread6_s0

# 切换到其他合作场景后重新训练，环境参数沿用公共评估协议的默认值。
python -m teamwork.cli train --config configs/algorithms/mat_dec.yaml --env lbf --steps 512 --out runs/mat_dec_lbf_check
python -m teamwork.cli train --config configs/algorithms/mat_dec.yaml --env rware --steps 512 --out runs/mat_dec_rware_check
```

请为每次训练指定一个尚不存在的输出目录，以免覆盖之前的结果。LBF 和 RWARE 需要额外安装环境依赖，当前的公共适配器暂不支持生成 GIF。

也可以在 Python 中直接调用训练和评估接口。

```python
from pathlib import Path
import yaml

from teamwork.experiments.runner import run_training
from teamwork.evaluation.evaluator import evaluate, save_result

config = yaml.safe_load(Path("configs/algorithms/mat_dec.yaml").read_text(encoding="utf-8"))
config["total_steps"] = 512
checkpoint = run_training(config, "runs/mat_dec_api_check")
result = evaluate(config["env"], checkpoint=checkpoint, episodes=5)
save_result(result, "runs/mat_dec_api_check/eval.json")
```

`make_algorithm("mat_dec").train(config, out)` 可直接返回模型路径；`run_training` 则会额外生成公共 `training.json`。

如果需要统一管理训练任务、模型和评估结果，可以使用项目提供的 SDK。

```python
from teamwork.api import AlgorithmAPI, TrainingRequest

with AlgorithmAPI("runs/mat_dec_sdk") as api:
    record = api.train(TrainingRequest("mat_dec", steps=512), timeout=120)
    evaluation = api.evaluate(record["run_id"], {"episodes": 5})
```

使用 `api.submit_training(...)` 提交后台任务后，可通过 `api.status(run_id)` 查询进度。MAT-Dec 每完成一次 rollout 更新就报告当前步数。

SDK 的 `parameters` 只接受参数列表中的数值型超参数。要修改 `team_reward`、`share_actor` 或 `value_clip` 等字符串或布尔选项，请通过上面的 Python 接口传入完整配置。

随机种子的取值范围为 `0` 到 `2**32 - 1`。训练默认使用 `cpu`。如果本机支持 CUDA，也可以指定 `cuda` 或 `cuda:N`。数值型超参数不能使用布尔值或数字字符串。SDK 会在创建任务前检查 `clip` 是否在 `(0, 1)` 内。如果局部观测的维度与模型不符，或观测中包含 NaN 或无穷值，`Policy.act` 会报错。

### 参数与训练流程

默认配置使用 64 维嵌入、1 个注意力头和 1 层编码器。每个智能体的 actor 使用 LayerNorm 和两个采用 GELU 激活函数的隐藏层，输出离散动作的概率分布。critic 将每个智能体视为一个 token，通过无因果掩码的多头自注意力、残差连接和 LayerNorm 处理联合观测，再分别估计各智能体的价值。为保持采样与 PPO 更新时的动作概率计算一致，dropout 固定为 0。

观测维度相同的智能体共享 critic 的观测嵌入层。维度不同时，critic 通过独立的投影层将各自的观测映射到相同维度。各智能体的 actor 也可以使用不同的观测维度和动作数量。

训练采用同策略 PPO，每轮按以下四步更新。

1. 每轮最多采集 256 个联合步（`rollout_steps=256`），记录各智能体的动作、采样时的对数概率和价值估计。
2. 以 `gamma=0.99` 和 `gae_lambda=0.95` 计算各智能体的广义优势估计（GAE）和价值目标。回合因超时而截断时，仍用最后一次观测估计后续价值。每次环境重置时，优势估计的递推也随之结束。
3. 按时间步打乱样本，同一时间步的所有智能体一起送入 critic。默认每批包含 64 个时间步，每轮将采集的数据遍历 4 次。
4. 对各智能体的新旧策略概率比进行 PPO 裁剪（`clip=0.2`），再结合价值损失和熵项更新参数。Adam 的学习率为 `0.0003`，梯度范数上限为 `0.5`。

本实现沿用了原版的局部 MLP actor（`dec_actor=True`）和集中式 Transformer 编码器，并为每个智能体分别计算 PPO 概率比。项目使用单环境采样和 PyTorch 标准多头注意力，允许各智能体使用不同的观测空间和动作空间，并明确指定团队奖励的聚合方式。

默认基准使用固定数量的智能体，未启用动作掩码、循环网络、连续动作或 ValueNorm。训练预算按本项目的实验计划设置，与原版 MPE 实验的 2000 万步预算不同。

## Tag 双方联合训练

`configs/algorithms/mat_dec/tag.yaml` 设有 3 名追捕者、1 名逃避者和 2 个障碍物，每局最多 50 步。双方在同一环境中训练，各自根据本方奖励更新独立的策略模型。下面的命令先训练双方，再让训练好的逃避方与规则追捕者对局。

```bash
python -m teamwork.cli train --config configs/algorithms/mat_dec/tag.yaml --out runs/mat_dec-tag-seed0
python -m teamwork.cli evaluate --checkpoint runs/mat_dec-tag-seed0/model.pt --team prey --opponent rule --episodes 200 --seed 1870000000 --out runs/mat_dec-tag-seed0/prey-rule.json
```

运行 `python scripts/run_tag_benchmark.py --workers 10 --out runs/tag-baseline` 可批量训练并评估 VDN 和 MAT-Dec。默认情况下，每种算法使用种子 0–4 分别训练 5 个模型，每个模型训练 10 万联合步。

每个模型都用种子 1870000000–1870000199 评估。追捕方和逃避方各自与规则对手和随机对手对局，另有一组对局使用同一检查点中的双方策略。这样可以固定追捕方，比较它面对训练得到的逃避者、规则逃避者和随机逃避者时的捕获率。

## 评估条件与验证方法

### 奖励、环境与公平比较

在合作场景中，默认设置 `team_reward: mean` 将各智能体奖励的平均值作为团队奖励，即 `r_team = mean_i(r_i)`。设置为 `sum` 时改用总和。配置、模型和 `provenance.json` 均记录聚合方式。环境原始奖励和公共评估指标保持不变。

MAT-Dec 支持 Spread、LBF 和 RWARE。训练时，Transformer critic 汇总队伍中各智能体的局部观测，分别估计它们的价值。

MAT-Dec 和 VDN 默认都使用平均团队奖励。比较这两种算法或加入 IPPO 等其他方法时，应统一场景参数、训练步数、评估种子和训练奖励。公共 `compare` 命令会检查奖励的聚合方式和缩放系数。

### 文件与检查

| 文件 | 内容 |
|---|---|
| `model.pt` | actor 和 critic 参数、完整配置、空间描述、步数、rollout 数和更新次数 |
| `config.json` | 合并默认值后的实际训练配置 |
| `episodes.csv` | 已完成回合的原始个体奖励，供公共训练曲线使用 |
| `updates.csv` | 每次优化器更新时的总损失、策略损失、价值损失、熵、近似 KL、裁剪比例和梯度范数 |
| `mat_dec_training.json` | 训练步数、回合数、rollout 数、更新次数和最后一次更新统计 |
| `provenance.json` | 来源、参考提交号、执行/训练信息、奖励定义、源码 SHA-256 和依赖版本 |
| `training.json` | 公共入口生成的种子、预算、设备与耗时 |
| `eval.json` | 公共评估器输出的逐回合指标及汇总 |

检查点可用于加载策略并进行评估。由于没有保存优化器状态、随机数生成器状态和未完成的 rollout，无法从检查点完整恢复训练。512 步的短程测试只验证参数更新和运行流程，无法据此判断模型是否收敛或算法是否优于其他方法。

```bash
python -m pytest -q tests/algorithms/test_mat_dec.py
```

测试会验证执行时是否只调用 actor，以及训练时 critic 是否使用队友的观测。其他测试涵盖参数共享、异构空间、采样和更新时的动作概率、GAE 与 PPO 目标的手算校验、参数更新、训练步数、固定种子复现、模型保存与加载，以及合作场景的训练与评估。
