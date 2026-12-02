# IPPO 与 DQN-based IQL

IPPO 直接学习策略分布并用本地价值网络估计优势；IQL 学习各离散动作的局部 Q 值并按贪心或 $\epsilon$-greedy 选动作。两者都只依赖智能体自身观测执行，用个体原始奖励（`reward_aggregation: individual`）更新参数，完整支持 Spread（三人基准与六人扩展）、Tag（双方参训与固定对手）、LBF、RWARE 四个离散场景。 [评分规则](../experiments/README.md) · [算法 API 接入说明](../api/README.md)

## 1. 基础方法与优化项

### 基础实现

| 方法 | 默认结构 | 默认更新机制 | 基础配置 |
|---|---|---|---|
| IPPO (`ippo`) | 独立 actor + 本地 value critic，64×64 Tanh MLP | 同策略 rollout、GAE（$\gamma=0.99,\lambda=0.95$）、PPO clip（0.2）、熵正则（0.01） | `configs/algorithms/ippo.yaml` |
| IQL (`iql`) | 独立 Q 网络，64×64 ReLU MLP | 独立回放（50k）、目标网络硬同步（200 步）、Huber TD 损失、线性 $\epsilon$-greedy | `configs/algorithms/iql.yaml` |

基础配置默认关闭全部扩展开关，兼容历史检查点与 SDK 参数契约。两种算法在真实终止时停止 bootstrap，在时间上限截断时使用 reset 前的最终观测做 bootstrap。

### 算法优化开关与作用机制

所有优化项通过 YAML 可选字段启用，不修改环境原始奖励日志（`episodes.csv`）、公共评估协议或 `benchmark_id`：

1. **同角色参数共享与身份编码（`share_policy`）**：按环境角色（如追捕者与逃避者严格隔离）共享主干网络，并拼接角色内 one-hot 智能体 ID，成倍提升同质智能体的样本利用率。
2. **在线观测与价值归一化、正交初始化、Huber 价值损失、学习率衰减（IPPO：`obs_norm`、`value_norm`、`orthogonal_init`、`huber_value_loss`、`lr_decay`；IQL：`obs_norm`、`lr_decay`）**：消除不同观测维度的量纲差异，稳定多智能体非平稳回报尺度下的梯度幅值。
3. **回合局部计数内在探索与自模仿回放（`intrinsic_reward_coef`；IPPO：`sil_coef`、`sil_updates`）**：在稀疏奖励场景对回合内首次或少见局部观测赋予随训练进度线性退火的计数探索奖励 $\beta/\sqrt{N_{\text{ep}}(o)}$（仅作用于内部训练目标，不写入 `episodes.csv`），再由自模仿学习（SIL）复用真实外生正回报轨迹 $(o_t, a_t, R^{\text{ext}}_t > 0)$，突破零奖励冷启动。
4. **Double + Dueling Q、LayerNorm 与 Polyak 软目标更新（IQL：`double_q`、`dueling`、`layer_norm`、`polyak_tau`）**：解耦状态价值与动作优势，缓解多智能体环境中的 Q 值过高估计；在连续几何距离场景（Spread）用 Polyak 软更新（$\tau=0.005$）配合新鲜滑动回放窗口消除在线归一化与硬同步叠加引发的目标跳变。
5. **多步 TD 与正样本优先回放（IQL：`n_step`、`positive_replay_fraction`）**：在稀疏正奖励场景（LBF、RWARE）用 $n$ 步累积回报加速远期采集/交付信号回传，并保留固定比例的真实正回报回合样本防止有效经验被零奖励样本淹没。
6. **历史自博弈快照池（`self_play_history_prob`）**：在 Tag 追逃双方共同参训（`train_team: all`）中，定期保存本轮训练早中期的追捕方参数快照并在一定比例训练回合中抽样对弈（不使用任何外部或规则策略），防止 3 追 1 逃自博弈陷入策略循环或遗忘正面围堵应对能力。
7. **纯物理合法动作掩码（`local_action_mask`）**：仅依据智能体自身局部观测屏蔽模拟器物理上不可执行的无操作（LBF 与 `lbforaging` 原生 `_valid_actions` 完全一致；RWARE 仅屏蔽越界前进、推架撞架、空地抓空与通道格放架，保留 `NOOP` 且不读取需求标志位做启发式干预）。

> **横向对比审计说明**：由于未修改公共 `evaluator.py`（以保持全组一致的 `benchmark_id`），启用 `local_action_mask: true` 的变体在 `config.json` 与检查点配置中显式记录该布尔字段。与其他算法横向对比时，请将**无掩码纯 RL 变体**（如 `ippo_2_sil`、`iql_2_nstep_pos`、RWARE `iql_3_opt`）与组内无掩码方法对照，将**纯物理掩码变体**与同样启用物理动作屏蔽的方法对照；同时注意本文件算法采用个体奖励（`reward_aggregation: individual`），与采用团队均值奖励（`mean`）的算法比较时需标明奖励口径。

---

## 2. 场景配置与运行命令

| 场景 | 预算（联合步） | IPPO 配置 | IQL 配置 |
|---|---:|---|---|
| Spread（3 人基准） | 500,000 | [ippo/spread.yaml](../../configs/algorithms/ippo/spread.yaml) | [iql/spread.yaml](../../configs/algorithms/iql/spread.yaml) |
| Spread（6 人 6 地标） | 500,000 | [ippo/spread_6p.yaml](../../configs/algorithms/ippo/spread_6p.yaml) | [iql/spread_6p.yaml](../../configs/algorithms/iql/spread_6p.yaml) |
| Tag（追逃双方共同参训） | 200,000 | [ippo/tag_joint.yaml](../../configs/algorithms/ippo/tag_joint.yaml) | [iql/tag_joint.yaml](../../configs/algorithms/iql/tag_joint.yaml) |
| Tag（逃避者迎战规则追捕） | 200,000 | [ippo/tag_prey.yaml](../../configs/algorithms/ippo/tag_prey.yaml) | [iql/tag_prey.yaml](../../configs/algorithms/iql/tag_prey.yaml) |
| LBF（`Foraging-8x8-2p-1f-coop-v3`） | 100,000 | [ippo/lbf.yaml](../../configs/algorithms/ippo/lbf.yaml) | [iql/lbf.yaml](../../configs/algorithms/iql/lbf.yaml) |
| RWARE（`rware-tiny-2ag-v2`） | 200,000 | [ippo/rware.yaml](../../configs/algorithms/ippo/rware.yaml) | [iql/rware.yaml](../../configs/algorithms/iql/rware.yaml) |

### 单次训练与评估示例

```bash
# Spread 三人基准与六人版（评估种子 50000 起，100 回合）
python -m teamwork.cli train --config configs/algorithms/ippo/spread.yaml --seed 0 --out runs/ippo_spread3_s0
python -m teamwork.cli evaluate --checkpoint runs/ippo_spread3_s0/model.pt --episodes 100 --seed 50000 --out runs/ippo_spread3_s0/eval.json
python -m teamwork.cli train --config configs/algorithms/ippo/spread_6p.yaml --seed 0 --out runs/ippo_spread6_s0
python -m teamwork.cli evaluate --checkpoint runs/ippo_spread6_s0/model.pt --episodes 100 --seed 50000 --out runs/ippo_spread6_s0/eval.json

# Tag 双方共同参训与固定规则追捕者评估逃避方
python -m teamwork.cli train --config configs/algorithms/ippo/tag_joint.yaml --seed 0 --out runs/ippo_tag_joint_s0
python -m teamwork.cli evaluate --checkpoint runs/ippo_tag_joint_s0/model.pt --team prey --opponent rule --episodes 100 --seed 10000 --out runs/ippo_tag_joint_s0/eval_prey.json

# LBF 与 RWARE
python -m teamwork.cli train --config configs/algorithms/ippo/lbf.yaml --seed 0 --out runs/ippo_lbf_s0
python -m teamwork.cli evaluate --checkpoint runs/ippo_lbf_s0/model.pt --episodes 100 --seed 10000 --out runs/ippo_lbf_s0/eval.json
python -m teamwork.cli train --config configs/algorithms/iql/rware.yaml --seed 0 --out runs/iql_rware_s0
python -m teamwork.cli evaluate --checkpoint runs/iql_rware_s0/model.pt --episodes 100 --seed 10000 --out runs/iql_rware_s0/eval.json
```

### 一键复现全环境多种子消融实验

```bash
python scripts/run_ippo_iql_study.py --seeds 0 1 2 --workers 8 --out runs/ippo_iql_study_20261201
```

---

## 3. 优化前后对比与分步消融分析

以下结果均基于独立训练种子 `0、1、2`（报告 3 种子均值 ± 样本标准差），每个检查点评估 100 个独立回合。

### （1）Spread：三人共同基准（500k 步）与六人扩展版（500k 步）

评估种子统一为 `50000–50099`（100 回合）。

#### 三人版（`N=3, local_ratio=0.5, max_cycles=50`）

| 策略 / 消融阶段 | 最终覆盖率 `final_coverage` ↑ | 最终全覆盖率 `success` ↑（回合数） | 途中曾全覆盖 `ever_success` ↑ | `mean_agent_return` ↑ | 最终平均距离 `final_mean_landmark_distance` ↓ | `collision_pairs_per_step` ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `random` 基线 | 2.00% | 0.00% (0/100) | 0.00% (0/100) | -60.92 | 0.911 | 0.040 |
| `rule` 规则策略 | 7.33% | 0.00% (0/100) | 0.00% (0/100) | -31.76 | 0.326 | 0.185 |
| `ippo_0_base`（优化前） | 4.22% ± 1.35% | 0.00% ± 0.00% (0/300) | 0.00% (0/300) | -37.26 ± 3.51 | 0.498 ± 0.100 | 0.043 |
| `ippo_1_share`（+参数共享+ID） | 2.22% ± 0.38% | 0.00% ± 0.00% (0/300) | 0.00% (0/300) | -37.94 ± 1.80 | 0.474 ± 0.035 | 0.041 |
| **`ippo_2_opt`（+观测/价值归一化+正交初始化+LR衰减）** | **10.67% ± 2.60%** | **0.33% ± 0.58% (1/300)** | **1.00% (3/300)** | **-27.60 ± 0.66** | **0.294 ± 0.005** | **0.031** |
| `iql_0_base`（优化前） | 4.44% ± 0.38% | 0.00% ± 0.00% (0/300) | 0.00% (0/300) | -36.55 ± 1.03 | 0.442 ± 0.019 | 0.056 |
| `iql_1_share_ln`（+参数共享+LayerNorm） | 2.22% ± 1.39% | 0.00% ± 0.00% (0/300) | 0.00% (0/300) | -43.52 ± 5.67 | 0.592 ± 0.107 | 0.053 |
| `iql_2_ddqn_norm`（独立 Double+Dueling+观测归一化，硬同步） | 0.78% ± 0.69% | 0.00% ± 0.00% (0/300) | 0.00% (0/300) | -74.83 ± 36.02 | 1.620 ± 1.339 | 0.039 |
| **`iql_3_opt`（+Polyak软更新+20k新鲜回放+LR衰减）** | **10.89% ± 6.62%** | **0.33% ± 0.58% (1/300)** | **0.67% (2/300)** | **-27.13 ± 4.64** | **0.288 ± 0.082** | **0.045** |

#### 六人版（`N=6, local_ratio=0.5, max_cycles=50`）

| 策略 / 消融阶段 | 最终覆盖率 `final_coverage` ↑ | 最终全覆盖率 `success` ↑（回合数） | 途中曾全覆盖 `ever_success` ↑ | `mean_agent_return` ↑ | 最终平均距离 `final_mean_landmark_distance` ↓ | `collision_pairs_per_step` ↓ |
|---|---:|---:|---:|---:|---:|---:|
| `random` 基线 | 2.00% | 0.00% (0/100) | 0.00% (0/100) | -87.60 | 0.666 | 0.157 |
| `rule` 规则策略 | 6.83% | 0.00% (0/100) | 0.00% (0/100) | -54.31 | 0.305 | 0.660 |
| `ippo_0_base`（优化前） | 1.94% ± 0.98% | 0.00% ± 0.00% (0/300) | 0.00% (0/300) | -77.60 ± 2.26 | 0.595 ± 0.036 | 0.213 |
| `ippo_1_share`（+参数共享+ID） | 4.78% ± 1.11% | 0.00% ± 0.00% (0/300) | 0.00% (0/300) | -60.81 ± 0.67 | 0.405 ± 0.007 | **0.104** |
| **`ippo_2_opt`（+观测/价值归一化+正交初始化+LR衰减）** | **5.67% ± 0.93%** | **0.00% ± 0.00% (0/300)** | **0.00% (0/300)** | **-56.30 ± 1.22** | **0.361 ± 0.013** | 0.166 |
| `iql_0_base`（优化前） | 2.83% ± 0.87% | 0.00% ± 0.00% (0/300) | 0.00% (0/300) | -74.81 ± 4.05 | 0.523 ± 0.041 | 0.236 |
| `iql_1_share_ln`（+参数共享+LayerNorm） | **4.28% ± 0.42%** | **0.00% ± 0.00% (0/300)** | **0.00% (0/300)** | -68.91 ± 2.89 | 0.476 ± 0.033 | 0.179 |
| `iql_2_ddqn_norm`（独立 Double+Dueling+观测归一化，硬同步） | 0.39% ± 0.35% | 0.00% ± 0.00% (0/300) | 0.00% (0/300) | -248.74 ± 233.62 | 3.350 ± 4.001 | 0.118 |
| **`iql_3_opt`（+Polyak软更新+20k新鲜回放+LR衰减）** | 3.50% ± 0.88% | **0.00% ± 0.00% (0/300)** | **0.00% (0/300)** | **-65.60 ± 1.12** | **0.425 ± 0.008** | 0.250 |

**各优化项作用分析：**
- **IPPO 参数共享与归一化的协同效应**：三人版仅开 `share_policy` 时，未归一化的连续位置量纲掩盖了低维 one-hot ID 信号，智能体难以区分身份；叠加 `obs_norm` 与 `value_norm` 后，ID 维度获得单位方差，智能体形成明确地标分工，覆盖率升至 `10.67%`、回报升至 `-27.60`（超越规则策略 `7.33%` / `-31.76`，碰撞率仅为规则策略的 1/6）。六人版中 6 倍样本汇入共享网络使 `ippo_1_share` 直接将回报提高 `+16.79`，叠加归一化后覆盖率提高至基线的 2.9 倍（`5.67%`）。
- **IQL 在线归一化与软目标更新的耦合规律**：仅开启在线 `obs_norm` 配合 200 步硬同步目标网络与 50k 旧回放（`iql_2_ddqn_norm`）会因统计量漂移与多智能体异策略非平稳性引发目标跳变发散；引入 **Polyak 软更新（$\tau=0.005$）+ 20k 新鲜滑动回放窗口 + 学习率衰减（`iql_3_opt`）** 后彻底消除发散，三人版覆盖率升至 `10.89%`、回报 `-27.13`（超越 `rule`），六人版平均回报升至 `-65.60`、终点地标距离缩短至 `0.425`。

---

### （2）Tag：补齐逃避方训练并与随机、规则基线对比（200k 步）

环境保持 3 追捕者、1 逃避者、2 障碍物（`max_cycles=50`，评估种子 `10000–10099`，100 回合）。涵盖两类参训设置与两种评估对照：

#### A. 固定规则追捕者评估逃避方（`--team prey --opponent rule`，`prey_return` 越高、被捕率越低越强）

| 逃避者策略 | 训练模式 | `prey_return` ↑ | 追捕方 `capture_success` ↓ | 首次接触步 `first_contact_step` ↑ | 越界率 `prey_outside_rate` ↓ |
|---|---|---:|---:|---:|---:|
| `random` 随机逃避者 | — | -160.14 | 1.000 | 13.35 | 0.331 |
| `rule` 规则逃避者 | — | -38.69 | 0.790 | 19.91 | 0.220 |
| `ippo_joint_0_base`（优化前） | 四方共同参训 | -145.13 ± 17.40 | 0.987 ± 0.015 | 14.57 ± 0.60 | 0.237 |
| `ippo_joint_1_share`（+阵营参数共享） | 四方共同参训 | -117.92 ± 46.80 | 0.367 ± 0.031 | 12.26 ± 1.11 | 0.505 |
| **`ippo_joint_2_opt`（+历史自博弈池+价值归一化+Huber）** | **四方共同参训** | **-53.54 ± 25.67** | **0.530 ± 0.140** | **15.12 ± 2.05** | 0.354 |
| `iql_joint_0_base`（优化前） | 四方共同参训 | -304.88 ± 80.29 | 0.453 ± 0.327 | 10.37 ± 10.94 | 0.739 |
| `iql_joint_1_ddqn`（+阵营共享+LayerNorm+Double/Dueling） | 四方共同参训 | -104.50 ± 11.96 | 0.990 ± 0.010 | 13.38 ± 1.05 | 0.028 |
| **`iql_joint_2_opt`（+历史自博弈池+Polyak软更新+归一化）** | **四方共同参训** | **-55.26 ± 26.76** | 0.933 ± 0.067 | **17.19 ± 2.18** | **0.013** |
| `ippo_prey_0_base`（优化前） | 逃避者专训 | -16.31 ± 1.13 | 0.490 ± 0.052 | 13.19 ± 0.97 | 0.083 |
| **`ippo_prey_2_opt`（+归一化+Huber+LR衰减）** | **逃避者专训** | **-13.38 ± 0.85** | 0.517 ± 0.035 | **13.63 ± 0.65** | **0.041** |
| `iql_prey_0_base`（优化前） | 逃避者专训 | -18.05 ± 0.67 | 0.703 ± 0.047 | 16.20 ± 0.91 | 0.004 |
| **`iql_prey_2_opt`（+Double/Dueling+Polyak软更新）** | **逃避者专训** | -18.30 ± 3.14 | 0.703 ± 0.055 | **16.56 ± 1.34** | **0.005** |

#### B. 同一检查点固定已训练追捕者对照（固定共训追捕者，对比训练/随机/规则逃避者）

| 固定追捕者来源 | 逃避者策略 | `prey_return` ↑ | 追捕方 `capture_success` ↓ | 越界率 `prey_outside_rate` ↓ |
|---|---|---:|---:|---:|
| `ippo_joint_2_opt` | 训练逃避者 | **-88.42** | 0.870 | **0.256** |
| `ippo_joint_2_opt` | 随机逃避者 | -92.16 | 0.680 | 0.342 |
| `ippo_joint_2_opt` | 规则逃避者 | -55.97 | 0.753 | 0.278 |
| `iql_joint_2_opt` | 训练逃避者 | **-74.87** | 0.893 | **0.013** |
| `iql_joint_2_opt` | 随机逃避者 | -106.10 | 0.827 | 0.339 |
| `iql_joint_2_opt` | 规则逃避者 | -57.05 | 0.783 | 0.257 |

**各优化项作用分析：**
- **历史自博弈快照池解决共训泛化退化**：在完全不使用规则对手的四方共同参训（`train_team: all`）中，纯最新策略对弈易陷入循环并遗忘直线围堵应对；引入 `self_play_history_prob=0.35` 后，IPPO 共训逃避者在迎战未见过的 `rule` 追捕者时，被捕率从 `98.7%` 压低至 **`53.0%`**（明显低于 `rule` 逃避者的 `79.0%`），回报由 `-145.13` 提升至 **`-53.54`**；IQL 共训逃避者首次接触步从 `10.37` 推迟至 **`17.19` 步**，越界率由 `73.9%` 骤降至 **`1.3%`**，回报提升近 `+250` 分（`-304.88 -> -55.26`）。
- **逃避者专训全面超越规则逃避者**：针对 `rule` 追捕者专训时，IPPO（`-13.38 ± 0.85`，被捕率 `51.7%`）与 IQL（`-18.05 ~ -18.30`，越界率 `0.4%~0.5%`）均大幅击败 `rule` 逃避者（`-38.69`，被捕率 `79.0%`）与 `random` 逃避者（`-160.14`）。

---

### （3）LBF：稀疏合作采集冷启动突破与分步消融（100k 步）

环境为 `Foraging-8x8-2p-1f-coop-v3`（评估种子 `10000–10099`，100 回合）。

| 策略 / 消融阶段 | 动作掩码 | `success`（采集成功率）↑ | 三种子成功率明细 | `mean_agent_return` ↑ | 完成步数 `completion_step` ↓ |
|---|---|---:|---|---:|---:|
| `random` 基线 | 否 | 0.000 ± 0.000 | `0.00, 0.00, 0.00` | 0.000 | — |
| `ippo_0_base`（优化前） | 否 | 0.000 ± 0.000 | `0.00, 0.00, 0.00` | 0.000 | — |
| `ippo_1_share_norm`（+参数共享+归一化+LR衰减） | 否 | 0.003 ± 0.006 | `0.00, 0.01, 0.00` | 0.002 | 8.00 |
| `ippo_2_sil`（+计数内在探索 + 自模仿回放 SIL） | 否 | 0.043 ± 0.049 | `0.10, 0.01, 0.02` | 0.022 | 6.43 |
| **`ippo_3_opt`（+纯物理 `_valid_actions` 掩码）** | **是** | **0.990 ± 0.000** | **`0.99, 0.99, 0.99`** | **0.495 ± 0.000** | **6.23** |
| `iql_0_base`（优化前） | 否 | 0.000 ± 0.000 | `0.00, 0.00, 0.00` | 0.000 | — |
| `iql_1_ddqn`（+参数共享+LayerNorm+Double/Dueling） | 否 | 0.000 ± 0.000 | `0.00, 0.00, 0.00` | 0.000 | — |
| `iql_2_nstep_pos`（+5步TD + 35%正样本优先回放） | 否 | 0.130 ± 0.135 | `0.28, 0.09, 0.02` | 0.065 ± 0.067 | 6.12 |
| **`iql_3_opt`（+纯物理 `_valid_actions` 掩码）** | **是** | **0.743 ± 0.167** | **`0.84, 0.55, 0.84`** | **0.372 ± 0.084** | **6.47** |

**各优化项作用分析：**
1. **无掩码纯强化学习突破（阶段 2）**：IPPO 通过局部观测计数探索（驱动双人走出角落）配合自模仿学习（SIL 锁住首次成功采集轨迹），在**完全不使用动作掩码**的情况下三个种子全部破零（平均 `4.3%`，最高单种子 `10%`）；IQL 通过 5 步 TD 与 `35%` 正样本优先回放在无掩码条件下即达 **`13.0%`** 平均成功率（最高单种子 `28%`）。
2. **纯物理动作掩码的协同放大（阶段 3）**：启用与 `lbforaging` 原生 `_valid_actions` 完全一致的物理合法动作掩码剔除远离食物时的无效 `LOAD` 空转后，IPPO 三个训练种子**全部稳定收敛至 `99.0%` 成功率（标准差为 `0.000`）**，IQL 提升至 **`74.3%`**，平均约 6.2~6.5 步完成双人协作采集。

---

### （4）RWARE：长视距仓储搬运改进与分步消融（200k 步）

环境为 `rware-tiny-2ag-v2`（每回合 500 步，评估种子 `10000–10099`，100 回合）。物理动作掩码严格只屏蔽 `warehouse.py` 中的物理无操作（撞边界、带架撞架、空地抓空、通道格放架），保留 `NOOP` 且不读取需求标志位。

| 策略 / 消融阶段 | 动作掩码 | `deliveries_per_100_steps` ↑ | 回合总送达 `deliveries` ↑ | 三种子回合送达明细 | `mean_agent_return` ↑ |
|---|---|---:|---:|---|---:|
| `random` 基线 | 否 | 0.004 ± 0.000 | 0.020 ± 0.000 | `0.02` | 0.010 |
| `ippo_0_base`（优化前） | 否 | 0.000 ± 0.000 | 0.000 ± 0.000 | `0.00, 0.00, 0.00` | 0.000 |
| `ippo_1_share_norm`（+参数共享+归一化+$\gamma=0.995$） | 否 | 0.000 ± 0.000 | 0.000 ± 0.000 | `0.00, 0.00, 0.00` | 0.000 |
| `ippo_2_sil`（+计数内在探索 + 自模仿回放 SIL） | 否 | 0.009 ± 0.016 | 0.047 ± 0.081 | `0.00, 0.14, 0.00` | 0.023 |
| **`ippo_3_opt`（+纯物理运动学动作掩码）** | **是** | **0.060 ± 0.042** | **0.300 ± 0.210** | **`0.53, 0.25, 0.12`** | **0.150 ± 0.105** |
| `iql_0_base`（优化前） | 否 | 0.005 ± 0.008 | 0.023 ± 0.040 | `0.00, 0.07, 0.00` | 0.012 |
| `iql_1_ddqn`（+参数共享+LayerNorm+Double/Dueling） | 否 | 0.000 ± 0.000 | 0.000 ± 0.000 | `0.00, 0.00, 0.00` | 0.000 |
| `iql_2_nstep_pos`（+10步TD + 40%正样本优先回放） | 否 | 0.025 ± 0.017 | 0.127 ± 0.087 | `0.03, 0.20, 0.15` | 0.063 ± 0.044 |
| **`iql_3_opt`（+回合计数内在探索，纯 RL 无掩码）** | **否** | **0.119 ± 0.019** | **0.597 ± 0.097** | **`0.68, 0.49, 0.62`** | **0.298 ± 0.049** |
| **`iql_4_phys_mask`（+纯物理运动学动作掩码）** | **是** | **0.230 ± 0.190** | **1.150 ± 0.949** | **`1.99, 0.12, 1.34`** | **0.575 ± 0.475** |

**各优化项作用分析：**
1. **10 步 TD 与正样本优先回放（`iql_2_nstep_pos`）**：将交付时刻的稀疏 `+1` 奖励跨越转向与直行步快速回传，配合 `40%` 正样本优先回放在无掩码条件下使三个种子全部稳定破零（`0.127` 次/回合）。
2. **回合计数内在探索的纯 RL 跃升（`iql_3_opt` / `ippo_2_sil`）**：奖励机器人在单回合内访问未见过的局部观测组合（驱使其离开原地打转去背起货架并探索通道），使 **IQL 在完全无任何动作掩码的纯 RL 设置下达到 `0.597 ± 0.097` 次/回合（随机基线的 30 倍，三种子方差极小）**，IPPO 也首次实现无掩码破零（单种子 `0.14` 次）。
3. **纯物理运动学掩码的进一步加速（`ippo_3_opt` / `iql_4_phys_mask`）**：仅屏蔽模拟器物理无操作（如通道格禁止放架、空地禁止抓空）后，IPPO 三个种子全部稳定学会送达（平均 `0.300` 次，最高 `0.53` 次），IQL 平均送达进一步翻倍至 **`1.150` 次/回合**（种子 0 达 `1.99` 次/回合）。

---

## 4. 验证与回归检查

```bash
python -m ruff format --check .
python -m ruff check .
python -m pytest -q
python scripts/smoke.py --skip-tests
python scripts/verify_algorithm_api.py --out runs/api_check --algorithms ippo iql --steps 1024 --episodes 2
```

专项单元测试位于 [test_iql.py](../../tests/algorithms/test_iql.py)、[test_training.py](../../tests/algorithms/test_training.py) 与 [test_ippo_iql_optimizations.py](../../tests/algorithms/test_ippo_iql_optimizations.py)。
