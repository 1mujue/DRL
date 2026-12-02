# QTRAN-base 与 QPLEX

## 方法

评估时，QTRAN 和 QPLEX 都让每个智能体用自己的 Q 值给动作打分，再选分数最高的动作。它们共用 QMIX 的局部 Q 网络、按回合保存的经验和目标网络更新。两者的区别在于训练时怎么计算整个团队的 Q 值，代码在各自的 `learner.py`。默认共用一个 GRU，输入还包括上一步动作和智能体 ID，并使用 Double Q。

- **QTRAN-base** 训练一个集中式联合 Q 和状态偏置。在局部贪心动作上约束等式，在采样动作上惩罚非最优约束的负残差。`updates.csv` 记录 `td_loss`、`opt_loss`、`nopt_loss`。参考 [QTRAN 论文](https://proceedings.mlr.press/v97/son19a.html)。
- **QPLEX** 使用状态条件的正仿射变换和多头正权重，分别混合局部价值与动作优势。局部贪心时优势为零，其他动作的优势非正。参考 [论文第 4 节](https://arxiv.org/html/2008.01062)与[作者实现](https://github.com/wjh720/QPLEX)。

默认合作场景是 Spread。用 `--env lbf` 或 `--env rware` 选择其他合作场景。训练按 `reward_aggregation: mean` 使用个体奖励均值，原始个体回报仍用于日志及公共评估。正式横向比较时核对各方法的奖励聚合方式。Tag 通过下文的自我对局配置训练追捕和逃避双方。当前检查点支持推理和公共评估。

## 训练与评估

### QPLEX 梯度消融

`configs/algorithms/qplex.yaml` 的 `gradient_mode` 默认为 `dueling`。将它设为 `dmaq` 可复现作者 DMAQ 中的梯度路径：价值支路使用已执行动作的局部 Q，缩放后的优势差停止梯度，混合权重仍从优势项接收梯度。两种模式采用代数等价的联合价值公式。项目内的网络、优化器和采样均使用原配置。 [作者的 DMAQ mixer](https://github.com/wjh720/QPLEX/blob/master/pymarl-master/src/modules/mixers/dmaq_general.py)

可以在 `config.json`、`training_contract.json` 和模型文件里查到实际采用的梯度模式。要比较两种模式，复制两份配置，只改 `gradient_mode`。保持场景、动作屏蔽、训练种子、评估种子和步数相同，再按相同训练种子对照。

专项用例覆盖 QPLEX 的前向值、合法动作掩码和反向梯度，以及 QTRAN-base 的最优约束、非最优约束、截断 bootstrap 和损失加权。在项目根目录执行 `python -m pytest -q tests/algorithms/test_qtran_qplex.py`。

### LBF 动作屏蔽对照

可在算法 YAML 中加入 `mask_unavailable_actions: true`，然后使用 `--env lbf`。这个实验选项适用于 QTRAN、QPLEX 和 QMIX，默认关闭。启用后，探索、贪心动作、回放中的目标动作及 QPLEX 的局部最大 Q 都依据当前可执行动作。掩码取自 LBF 2.0 提供给每个玩家的可执行动作，仍由各自的局部 Q 选择动作。

公共 `evaluate --checkpoint` 按保存的配置自动使用屏蔽。独立调用 `load_policy` 时需要提供该策略实际交互的 LBF 环境。报告实验时标明是否启用该选项，按同一环境配置、预算和种子做消融对照。

### LBF 改进配置

- **QTRAN 成功回放**使用 [qtran/lbf_positive_replay.yaml](../../configs/algorithms/qtran/lbf_positive_replay.yaml)。额外保留最近 64 个有正奖励的任务终止回合，每批最多先抽 2 个，其余从普通回放均匀抽取。一个批次内的同一回合只使用一次。日志记录保留与实际抽中的成功回合数。
- **带示范的 QPLEX**使用 [qplex/lbf_guided.yaml](../../configs/algorithms/qplex/lbf_guided.yaml)。在默认两人一食物 LBF 中，每 10 回合使用一次联合规则策略采集，示范步计入训练预算。局部 Q 网络同时接受 TD 更新和成功回合的动作监督。评估使用模型的局部贪心动作和 LBF 动作屏蔽。

在项目根目录运行，对种子 `0、1、2` 使用各自的新目录：

```bash
python -m teamwork.cli train \
  --config configs/algorithms/qtran/lbf_positive_replay.yaml --seed 0 --out runs/qtran_lbf_retained_s0
python -m teamwork.cli train \
  --config configs/algorithms/qplex/lbf_guided.yaml --seed 0 --out runs/qplex_lbf_guided_s0
```

带示范的 QPLEX 每 1 万步保存 checkpoint。用验证种子 `30000–30199` 在预先指定的步数节点选出跨训练种子平均采集成功率最高的一个共同步数，平局取较早节点。再用独立种子 `60000–60199` 评估该节点与同预算的基线。报告注明示范频率和动作监督权重。评估 JSON 会记录训练变体，`compare` 会拒绝混合汇总同一算法的不同变体。

#### 已完成的 LBF 对照

三次独立训练使用种子 `0、1、2`。表中的每个数值来自相同的 200 个独立评估种子 `60000–60199`。基线和改进都使用动作屏蔽。

| 算法和评估步数 | 基线成功次数 | 改进后成功次数 |
|---|---:|---:|
| QTRAN，100,000 | 34、5、13 | 144、39、125 |
| QPLEX，30,000 | 0、0、0 | 129、120、94 |

QTRAN 只更改成功回合的保留和抽样。QPLEX 使用带示范和动作监督的变体，按验证种子从 10,000、20,000、30,000、40,000、50,000 步中选择。三种子的验证成功次数之和在 30,000 步为 332/600，50,000 步降到 157/600。单种子诊断中，DMAQ 梯度、扩大均匀回放或单独示范均未使 QPLEX 完成采集。成功回放单项在三个 QPLEX 种子上也未获得成功。

## 验证与边界

按照 [安装指南](../guides/SETUP.md) 激活项目解释器，从仓库根目录运行。以下批量命令使用 Bash。

在相同的 Spread 场景各训练 900 个联合步。每回合最多 50 步，默认需积累 16 个回合才开始更新，因此 900 步足以检查实际更新。使用新目录，重复运行时更换 `trial`。

```bash
mkdir -p runs
trial=$(mktemp -d runs/q-decomp-smoke-XXXXXX)
for algo in qtran qplex; do
  python -m teamwork.cli train \
    --config "configs/algorithms/$algo.yaml" --steps 900 --out "$trial/$algo" || break
  head -n 3 "$trial/$algo/updates.csv"
done
```

检查两份 `updates.csv` 都有数据行，损失有限，终端显示 `updates` 大于零。然后用新模型走同一个评估入口。

```bash
for algo in qtran qplex; do
  python -m teamwork.cli evaluate \
    --checkpoint "$trial/$algo/model.pt" --episodes 5 --seed 10000 \
    --out "$trial/$algo/eval.json" || break
done
python -m teamwork.cli compare "$trial/qtran/eval.json" "$trial/qplex/eval.json" \
  --metric final_coverage --out "$trial/comparison.json" --plot "$trial/comparison.png"
```

比较成功后可用同样流程验证 LBF，只需替换为新目录、训练时加 `--env lbf`，并将比较指标改为 `food_collected_fraction`。短程测试验收训练更新、模型加载和结果格式。正式结果需要更长预算与多个训练种子。

## 四场景调优配置

下列步数用于复现各轮调优。正式比较使用[四场景统一配置](../experiments/README.md#qtran-与-qplex-四场景正式训练)，每个模型训练 50 万个联合交互步。

### 六人 Spread 的自主分工

自主分工实验从随机初始化训练。回合开始时各智能体自行选择动作。训练侧可以加团队覆盖奖励，观测侧可以给出自己和最近队友到各个地标的距离。覆盖指标、半径和物理步数沿用 Spread 协议。

自主选点对照用六个候选地标作为动作，每次调用策略时由各智能体分别选一个。环境内的局部控制器把已选地标转成原来的移动动作。多个智能体可以同时选择同一个地标，评估逐步记录这些选择。由于动作含义不同，自主选点和原生移动分别记录评估协议与对照结果。

选点模型的辅助训练可以用同一条回放中队友实际选择的地标，计算改选某个地标时的团队边际收益。训练仍保留 QTRAN 或 QPLEX 各自的联合 TD 更新。评估按各自局部 Q 选点。

复现配置见 [QTRAN 自主选点](../../configs/algorithms/qtran/spread_six_learned_goals.yaml) 和 [QPLEX 自主选点](../../configs/algorithms/qplex/spread_six_learned_goals.yaml)。每个训练种子使用 5 万联合物理步。三种子训练后分别使用 2500000–2500099 留出评估种子。

~~~bash
python -m teamwork.cli train --config "configs/algorithms/$algo/spread_six_learned_goals.yaml" --seed 0 --out "$run"
python -m teamwork.cli evaluate --checkpoint "$run/model.pt" --episodes 100 --seed 2500000 --out "$run/eval.json"
~~~

### 六人 Spread 的预分配对照

六人任务里，示范按初始几何为每个智能体选择不同地标。新配置让每个智能体从自己的完整初始观测重建这次分配，并固定负责的地标到回合结束。Q 网络只接收自己的速度和该地标的相对位置。评估依然用局部 Q 选择动作。

每 5 个回合由示范策略采集 1 个，其余回合由学习策略采集，同时用示范策略为实际到达的状态标记纠偏动作。局部控制器同时接收动作监督和原有团队 TD 更新。示范步计入 5 万联合交互步。环境奖励、动作空间、覆盖半径和评分代码沿用现有协议。需要报告该配置使用了固定分工和示范。

- [QTRAN 六人目标引导](../../configs/algorithms/qtran/spread_six_goal_guided.yaml)
- [QPLEX 六人目标引导](../../configs/algorithms/qplex/spread_six_goal_guided.yaml)

在仓库根目录复现。将 `algo` 取为 `qtran` 或 `qplex`，将训练种子取为 0、1、2，并为每次训练创建新的输出目录。

~~~bash
python -m teamwork.cli train --config "configs/algorithms/$algo/spread_six_goal_guided.yaml" --seed 0 --out "$run"
python -m teamwork.cli evaluate --checkpoint "$run/model.pt" --episodes 100 --seed 2200000 --out "$run/eval.json"
~~~

### Tag 的双方联合训练

[QTRAN 双边辅导](../../configs/algorithms/qtran/tag_self_play_coached.yaml)与 [QPLEX 双边辅导](../../configs/algorithms/qplex/tag_self_play_coached.yaml)保持 3 名追捕者、1 名逃避者、2 个障碍，均训练 50,000 个联合交互步。每一步把两个阵营的动作一同交给环境。两个阵营分别保存自己的回放、奖励、Q 网络和混合器，每局结束后各自更新。

两种配置均用预测式边界掩码保留可行的沿边动作。逃避方从短程轨迹教练得到动作监督，每 3 局用教练采集 1 局，其余对局由两队模型交互。追捕方从规则追捕动作得到辅助监督。两队继续用各自的 TD 损失更新。评估使用模型和本地边界掩码。

在仓库根目录选择 `qtran` 或 `qplex`。把 `$run` 替换成新的训练输出目录。

~~~bash
python -m teamwork.cli train --config "configs/algorithms/$algo/tag_self_play_coached.yaml" --seed 0 --out "$run"
python -m teamwork.cli evaluate --checkpoint "$run/model.pt" --team predators --opponent rule --episodes 100 --seed 2800000 --out "$run/predators-vs-rule.json"
python -m teamwork.cli evaluate --checkpoint "$run/model.pt" --team prey --opponent rule --episodes 100 --seed 2800000 --out "$run/prey-vs-rule.json"
~~~

每个模型的同一个检查点保存两队策略。省略阵营和对手参数，即可让检查点中的两队直接对局。

### Tag 单边训练对照

在双边辅导配置上加 `--team predators` 或 `--team prey` 和 `--opponent rule`，可切换为固定规则对手。`tag_self_play: true` 仍用于进入 Tag 训练器。训练只对所选阵营保存回放、计算损失和更新模型，检查点只保存这一方。另一方全程执行同一个规则策略。被训练方沿用双边配置的奖励、模型结构和辅助监督。

~~~bash
algo=qtran
for team in predators prey; do
  run="runs/tag-single-$algo-$team-s0"
  python -m teamwork.cli train --config "configs/algorithms/$algo/tag_self_play_coached.yaml" \
    --team "$team" --opponent rule --seed 0 --out "$run"
  python -m teamwork.cli evaluate --checkpoint "$run/model.pt" --team "$team" \
    --opponent rule --episodes 100 --seed 2800000 --out "$run/eval.json"
done
~~~

分别对三个训练种子运行。双边模型也用相同的阵营参数、对手和评估种子复评，以联合环境交互步为统一预算。分析两种训练方式时，按训练种子配对比较各阵营的效果。评估 JSON 会分别记录训练阵营和评估阵营。

### RWARE 交付改进

采用两人 tiny 仓库、视野半径 3 和每局 500 步。训练用规则路径收集示范，策略仍输出 RWARE 原来的五种动作。

- 装卸筛选使用机器人自己的载货和当前格观测。空载只在请求货架所在格取货。载着请求货架时继续搬运，交付后允许在存储格卸货。
- 示例里的等待动作权重为 0.2，使前进、转向和装卸在监督损失中占更大比重。
- QPLEX 的长训配置还用静态地图估计每个动作之后距交付点的剩余步数。机器人载着请求货架时，局部 Q 把这个估计作为额外输入。

[QTRAN 交付配置](../../configs/algorithms/qtran/rware_delivery.yaml) · [QPLEX 交付配置](../../configs/algorithms/qplex/rware_delivery.yaml)

~~~bash
algo=qtran
run="runs/rware-delivery-$algo-s0"
python -m teamwork.cli train --config "configs/algorithms/$algo/rware_delivery.yaml" --seed 0 --out "$run"
python -m teamwork.cli evaluate --checkpoint "$run/model.pt" --episodes 100 --seed 3200000 --out "$run/eval.json"
~~~

主要指标是每局交付件数。QTRAN 采用 5 万步配置，10 万步候选的三种子平均交付与 5 万步接近。QPLEX 采用含静态导航特征的 10 万步配置。报告时注明训练预算和视野半径。

### 其他配置

默认 Spread 配置仍为三人。两种算法分别新增六人、六目标的配置。Spread 的目标分配示范按初始的位置给六个智能体分配不同目标。示范步计入训练预算。动作监督只在示范回合后运行，确定性评估仍用局部 Q。

- [六人 QTRAN](../../configs/algorithms/qtran/spread_six.yaml) · [六人 QPLEX](../../configs/algorithms/qplex/spread_six.yaml)
- [Tag QTRAN](../../configs/algorithms/qtran/tag_self_play.yaml) · [Tag QPLEX](../../configs/algorithms/qplex/tag_self_play.yaml)
- [RWARE QTRAN 诊断配置](../../configs/algorithms/qtran/rware_teacher_diagnostic.yaml) · [RWARE QPLEX 诊断配置](../../configs/algorithms/qplex/rware_teacher_diagnostic.yaml)

Tag 自我对局让双方在同一局更新。追捕方和逃避方分别有自己的团队奖励、回放、局部控制器和混合器。一个检查点保存两队。评估默认让模型控制两队，也可用 `--team predators --opponent rule` 或 `--team prey --opponent rule` 让固定规则控制指定阵营的对手。候选配置用进度奖励加强追逃距离信号，并在逃避者靠近边界时根据本地位置与速度限制向外的动作。比较逃避结果时同时报告未被捕获比例和越界比例。可设 `tag_rule_predator_probability: 0.5`，让逃避者约在半数回合与规则追捕方练习，这些回合只更新逃避者。三种子 5 万步试验未观察到混合对手改善逃避率，预设仍用纯自我对局。

RWARE 的教练用仓库状态规划接近请求货架、搬运和归还的路径。诊断配置使用较大观测范围与前馈网络，训练数据由教练采集，局部控制器同时接受动作监督和团队 TD 更新。评估仅运行局部 Q 策略。按相同观测范围比较诊断结果。
