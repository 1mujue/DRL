# MAPPO 与 QMIX 开发指南

从 YAML 的 `algorithm` 字段找到 [注册表](../src/teamwork/algorithms/registry.py)。CLI 按这个名称实例化算法，训练和加载策略分别进入对应目录的 `algorithm.py`。

| 算法 | 场景配置 | 实现 | 测试 |
|---|---|---|---|
| `mappo_ff` | [MAPPO 配置目录](../configs/algorithms/mappo/) | [接口](../src/teamwork/algorithms/mappo/algorithm.py)、[训练循环](../src/teamwork/algorithms/mappo/trainer.py)、[网络](../src/teamwork/algorithms/mappo/networks.py) | [算法](../tests/algorithms/test_mappo.py)、[场景](../tests/algorithms/test_mappo_scenarios.py) |
| `qmix` | [QMIX 配置目录](../configs/algorithms/qmix/) | [接口](../src/teamwork/algorithms/qmix/algorithm.py)、[训练循环](../src/teamwork/algorithms/qmix/trainer.py)、[参数更新](../src/teamwork/algorithms/qmix/learner.py)、[回放](../src/teamwork/algorithms/qmix/replay.py) | [算法](../tests/algorithms/test_qmix.py)、[场景](../tests/algorithms/test_qmix_scenarios.py) |

场景条件写在 `env` 和 `env_kwargs` 中。做三人 Spread 正式对比时选择两个目录里的 `spread.yaml`。顶层 `mappo.yaml` 是保留个体训练奖励的独立配置。

改动后先用对应算法的测试检查更新和策略加载，再按 [快速开始](../README.md#mappo-与-qmix-快速开始) 跑 CLI。训练使用新的 `--out` 目录，评估用该次运行返回的检查点，指标口径见 [实验协议](EXPERIMENTS.md)。

前后对比数据、优化取舍、Tag 逃避方对照与复现实验命令见 [MAPPO 与 QMIX 实验结果](MAPPO_QMIX_RESULTS.md)。
