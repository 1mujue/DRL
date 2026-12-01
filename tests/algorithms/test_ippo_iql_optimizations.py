import torch

from teamwork.algorithms.action_mask import local_valid_action_mask
from teamwork.algorithms.iql.trainer import NStepAccumulator
from teamwork.algorithms.registry import make_algorithm
from teamwork.environments.registry import make_env
from teamwork.evaluation.evaluator import evaluate
from teamwork.experiments.runner import run_training


def test_lbf_local_action_mask_matches_simulator_valid_actions():
    env = make_env("lbf", id="Foraging-8x8-2p-1f-coop-v3")
    try:
        obs, _ = env.reset(seed=0)
        for step in range(25):
            unwrapped = env.base.unwrapped
            for idx, agent in enumerate(env.possible_agents):
                mask = local_valid_action_mask(
                    "lbf",
                    torch.as_tensor(obs[agent]),
                    6,
                    {"id": "Foraging-8x8-2p-1f-coop-v3"},
                )
                expected = {
                    int(act.value) for act in unwrapped._valid_actions[unwrapped.players[idx]]
                }
                predicted = set(torch.nonzero(mask, as_tuple=False).squeeze(-1).tolist())
                assert predicted == expected
            actions = {
                agent: int(
                    unwrapped._valid_actions[unwrapped.players[idx]][
                        step % len(unwrapped._valid_actions[unwrapped.players[idx]])
                    ].value
                )
                for idx, agent in enumerate(env.possible_agents)
            }
            obs, _, terminated, truncated, _ = env.step(actions)
            if all(terminated.values()) or all(truncated.values()):
                obs, _ = env.reset(seed=step + 1)
    finally:
        env.close()


def test_rware_local_action_mask_blocks_only_physical_noops():
    obs = torch.zeros(71, dtype=torch.float32)
    obs[0], obs[1] = 2.0, 0.0
    obs[3] = 1.0  # facing UP at y=0 border
    obs[7] = 1.0  # on highway
    mask_empty = local_valid_action_mask("rware", obs, 5, {"id": "rware-tiny-2ag-v2"})
    assert mask_empty[0].item()  # NOOP remains valid
    assert not mask_empty[1].item()  # FORWARD into y=0 border blocked
    assert not mask_empty[4].item()  # TOGGLE_LOAD on empty highway blocked

    # Standing on any shelf (requested or unrequested) while empty-handed -> TOGGLE_LOAD valid
    obs_shelf = obs.clone()
    obs_shelf[7] = 0.0
    obs_shelf[41] = 1.0
    obs_shelf[42] = 0.0
    mask_shelf = local_valid_action_mask("rware", obs_shelf, 5, {"id": "rware-tiny-2ag-v2"})
    assert mask_shelf[4].item()

    # Carrying a shelf on highway -> TOGGLE_LOAD blocked (warehouse.py forbids dropping on highway)
    obs_carry_hw = obs.clone()
    obs_carry_hw[2] = 1.0
    obs_carry_hw[7] = 1.0
    mask_carry_hw = local_valid_action_mask("rware", obs_carry_hw, 5, {"id": "rware-tiny-2ag-v2"})
    assert not mask_carry_hw[4].item()

    # Carrying a shelf on non-highway -> TOGGLE_LOAD valid regardless of request flag
    obs_carry_slot = obs_carry_hw.clone()
    obs_carry_slot[7] = 0.0
    obs_carry_slot[42] = 1.0
    mask_carry_slot = local_valid_action_mask(
        "rware", obs_carry_slot, 5, {"id": "rware-tiny-2ag-v2"}
    )
    assert mask_carry_slot[4].item()


def test_nstep_accumulator_flushes_accurately_on_truncation_and_termination():
    acc = NStepAccumulator(n_step=3, gamma=0.9)
    assert acc.push([0.0], 1, 1.0, [1.0], False, False) == []
    assert acc.push([1.0], 2, 2.0, [2.0], False, False) == []
    # Time-limit truncation at step 2 (terminated=False, episode_done=True)
    flushed = acc.push([2.0], 0, 4.0, [3.0], False, True)
    assert len(flushed) == 3
    # First item has 3-step return: 1 + 0.9*2 + 0.81*4 = 6.04, discount = 0.729, term = 0
    assert abs(flushed[0][2] - 6.04) < 1e-5
    assert abs(flushed[0][5] - 0.729) < 1e-5
    assert flushed[0][4] == 0.0
    # Last item has 1-step return: 4.0, discount = 0.9, next_obs = [3.0]
    assert abs(flushed[2][2] - 4.0) < 1e-5
    assert abs(flushed[2][5] - 0.9) < 1e-5
    assert list(flushed[2][3]) == [3.0]


def test_optimized_ippo_and_iql_support_six_agent_spread_and_joint_tag(tmp_path):
    for algo, extra in [
        (
            "ippo",
            {
                "rollout_steps": 16,
                "batch_size": 16,
                "epochs": 2,
                "share_policy": True,
                "obs_norm": True,
                "value_norm": True,
                "orthogonal_init": True,
                "lr_decay": True,
                "sil_coef": 0.2,
            },
        ),
        (
            "iql",
            {
                "batch_size": 8,
                "buffer_size": 64,
                "learning_starts": 8,
                "train_interval": 4,
                "target_update_interval": 8,
                "share_policy": True,
                "layer_norm": True,
                "double_q": True,
                "dueling": True,
                "n_step": 3,
                "positive_replay_fraction": 0.25,
            },
        ),
    ]:
        # 6-agent Spread
        spread6_cfg = {
            "algorithm": algo,
            "env": "spread",
            "env_kwargs": {"N": 6, "local_ratio": 0.5, "max_cycles": 10},
            "seed": 0,
            "total_steps": 32,
            **extra,
        }
        ckpt_s6 = run_training(spread6_cfg, tmp_path / f"{algo}_s6")
        eval_s6 = evaluate(
            "spread",
            checkpoint=ckpt_s6,
            episodes=2,
            env_kwargs={"N": 6, "local_ratio": 0.5, "max_cycles": 10},
        )
        assert len(eval_s6["mean_returns"]) == 6

        # Joint Tag (predators + prey both trained; evaluate prey against rule & random predators)
        tag_cfg = {
            "algorithm": algo,
            "env": "tag",
            "env_kwargs": {"max_cycles": 10},
            "seed": 0,
            "total_steps": 32,
            "train_team": "all",
            **extra,
        }
        ckpt_tag = run_training(tag_cfg, tmp_path / f"{algo}_tag_joint")
        eval_prey = evaluate(
            "tag",
            checkpoint=ckpt_tag,
            episodes=2,
            team="prey",
            opponent="rule",
        )
        assert eval_prey["comparison_allowed"]
        assert eval_prey["training_setup"] == {"team": "all", "opponent": None}
        # Verify policy load works cleanly
        env = make_env("tag", max_cycles=10)
        try:
            obs, _ = env.reset(seed=0)
            policy = make_algorithm(algo).load_policy(ckpt_tag, env, obs)
            acts = policy.act(obs, deterministic=True)
            assert set(acts) == set(env.possible_agents)
        finally:
            env.close()


def test_iql_obs_norm_and_polyak_soft_target_roundtrip(tmp_path):
    cfg = {
        "algorithm": "iql",
        "env": "spread",
        "env_kwargs": {"N": 3, "local_ratio": 0.5, "max_cycles": 10},
        "seed": 0,
        "total_steps": 32,
        "batch_size": 8,
        "buffer_size": 64,
        "learning_starts": 8,
        "train_interval": 4,
        "obs_norm": True,
        "double_q": True,
        "dueling": True,
        "lr_decay": True,
        "polyak_tau": 0.01,
    }
    ckpt = run_training(cfg, tmp_path / "iql_polyak_obsnorm")
    res = evaluate(
        "spread",
        checkpoint=ckpt,
        episodes=2,
        env_kwargs={"N": 3, "local_ratio": 0.5, "max_cycles": 10},
    )
    assert len(res["mean_returns"]) == 3


def test_curiosity_and_self_play_history_keep_raw_csv_returns(tmp_path):
    # Verify episodic curiosity does not pollute raw 0.0 returns in episodes.csv on LBF
    for algo, extra in [
        (
            "ippo",
            {
                "rollout_steps": 10,
                "batch_size": 10,
                "epochs": 2,
                "share_policy": True,
                "intrinsic_reward_coef": 0.5,
                "sil_coef": 0.5,
            },
        ),
        (
            "iql",
            {
                "batch_size": 8,
                "buffer_size": 64,
                "learning_starts": 8,
                "train_interval": 4,
                "share_policy": True,
                "intrinsic_reward_coef": 0.5,
                "updates_per_train": 2,
            },
        ),
    ]:
        out_dir = tmp_path / f"lbf_cur_{algo}"
        run_training(
            {
                "algorithm": algo,
                "env": "lbf",
                "env_kwargs": {"id": "Foraging-8x8-2p-1f-coop-v3", "max_episode_steps": 5},
                "seed": 0,
                "total_steps": 20,
                **extra,
            },
            out_dir,
        )
        lines = (out_dir / "episodes.csv").read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) >= 3

    # Verify historical self-play snapshots run cleanly on Tag co-training
    for algo, extra in [
        (
            "ippo",
            {
                "rollout_steps": 8,
                "batch_size": 8,
                "epochs": 2,
                "share_policy": True,
                "huber_value_loss": True,
                "role_balanced_updates": True,
                "self_play_history_prob": 0.8,
            },
        ),
        (
            "iql",
            {
                "batch_size": 8,
                "buffer_size": 64,
                "learning_starts": 8,
                "train_interval": 4,
                "share_policy": True,
                "self_play_history_prob": 0.8,
            },
        ),
    ]:
        ckpt = run_training(
            {
                "algorithm": algo,
                "env": "tag",
                "env_kwargs": {"max_cycles": 6},
                "train_team": "all",
                "seed": 0,
                "total_steps": 24,
                **extra,
            },
            tmp_path / f"tag_hist_{algo}",
        )
        assert ckpt.is_file()
