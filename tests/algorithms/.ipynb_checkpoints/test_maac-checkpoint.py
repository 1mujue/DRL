import torch

from teamwork.algorithms.maac import trainer as maac_trainer
from teamwork.algorithms.registry import available_algorithms, make_algorithm


def test_registered():
    assert "maac" in available_algorithms()
    assert make_algorithm("maac").__class__.__name__ == "MAACAlgorithm"


def test_attention_critic_shape():
    names = ["a0", "a1", "a2"]
    obs_dim, n_actions, batch_size = 6, 4, 8
    obs_dims = {a: obs_dim for a in names}
    n_acts = {a: n_actions for a in names}

    critic = maac_trainer.AttentionCritic(
        0,
        names,
        obs_dims,
        n_acts,
        embed_dim=16,
        n_heads=4,
        hidden=32,
    )

    obs = {
        a: torch.randn(batch_size, obs_dim)
        for a in names
    }
    actions = {
        a: torch.nn.functional.one_hot(
            torch.randint(0, n_actions, (batch_size,)),
            num_classes=n_actions,
        ).float()
        for a in names
    }

    q = critic(obs, actions, names)
    assert q.shape == (batch_size,)


def test_update_step_runs():
    names = ["a0", "a1", "a2"]
    obs_dim, n_actions, batch_size = 6, 4, 16
    obs_dims = {a: obs_dim for a in names}
    n_acts = {a: n_actions for a in names}

    actors = {
        a: maac_trainer.MAACActor(obs_dim, n_actions, 16)
        for a in names
    }
    critics = {
        a: maac_trainer.AttentionCritic(
            i, names, obs_dims, n_acts,
            embed_dim=16, n_heads=4, hidden=32,
        )
        for i, a in enumerate(names)
    }
    target_actors = {
        a: maac_trainer.MAACActor(obs_dim, n_actions, 16)
        for a in names
    }
    target_critics = {
        a: maac_trainer.AttentionCritic(
            i, names, obs_dims, n_acts,
            embed_dim=16, n_heads=4, hidden=32,
        )
        for i, a in enumerate(names)
    }

    for a in names:
        target_actors[a].load_state_dict(actors[a].state_dict())
        target_critics[a].load_state_dict(critics[a].state_dict())

    opts_actor = {
        a: torch.optim.Adam(actors[a].parameters(), lr=1e-3)
        for a in names
    }
    opts_critic = {
        a: torch.optim.Adam(critics[a].parameters(), lr=1e-3)
        for a in names
    }

    batch = {
        "obs": {
            a: torch.randn(batch_size, obs_dim)
            for a in names
        },
        "act": {
            a: torch.randint(0, n_actions, (batch_size,))
            for a in names
        },
        "rew": torch.randn(batch_size, len(names)),
        "next_obs": {
            a: torch.randn(batch_size, obs_dim)
            for a in names
        },
        "term": torch.zeros(batch_size),
    }

    cfg = {
        "_names": names,
        "_n_acts": n_acts,
        "gamma": 0.99,
        "tau": 0.005,
        "alpha": 0.05,
    }

    stats = maac_trainer.maac_update(
        actors,
        critics,
        target_actors,
        target_critics,
        opts_actor,
        opts_critic,
        batch,
        cfg,
    )

    assert stats