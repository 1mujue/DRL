"""Keep the experimental grid policies separate from the team defaults."""

from teamwork.algorithms.baselines import baseline_actions as team_actions


def baseline_actions(env, observations, policy):
    if policy == "rule" and getattr(env, "family", None) == "lbf":
        from .lbf import lbf_actions

        return lbf_actions(env, observations)
    return team_actions(env, observations, policy)


def make_baseline_policy(name, policy, env):
    if policy not in ("rule", "random"):
        raise ValueError("Choose a random or rule baseline")
    if name == "rware" and policy == "rule":
        from .rware import WarehouseRulePolicy

        return WarehouseRulePolicy(env)
    return None
