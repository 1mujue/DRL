"""Move toward the closest landmark in the agent's observations."""

import numpy as np

from ..mpe import cardinal_action


def spread_actions(env, observations):
    metadata = env.policy_metadata
    n_landmarks = metadata["landmark_count"]
    target_mode = metadata.get("landmark_control") or metadata.get("action_mode") == "landmark"
    actions = {}
    for agent in env.agents:
        obs = observations[agent]
        candidates = obs[4 : 4 + 2 * n_landmarks].reshape(-1, 2)
        nearest = int(np.argmin(np.linalg.norm(candidates, axis=1)))
        actions[agent] = nearest if target_mode else cardinal_action(candidates[nearest])
    return actions
