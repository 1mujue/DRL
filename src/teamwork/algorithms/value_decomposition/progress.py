"""Training-only task potentials. Evaluation keeps the original task metrics."""

import numpy as np


def spread_assignment(env):
    from scipy.optimize import linear_sum_assignment

    snapshot = env.task_snapshot()
    delta = snapshot["positions"][:, None, :] - snapshot["landmarks"][None, :, :]
    distance = np.linalg.norm(delta, axis=-1)
    agents, targets = linear_sum_assignment(distance)
    return -float(distance[agents, targets].mean())


def warehouse_progress(env):
    warehouse = env.base.unwrapped
    requests = warehouse.request_queue
    # Normalize across the map. Carrying a requested shelf opens the delivery phase.
    scale = sum(warehouse.grid_size)
    scores = []
    for agent in warehouse.agents:
        if agent.carrying_shelf in warehouse.request_queue:
            distance = min(abs(agent.x - x) + abs(agent.y - y) for x, y in warehouse.goals)
            scores.append(1.0 - distance / scale)
        else:
            distance = min(
                (abs(agent.x - s.x) + abs(agent.y - s.y) for s in requests), default=scale
            )
            scores.append(-distance / scale)
    return float(np.mean(scores))


POTENTIALS = {"spread": spread_assignment, "rware": warehouse_progress}
