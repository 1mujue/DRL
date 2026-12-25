"""A nearest-food baseline for LBF vector observations."""

from lbforaging.foraging.environment import Action

STEPS = {
    Action.NORTH: (-1, 0),
    Action.SOUTH: (1, 0),
    Action.WEST: (0, -1),
    Action.EAST: (0, 1),
}


def distance(first, second):
    return sum(abs(a - b) for a, b in zip(first, second, strict=True))


def lbf_actions(env, observations):
    simulator = env.base.unwrapped
    if simulator._grid_observation:
        raise ValueError("The LBF rule baseline requires vector observations")

    food_end = 3 * simulator.max_num_food
    player_width = 3 if simulator._observe_agent_levels else 2
    actions = {}
    for agent in env.agents:
        size = env.base.observation_space[0].shape[0]
        obs = observations[agent][:size]
        foods = {
            (row, column)
            for row, column, level in obs[:food_end].reshape(-1, 3)
            if row >= 0 and column >= 0 and level > 0
        }
        if not foods:
            actions[agent] = Action.NONE.value
            continue

        players = obs[food_end:].reshape(-1, player_width)
        position = tuple(players[0, :2])
        target = min(foods, key=lambda cell: (distance(position, cell), cell))
        if distance(position, target) == 1:
            actions[agent] = Action.LOAD.value
            continue

        occupied = {tuple(player[:2]) for player in players[1:]} | foods
        choices = []
        for action, (dy, dx) in STEPS.items():
            cell = (position[0] + dy, position[1] + dx)
            if min(cell) >= 0 and cell not in occupied:
                choices.append((distance(cell, target), action.value))
        actions[agent] = min(choices)[1] if choices else Action.NONE.value
    return actions
