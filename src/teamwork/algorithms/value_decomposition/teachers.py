"""Task-specific demonstration policies used during training."""

from collections import deque

import numpy as np

from ..baselines.mpe import cardinal_action


class SpreadTeacher:
    def __init__(self, env, *, targets=None):
        self.env = env
        if targets is None:
            from scipy.optimize import linear_sum_assignment

            snapshot = env.task_snapshot()
            displacement = snapshot["positions"][:, None] - snapshot["landmarks"][None]
            _, targets = linear_sum_assignment(np.linalg.norm(displacement, axis=-1))
        self.targets = dict(zip(env.possible_agents, targets, strict=True))

    def act(self, observations):
        actions = {}
        for agent in self.env.possible_agents:
            obs = observations[agent]
            target = self.targets[agent]
            delta = obs[4 + target * 2 : 6 + target * 2]
            velocity = obs[:2]
            steering = delta - 0.3 * velocity
            actions[agent] = 0 if np.linalg.norm(steering) < 0.045 else cardinal_action(steering)
        return actions


class WarehouseTeacher:
    """Dispatch one robot along a feasible pickup, delivery and shelf-return route."""

    def __init__(self, env):
        from rware.warehouse import Action, Direction

        self.env = env
        self.warehouse = env.base.unwrapped
        self.moves = Action
        self.directions = (Direction.UP, Direction.RIGHT, Direction.DOWN, Direction.LEFT)
        self.plan = deque()
        self.active = None

    def path(self, start, goals, blocked):
        height, width = self.warehouse.grid_size
        deltas = ((0, -1), (1, 0), (0, 1), (-1, 0))
        frontier = deque([(start, ())])
        seen = {start}
        while frontier:
            pose, route = frontier.popleft()
            x, y, facing = pose
            if (x, y) in goals:
                return pose, route
            dx, dy = deltas[facing]
            for action, nxt in (
                (self.moves.FORWARD, (x + dx, y + dy, facing)),
                (self.moves.LEFT, (x, y, (facing - 1) % 4)),
                (self.moves.RIGHT, (x, y, (facing + 1) % 4)),
            ):
                nx, ny, _ = nxt
                if nxt in seen or not (0 <= nx < width and 0 <= ny < height):
                    continue
                if (nx, ny) in blocked:
                    continue
                seen.add(nxt)
                frontier.append((nxt, (*route, action)))
        return None

    def new_plan(self):
        warehouse = self.warehouse
        goals = set(warehouse.goals)
        shelves = {(item.x, item.y) for item in warehouse.shelfs}
        candidates = []
        for i, robot in enumerate(warehouse.agents):
            if robot.carrying_shelf:
                continue
            start = (robot.x, robot.y, self.directions.index(robot.dir))
            others = {(other.x, other.y) for other in warehouse.agents if other is not robot}
            for shelf in warehouse.request_queue:
                shelf_pos = (shelf.x, shelf.y)
                pickup = self.path(start, {shelf_pos}, others)
                if pickup is None:
                    continue
                pose, approach = pickup
                occupied = others | (shelves - {shelf_pos})
                delivery = self.path(pose, goals, occupied)
                if delivery is None:
                    continue
                at_goal, carry = delivery
                # Return to the shelf's original cell before picking up another request.
                put_back = self.path(at_goal, {shelf_pos}, occupied)
                if put_back is None:
                    continue
                _, back = put_back
                route = (*approach, self.moves.TOGGLE_LOAD, *carry, *back, self.moves.TOGGLE_LOAD)
                candidates.append((len(approach) + len(carry), i, route))
        if candidates:
            _, i, route = min(candidates, key=lambda item: (item[0], item[1]))
            self.active = self.env.possible_agents[i]
            self.plan.extend(route)

    def act(self, observations):
        if not self.plan:
            self.new_plan()
        actions = dict.fromkeys(self.env.possible_agents, self.moves.NOOP.value)
        if self.plan:
            actions[self.active] = self.plan.popleft().value
        return actions


TEACHERS = {"spread": SpreadTeacher, "rware": WarehouseTeacher}
