"""Warehouse rule baseline using local sensors and the static aisle map."""

from collections import deque
from itertools import product

import numpy as np
from rware.warehouse import Action

DIRECTIONS = ((0, -1), (0, 1), (-1, 0), (1, 0))
CLOCKWISE = (0, 3, 1, 2)


class WarehouseRulePolicy:
    def __init__(self, env):
        simulator = env.base.unwrapped
        if (
            not simulator.fast_obs
            or simulator.normalised_coordinates
            or getattr(env, "action_mode", "relative") != "relative"
        ):
            raise ValueError(
                "The RWARE rule baseline requires flattened sensors and native actions"
            )

        self.agents = tuple(env.possible_agents)
        self.aisles = {tuple(reversed(cell)) for cell in np.argwhere(simulator.highways)}
        height, width = simulator.highways.shape
        self.cells = set(product(range(width), range(height)))
        self.storage = self.cells - self.aisles
        self.goals = set(simulator.goals)
        radius = simulator.sensor_range
        self.sensor_offsets = tuple(product(range(-radius, radius + 1), repeat=2))
        self.sensor_width = 7 + simulator.msg_bits
        self.vector_size = 8 + len(self.sensor_offsets) * self.sensor_width
        self.reset()

    def reset(self):
        self.pickup_cells = dict.fromkeys(self.agents)
        self.seen = {agent: set() for agent in self.agents}

    def act(self, observations, deterministic=True):
        return {agent: self._action(agent, obs).value for agent, obs in observations.items()}

    def _action(self, agent, obs):
        if len(obs) < self.vector_size:
            raise ValueError("Unexpected RWARE flattened observation layout")
        x, y = map(int, obs[:2])
        position = (x, y)
        carrying = bool(obs[2])
        heading = int(obs[3:7].argmax())
        occupied = set()
        shelves = set()
        requested = set()
        visible = set()
        for index, (dy, dx) in enumerate(self.sensor_offsets):
            cell = (x + dx, y + dy)
            if cell not in self.cells:
                continue
            visible.add(cell)
            start = 8 + index * self.sensor_width
            end = start + self.sensor_width
            if obs[start] and cell != position:
                occupied.add(cell)
            if obs[end - 2]:
                shelves.add(cell)
                if obs[end - 1]:
                    requested.add(cell)

        if carrying:
            if position in requested:
                targets = self.goals
            else:
                if position in self.storage:
                    return Action.TOGGLE_LOAD
                targets = (visible & self.storage) - shelves
                origin = self.pickup_cells[agent]
                if origin is not None and origin not in shelves | occupied:
                    targets.add(origin)
            free = (self.aisles | targets) - (shelves - {position})
        else:
            if position in requested:
                self.pickup_cells[agent] = position
                return Action.TOGGLE_LOAD
            targets = requested - occupied
            if not targets:
                seen = self.seen[agent]
                seen.update(visible)
                targets = self.storage - seen
                if not targets:
                    seen.clear()
                    seen.update(visible)
                    targets = self.storage - seen
            free = self.cells

        step = self._next_step(position, targets - occupied, free - occupied)
        if step is None:
            return Action.NOOP
        desired = DIRECTIONS.index((step[0] - x, step[1] - y))
        turns = (CLOCKWISE.index(desired) - CLOCKWISE.index(heading)) % 4
        return (Action.FORWARD, Action.RIGHT, Action.LEFT, Action.LEFT)[turns]

    @staticmethod
    def _next_step(start, targets, free):
        if not targets:
            return None
        queue = deque([(start, None)])
        visited = {start}
        while queue:
            current, first = queue.popleft()
            if current in targets:
                return first
            for dx, dy in DIRECTIONS:
                step = (current[0] + dx, current[1] + dy)
                if step in free and step not in visited:
                    visited.add(step)
                    queue.append((step, step if first is None else first))
        return None
