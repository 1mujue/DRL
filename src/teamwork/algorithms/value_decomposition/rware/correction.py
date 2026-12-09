"""Training-only corrections for live warehouse trajectories."""

from ..teachers import WarehouseTeacher


class WarehouseCorrection(WarehouseTeacher):
    """Recover an interrupted pickup, delivery, or return from the current state."""

    def __init__(self, env):
        super().__init__(env)
        self.homes = {shelf.id: (shelf.x, shelf.y) for shelf in self.warehouse.shelfs}

    def carrying_action(self, robot, occupied):
        warehouse = self.warehouse
        shelf = robot.carrying_shelf
        start = (robot.x, robot.y, self.directions.index(robot.dir))
        if shelf in warehouse.request_queue:
            goals = set(warehouse.goals)
        else:
            home = self.homes[shelf.id]
            if home not in occupied:
                goals = {home}
            else:
                goals = {
                    xy for xy in self.homes.values() if xy not in occupied
                }
        route = self.path(start, goals, occupied)
        if route is None:
            return None
        _, moves = route
        return moves[0] if moves else self.moves.TOGGLE_LOAD

    def act(self, observations):
        warehouse = self.warehouse
        carriers = [r for r in warehouse.agents if r.carrying_shelf is not None]
        if not carriers:
            self.active = None
            self.plan.clear()
            return super().act(observations)
        actions = dict.fromkeys(self.env.possible_agents, self.moves.NOOP.value)
        for device, robot in zip(self.env.possible_agents, warehouse.agents, strict=True):
            if robot.carrying_shelf is None:
                continue
            occupied = {(r.x, r.y) for r in warehouse.agents if r is not robot}
            occupied.update(
                (s.x, s.y) for s in warehouse.shelfs if s is not robot.carrying_shelf
            )
            step = self.carrying_action(robot, occupied)
            if step is not None:
                actions[device] = step.value
                break
        return actions
