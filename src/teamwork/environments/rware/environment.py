"""RWARE configuration, episode boundaries, and delivery snapshots."""

import numpy as np

from ..adapters.gym_tuple import TupleParallel


class RWAREEnvironment(TupleParallel):
    package = "rware"
    family = "rware"
    default_id = "rware-tiny-2ag-v2"

    @staticmethod
    def gym_options(kwargs):
        if isinstance(kwargs.get("reward_type"), str):
            from rware.warehouse import RewardType

            kwargs["reward_type"] = RewardType[kwargs["reward_type"].upper()]
        return kwargs

    def center_request_index(self):
        base = self.base.unwrapped
        side = 2 * base.sensor_range + 1
        stride = 7 + base.msg_bits
        width = 8 + side * side * stride
        if not base.fast_obs or base.image_obs or base.image_dict_obs or any(
            obs.size != width for obs in self._obs.values()
        ):
            raise ValueError("RWARE task action mask requires standard vector observations")
        return 8 + (side * side // 2) * stride + stride - 1

    def navigation_layout(self):
        """Expose the static floor plan and sensor layout for policy features."""
        base = self.base.unwrapped
        height, width = base.grid_size
        return {
            "height": int(height),
            "width": int(width),
            "goals": [[int(x), int(y)] for x, y in base.goals],
            "highway": [[bool(base._is_highway(x, y)) for x in range(width)] for y in range(height)],
            "normalized": bool(base.normalised_coordinates),
            "center_request": self.center_request_index(),
        }

    def task_action_availability(self):
        """Use only the robot's own load bit and center sensor to gate loading."""
        from rware.warehouse import Action

        center_request = self.center_request_index()
        available = np.ones((len(self.possible_agents), len(Action)), dtype=bool)
        for i, name in enumerate(self.possible_agents):
            obs = self._obs[name]
            carrying, on_highway, requested_here = bool(obs[2]), bool(obs[7]), bool(obs[center_request])
            can_toggle = not on_highway and not requested_here if carrying else requested_here
            available[i, Action.TOGGLE_LOAD.value] = can_toggle
        return available

    def episode_end(self, terminated, truncated):
        base = self.base.unwrapped
        if terminated and base.max_steps and base._cur_steps >= base.max_steps:
            return False, True
        return terminated, truncated

    def task_snapshot(self):
        reward_type = self.base.unwrapped.reward_type.name
        if reward_type == "TWO_STAGE":
            raise ValueError("RWARE metrics v1 require INDIVIDUAL or GLOBAL rewards")
        # RWARE 2.0 counts deliveries by summing individual or averaging global rewards.
        deliveries = (
            self._last_rewards.mean() if reward_type == "GLOBAL" else self._last_rewards.sum()
        )
        return {"deliveries_this_step": float(deliveries), "reward_type": reward_type}
