"""Pure local-observation physical action masks for discrete benchmarks.

Computes action validity strictly from each agent's own local observation vector
and static environment configuration, masking ONLY actions that are physical
no-ops in the underlying simulator (without domain heuristics or reading
simulator internals / global state). Disabled by default (`local_action_mask=False`).
"""

import re

import torch

_LBF_ID_PATTERN = re.compile(r"(\d+)x(\d+)-(\d+)p-(\d+)f")


def parse_lbf_shape(env_kwargs):
    env_id = (env_kwargs or {}).get("id", "Foraging-8x8-2p-1f-coop-v3")
    match = _LBF_ID_PATTERN.search(str(env_id))
    if not match:
        return None
    rows, cols, players, foods = (int(group) for group in match.groups())
    return rows, cols, players, foods


def _lbf_mask(obs: torch.Tensor, n_actions: int, env_kwargs: dict | None) -> torch.Tensor:
    shape_info = parse_lbf_shape(env_kwargs)
    if n_actions != 6 or shape_info is None:
        return torch.ones((*obs.shape[:-1], n_actions), dtype=torch.bool, device=obs.device)
    rows, cols, players, foods = shape_info
    if obs.shape[-1] != 3 * (foods + players):
        return torch.ones((*obs.shape[:-1], n_actions), dtype=torch.bool, device=obs.device)

    flat = obs.reshape(-1, obs.shape[-1])
    batch = flat.shape[0]
    mask = torch.ones((batch, 6), dtype=torch.bool, device=obs.device)

    sy = flat[:, 3 * foods]
    sx = flat[:, 3 * foods + 1]
    mask[:, 1] = sy > 0.5
    mask[:, 2] = sy < rows - 1.5
    mask[:, 3] = sx > 0.5
    mask[:, 4] = sx < cols - 1.5

    can_load = torch.zeros(batch, dtype=torch.bool, device=obs.device)
    for k in range(foods):
        fy = flat[:, 3 * k]
        fx = flat[:, 3 * k + 1]
        flvl = flat[:, 3 * k + 2]
        visible = flvl > 0.5
        dy = sy - fy
        dx = sx - fx
        manhattan = dy.abs() + dx.abs()
        can_load |= visible & (manhattan > 0.5) & (manhattan < 1.5)
        mask[:, 1] &= ~(visible & (dx.abs() < 0.5) & ((sy - 1.0 - fy).abs() < 0.5))
        mask[:, 2] &= ~(visible & (dx.abs() < 0.5) & ((sy + 1.0 - fy).abs() < 0.5))
        mask[:, 3] &= ~(visible & (dy.abs() < 0.5) & ((sx - 1.0 - fx).abs() < 0.5))
        mask[:, 4] &= ~(visible & (dy.abs() < 0.5) & ((sx + 1.0 - fx).abs() < 0.5))

    for p in range(foods + 1, foods + players):
        py = flat[:, 3 * p]
        px = flat[:, 3 * p + 1]
        plvl = flat[:, 3 * p + 2]
        visible = plvl > 0.5
        dy = sy - py
        dx = sx - px
        mask[:, 1] &= ~(visible & (dx.abs() < 0.5) & ((sy - 1.0 - py).abs() < 0.5))
        mask[:, 2] &= ~(visible & (dx.abs() < 0.5) & ((sy + 1.0 - py).abs() < 0.5))
        mask[:, 3] &= ~(visible & (dy.abs() < 0.5) & ((sx - 1.0 - px).abs() < 0.5))
        mask[:, 4] &= ~(visible & (dy.abs() < 0.5) & ((sx + 1.0 - px).abs() < 0.5))

    mask[:, 5] = can_load
    mask[:, 0] = True
    return mask.reshape((*obs.shape[:-1], 6))


def _rware_grid_shape(env_kwargs: dict | None) -> tuple[int, int] | None:
    env_id = str((env_kwargs or {}).get("id", "rware-tiny-2ag-v2")).lower()
    if "tiny" in env_id:
        return 11, 10
    return None


def _rware_mask(obs: torch.Tensor, n_actions: int, env_kwargs: dict | None = None) -> torch.Tensor:
    """Mask only physically non-executable RWARE actions per warehouse.py kinematics:
    - FORWARD blocked when facing map border or carrying a shelf into another shelf.
    - TOGGLE_LOAD valid only when standing on a shelf (empty-handed) or on non-highway (carrying).
    - NOOP, LEFT, RIGHT remain always valid.
    """
    if n_actions != 5 or obs.shape[-1] != 71:
        return torch.ones((*obs.shape[:-1], n_actions), dtype=torch.bool, device=obs.device)

    flat = obs.reshape(-1, 71)
    batch = flat.shape[0]
    mask = torch.ones((batch, 5), dtype=torch.bool, device=obs.device)

    x = flat[:, 0]
    y = flat[:, 1]
    carrying = flat[:, 2] > 0.5
    dir_up = flat[:, 3] > 0.5
    dir_down = flat[:, 4] > 0.5
    dir_left = flat[:, 5] > 0.5
    dir_right = flat[:, 6] > 0.5
    on_highway = flat[:, 7] > 0.5
    center_shelf = flat[:, 41] > 0.5

    front_blocked_shelf = (
        (dir_up & (flat[:, 15 + 5] > 0.5) & ~(flat[:, 15] > 0.5))
        | (dir_down & (flat[:, 57 + 5] > 0.5) & ~(flat[:, 57] > 0.5))
        | (dir_left & (flat[:, 29 + 5] > 0.5) & ~(flat[:, 29] > 0.5))
        | (dir_right & (flat[:, 43 + 5] > 0.5) & ~(flat[:, 43] > 0.5))
    )
    border_blocked = (dir_up & (y < 0.5)) | (dir_left & (x < 0.5))
    shape = _rware_grid_shape(env_kwargs)
    if shape is not None:
        rows, cols = shape
        border_blocked = (
            border_blocked | (dir_down & (y > rows - 1.5)) | (dir_right & (x > cols - 1.5))
        )

    can_toggle = ((~carrying) & center_shelf) | (carrying & (~on_highway))
    mask[:, 0] = True
    mask[:, 1] = ~(border_blocked | (carrying & front_blocked_shelf))
    mask[:, 4] = can_toggle
    return mask.reshape((*obs.shape[:-1], 5))


def local_valid_action_mask(
    env_name: str | None,
    obs: torch.Tensor,
    n_actions: int,
    env_kwargs: dict | None = None,
) -> torch.Tensor:
    if env_name == "lbf":
        return _lbf_mask(obs, n_actions, env_kwargs)
    if env_name == "rware":
        return _rware_mask(obs, n_actions, env_kwargs)
    return torch.ones((*obs.shape[:-1], n_actions), dtype=torch.bool, device=obs.device)
