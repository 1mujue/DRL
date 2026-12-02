"""Static delivery-distance estimates for each of the original five actions."""

from collections import deque

import numpy as np
import torch

# RWARE Direction values: up, down, left, right.
DELTAS = ((0, -1), (0, 1), (-1, 0), (1, 0))
TURN_LEFT = (2, 3, 1, 0)
TURN_RIGHT = (3, 2, 0, 1)


def delivery_distances(layout):
    """Reverse shortest paths through highways, including departures from a shelf cell."""
    height = layout["height"]
    width = layout["width"]
    highway = np.asarray(layout["highway"], dtype=bool)
    max_distance = height * width * 4 + 1
    distance = np.full((height, width, 4), max_distance)
    queue = deque()
    for x, y in layout["goals"]:
        for direction in range(4):
            distance[y, x, direction] = 0
            queue.append((x, y, direction))
    while queue:
        x, y, direction = queue.popleft()
        dx, dy = DELTAS[direction]
        predecessors = [(x, y, TURN_LEFT[direction]), (x, y, TURN_RIGHT[direction])]
        if highway[y, x] and 0 <= y - dy < height and 0 <= x - dx < width:
            predecessors.append((x - dx, y - dy, direction))
        for px, py, pd in predecessors:
            if distance[py, px, pd] == max_distance:
                distance[py, px, pd] = distance[y, x, direction] + 1
                queue.append((px, py, pd))
    costs = np.empty((height, width, 4, 5), dtype=np.float32)
    for y, x, direction in np.ndindex(height, width, 4):
        dx, dy = DELTAS[direction]
        current = distance[y, x, direction]
        forward = current + 1
        if 0 <= y + dy < height and 0 <= x + dx < width and highway[y + dy, x + dx]:
            forward = distance[y + dy, x + dx, direction]
        costs[y, x, direction] = [
            current, forward, distance[y, x, TURN_LEFT[direction]],
            distance[y, x, TURN_RIGHT[direction]], current,
        ]
    return torch.from_numpy(np.clip(costs / (height + width), 0, 2))


def delivery_features(observations, layout, costs):
    width, height = layout["width"], layout["height"]
    x, y = observations[..., 0], observations[..., 1]
    if layout["normalized"]:
        x, y = x * (width - 1), y * (height - 1)
    x = x.round().long().clamp(0, width - 1)
    y = y.round().long().clamp(0, height - 1)
    facing = observations[..., 3:7].argmax(dim=-1)
    requested_load = observations[..., 2] * observations[..., layout["center_request"]]
    return costs[y, x, facing] * requested_load.unsqueeze(-1)
