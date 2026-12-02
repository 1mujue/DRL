"""Rotate and reflect Tag coach examples together with their actions."""

from itertools import product

import numpy as np

from .coach import MOVES

TRANSFORMS = tuple(
    np.diag(signs).astype(np.int8)[:, order]
    for order in ((0, 1), (1, 0))
    for signs in product((1, -1), repeat=2)
)


def coach_example(trajectory, labels, index):
    transform = TRANSFORMS[index % len(TRANSFORMS)]
    obs = np.asarray(trajectory["observations"])
    pairs = obs.reshape(*obs.shape[:-1], -1, 2)
    mapped = (pairs @ transform.T).reshape(obs.shape)
    moves = MOVES @ transform.T
    action_map = (moves[:, None] == MOVES[None]).all(axis=-1).argmax(axis=-1)
    labels = np.asarray(labels)
    mapped_labels = np.where(labels >= 0, action_map[labels.clip(min=0)], labels)
    example = {"observations": mapped, "actions": action_map[np.asarray(trajectory["actions"])]}
    return example, mapped_labels
