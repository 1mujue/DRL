"""Factory for the MPE2 spread scenario."""

from ..adapters.mpe import make_mpe


def make_spread(render_mode=None, *, landmark_control=False, **kwargs):
    if type(landmark_control) is not bool:
        raise ValueError("landmark_control must be a boolean")
    if landmark_control and any(kwargs.get(key) is not None for key in (
        "radius", "num_agent_neighbors", "num_landmark_neighbors",
    )):
        raise ValueError("Spread landmark actions require full observations in landmark order")
    env = make_mpe("spread", render_mode=render_mode, **kwargs)
    if landmark_control:
        from .landmark_control import LandmarkControlSpread

        return LandmarkControlSpread(env.base)
    return env
