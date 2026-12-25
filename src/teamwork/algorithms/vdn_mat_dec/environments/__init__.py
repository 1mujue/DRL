"""Build experiment environments without changing the team registry."""

from teamwork.environments.registry import make_env as make_team_env


def make_env(name, render_mode=None, **kwargs):
    if name == "spread":
        from .spread import make_spread

        return make_spread(render_mode=render_mode, **kwargs)
    if name == "tag":
        from .tag import make_tag

        return make_tag(render_mode=render_mode, **kwargs)
    if name in {"lbf", "rware"}:
        from .grid import make_grid

        return make_grid(name, render_mode=render_mode, **kwargs)
    return make_team_env(name, render_mode=render_mode, **kwargs)
