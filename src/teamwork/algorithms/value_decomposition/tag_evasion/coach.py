"""Simulated evasion rollouts for a training-only Tag coach."""

import numpy as np

MOVES = np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]], dtype=float)


class EvasionCoach:
    def __init__(self, env, *, horizon=12, beam_width=12):
        self.world = env.unwrapped.world
        self.agents = self.world.agents
        self.landmarks = np.asarray([item.state.p_pos for item in self.world.landmarks])
        sizes = np.asarray([item.size for item in self.world.entities])
        count = len(self.agents)
        self.radius = sizes[:count, None] + sizes[None]
        self.radius[np.arange(count), np.arange(count)] = -1
        self.accel = np.array([a.accel for a in self.agents], float)[None, :, None]
        self.max_speed = np.array([a.max_speed for a in self.agents], float)[None, :, None]
        self.horizon = horizon
        self.beam_width = beam_width

    def step(self, pos, vel, movement):
        world = self.world
        obstacles = np.broadcast_to(self.landmarks, (len(pos), *self.landmarks.shape))
        entities = np.concatenate((pos, obstacles), axis=1)
        diff = pos[:, :, None, :] - entities[:, None, :, :]
        distance = np.maximum(np.linalg.norm(diff, axis=-1), 1e-12)
        penetration = world.contact_margin * np.logaddexp(
            0, (self.radius - distance) / world.contact_margin,
        )
        force = world.contact_force * (diff * (penetration / distance)[..., None]).sum(axis=-2)
        new_pos = pos + vel * world.dt
        new_vel = (1-world.damping) * vel + world.dt * (self.accel * movement + force)
        new_vel *= self.max_speed / np.maximum(
            self.max_speed, np.linalg.norm(new_vel, axis=-1, keepdims=True)
        )
        return new_pos, new_vel

    def choose(self, allowed=None):
        pos = np.asarray([a.state.p_pos for a in self.agents])[None]
        vel = np.asarray([a.state.p_vel for a in self.agents])[None]
        first = np.zeros(1, dtype=int)
        score = np.zeros(1)
        for t in range(self.horizon):
            aim = pos[:, -1, None] - pos[:, :-1]
            axis = np.argmax(np.abs(aim), axis=-1)
            sign = np.take_along_axis(aim, axis[..., None], axis=-1)[..., 0] > 0
            chase = 1 + 2 * axis + sign
            options = np.flatnonzero(allowed) if t == 0 and allowed is not None else np.arange(len(MOVES))
            repeats = len(options)
            choices = np.tile(options, len(pos))
            movement = np.concatenate(
                (np.repeat(MOVES[chase], repeats, axis=0),
                 MOVES[choices, None, :]), axis=1
            )
            pos, vel = self.step(
                np.repeat(pos, repeats, axis=0), np.repeat(vel, repeats, axis=0), movement,
            )
            first = choices if t == 0 else np.repeat(first, repeats)
            distance = np.linalg.norm(pos[:, :-1] - pos[:, -1, None], axis=-1)
            clear = distance.min(axis=-1)
            border = np.abs(pos[:, -1]).max(axis=-1)
            cost = (
                -25.0 * (clear < 0.125)
                -20.0 * (border > 1.0)
                -2.5 * np.maximum(0, 0.35 - clear)
                -3.0 * np.maximum(0, border - 0.90)
                +0.55 * np.minimum(clear, 0.85)
            )
            score = np.repeat(score, repeats) + cost
            order = np.argsort(-(score + 0.9 * clear), kind="stable")[: self.beam_width]
            pos, vel, first, score = pos[order], vel[order], first[order], score[order]
        return int(first[0])
