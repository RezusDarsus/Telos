"""Procedural environment families with explicit mechanics for the fast simulator."""

from dataclasses import dataclass
from math import cos, sin, tau
from random import Random

WIDTH, HEIGHT = 14.0, 10.0
CONTROL_INTERVAL = 0.18
LIDAR_ANGLES = (-1.28, -0.85, -0.43, 0.0, 0.43, 0.85, 1.28)
Point = tuple[float, float]
Box = tuple[float, float, float, float]
FAMILIES = ("warehouse", "hospital", "university", "mall", "forest", "desert", "ice", "flood",
            "disaster", "maze", "tunnels", "construction", "multi_floor", "unknown_planet", "multi_robot")
LIFETIME = ("warehouse", "hospital", "forest", "ice", "disaster", "unknown_planet")


@dataclass(frozen=True)
class Actor:
    origin: Point
    axis: Point
    amplitude: float
    rate: float
    phase: float
    radius: float
    kind: str

    def center(self, time: float, robot: Point) -> Point:
        signal = sin(time * self.rate + self.phase)
        if self.kind == "pedestrian":
            signal = 0.78 * signal + 0.22 * sin(0.42 * time + 2 * self.phase)
        x = self.origin[0] + self.axis[0] * self.amplitude * signal
        y = self.origin[1] + self.axis[1] * self.amplitude * signal
        if self.kind == "peer" and (x - robot[0]) ** 2 + (y - robot[1]) ** 2 < 2.1:
            y += 0.48 if y >= robot[1] else -0.48
        return x, y


@dataclass(frozen=True)
class Gate:
    box: Box
    floor: int
    activation: float
    period: float = 0.0
    duration: float = 0.0

    def closed(self, time: float) -> bool:
        if time < self.activation:
            return False
        return not self.period or (time - self.activation) % self.period < self.duration


@dataclass(frozen=True)
class Surface:
    box: Box
    traction: float = 1.0
    drag: float = 1.0
    activation: float = 0.0


@dataclass(frozen=True)
class World:
    family: str
    seed: int
    start: Point
    goal: Point
    walls: tuple[tuple[Box, ...], ...]
    actors: tuple[Actor, ...]
    gates: tuple[Gate, ...]
    surfaces: tuple[Surface, ...]
    charger: Point
    floor_goal: int
    elevator: Point | None
    traction: float
    drag: float
    gravity: float
    sensor_range: float
    noise: float
    outage: float
    payload: float
    wear: float
    battery: float

    def barriers(self, floor: int, time: float) -> tuple[Box, ...]:
        return self.walls[floor] + tuple(gate.box for gate in self.gates
                                        if gate.floor == floor and gate.closed(time))

    def terrain(self, point: Point, time: float) -> tuple[float, float]:
        traction, drag = self.traction, self.drag
        x, y = point
        for surface in self.surfaces:
            x0, y0, x1, y1 = surface.box
            if time >= surface.activation and x0 <= x <= x1 and y0 <= y <= y1:
                traction *= surface.traction
                drag *= surface.drag
        return traction, drag


def doorway(x, gap, span=1.8):
    return [(x, 0.0, x + 0.25, gap - span / 2), (x, gap + span / 2, x + 0.25, HEIGHT)]


def build_world(family: str, seed: int) -> World:
    if family not in FAMILIES:
        raise ValueError(f"Unknown world family {family!r}")
    rng = Random(seed)
    lane = 5 + rng.uniform(-0.55, 0.55)
    start = (1.1, lane + rng.uniform(-0.24, 0.24))
    goal = (12.7, lane + rng.uniform(-1.0, 1.0))
    charger = (2.8, lane - 1.3)
    walls, upper, actors, gates, surfaces = [], [], [], [], []
    elevator = None
    traction, drag, gravity, sight, noise, outage = 0.93, 1.0, 1.0, 5.2, 0.032, 0.012
    payload, wear, battery = rng.uniform(0.0, 0.55), rng.uniform(0.02, 0.23), rng.uniform(0.76, 1.0)

    def actor(x, y, kind, amplitude, radius, horizontal=False):
        actors.append(Actor((x, y), (1.0, 0.0) if horizontal else (0.0, 1.0), amplitude,
                            rng.uniform(0.5, 1.35), rng.uniform(0.0, tau), radius, kind))

    if family == "warehouse":
        for x in (3.8, 6.9, 10.0):
            jitter = rng.uniform(-0.19, 0.19)
            walls.extend([(x + jitter, 0.8, x + 0.7 + jitter, lane - 1.18),
                          (x + jitter, lane + 1.32, x + 0.7 + jitter, 9.2)])
        actor(5.7, lane, "machinery", 1.0, 0.51)
        actor(9, lane, "machinery", 1.3, 0.45)
        goal = (goal[0], lane + rng.uniform(-0.45, 0.45))
        payload += 0.35
    elif family == "hospital":
        walls += doorway(4.1, lane - 0.35, 3.2) + doorway(9.0, lane + 0.28, 3.0)
        for i in range(5):
            actor(3.0 + 1.7 * i, lane + rng.uniform(-0.7, 0.7), "pedestrian", 1.2, 0.25)
    elif family == "university":
        walls += doorway(4.3, lane - 0.65, 2.9) + doorway(10, lane + 0.7, 2.7)
        walls += [(5.8, 2.7, 8.3, 3.2), (5.8, 7.0, 8.3, 7.5)]
        for i in range(4):
            actor(6.0 + i * 0.75, lane + 0.12 * i, "pedestrian", 0.95, 0.24, horizontal=bool(i % 2))
    elif family == "mall":
        walls += [(5.4, 3.7, 6.0, 4.4), (8.5, 5.5, 9.1, 6.4)]
        for i in range(9):
            actor(3.0 + i, lane + rng.uniform(-1.7, 1.7), "pedestrian", rng.uniform(1.0, 1.8), 0.26, bool(i % 2))
    elif family == "forest":
        for x in (3.5, 5.2, 7.4, 9.8, 11.1):
            y = lane + rng.choice((-1, 1)) * rng.uniform(0.9, 2.0)
            walls.append((x - 0.25, y - 0.45, x + 0.42, y + 0.4))
            surfaces.append(Surface((x - 0.8, lane - 2.0, x + 0.5, lane + 1.6), 0.85, 1.21))
        traction, noise = 0.74, 0.052
    elif family == "desert":
        for x in (4.0, 7.2, 10.1):
            y = lane + rng.uniform(-1.0, 1.0)
            surfaces.append(Surface((x - 0.7, y - 2.0, x + 1.2, y + 2.0), 0.74, 1.49))
        drag, traction, battery = 1.55, 0.70, rng.uniform(0.25, 0.41)
        charger = (3.2, lane + 0.28)
    elif family == "ice":
        traction, drag = 0.43, 0.89
        for x in (3.4, 6.9, 9.9):
            surfaces.append(Surface((x, 1.2, x + 1.06, 8.75), rng.uniform(0.46, 0.68), 0.87))
        walls += [(5.4, lane + 0.85, 6.1, 9.7), (9.1, 0.25, 9.7, lane - 0.82)]
    elif family == "flood":
        for x in (4.9, 8.7):
            y = lane + rng.uniform(-0.5, 0.5)
            surfaces.append(Surface((x - 0.8, y - 3.2, x + 0.9, y + 2.8), 0.51, 1.65, rng.uniform(1.0, 5.0)))
        gates.append(Gate((7.2, 0.2, 7.7, lane - 0.8), 0, 4.2))
        outage = 0.055
    elif family == "disaster":
        walls += doorway(7.0, lane + 0.3, 3.1)
        gates += [Gate((4.8, lane - 1.6, 5.25, lane + 0.25), 0, rng.uniform(1.5, 4.0)),
                  Gate((9.6, lane + 0.1, 10.1, lane + 2.6), 0, rng.uniform(4.0, 9.0))]
        actor(8.4, lane, "debris", 1.0, 0.28)
        noise, wear = 0.07, wear + 0.14
    elif family == "maze":
        for i, x in enumerate((3.9, 6.1, 8.2, 10.3)):
            gap = lane + (-1) ** i * rng.uniform(1.25, 2.30)
            walls.extend(doorway(x, gap, 2.05))
        sight = 3.3
    elif family == "tunnels":
        walls += [(1.6, 0, 11.9, lane - 1.12), (1.6, lane + 1.15, 11.9, HEIGHT)]
        goal = (12.6, lane)
        sight, noise, outage = 2.8, 0.09, 0.11
    elif family == "construction":
        for x in (4.0, 7.1, 10.1):
            gates.append(Gate((x, lane - 0.75, x + 0.36, lane + 0.8), 0, rng.uniform(0.35, 2), 5.4, 2.5))
            actor(x + 0.95, lane - 0.42, "machinery", 1.24, 0.39)
        payload += 0.32
    elif family == "multi_floor":
        elevator = (7.0, lane)
        walls += [(8.6, 0, 9.0, HEIGHT)]
        upper = [(4.6, 0, 5.0, HEIGHT), (9.2, lane + 1.0, 11.3, lane + 1.5)]
    elif family == "unknown_planet":
        gravity, traction, drag, sight, noise = 0.56, rng.uniform(0.56, 0.83), 1.20, 4.0, 0.11
        outage, wear = 0.12, wear + 0.18
        walls += [(5.5, lane - 2.0, 6.0, lane - 0.65), (9.3, lane + 0.85, 10.1, lane + 1.85)]
        surfaces.append(Surface((6.0, lane - 1.4, 8.8, lane + 1.4), 0.65, 1.37))
    else:
        for i in range(6):
            actor(3.6 + i * 1.65, lane + rng.uniform(-1.4, 1.4), "peer", 1.24, 0.32, bool(i % 2))
        battery = rng.uniform(0.3, 0.57)
        charger = (3.05, lane + 0.17)
    return World(family, seed, start, goal, (tuple(walls), tuple(upper)), tuple(actors), tuple(gates),
                 tuple(surfaces), charger, int(elevator is not None), elevator, traction, drag, gravity,
                 sight, noise, outage, payload, wear, battery)


def sensors_direction(heading: float, offset: float) -> Point:
    return cos(heading + offset), sin(heading + offset)
