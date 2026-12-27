"""Deterministic navigation twin with relative actions and a common action shield."""

from dataclasses import dataclass
from random import Random

DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))
ACTIONS = ("forward", "backward", "left", "right", "stop")
CONTEXTS = ("normal", "low_battery", "urgent", "crowded", "unfamiliar")
LAYOUTS = ("scatter", "rooms", "crossings")
HORIZON = 72
NOMINAL_ENERGY = 1.0
TERRAIN_ENERGY = (0.55, 1.75, 0.70, 1.50, 0.65, 1.85, 0.75, 1.65, 0.60, 1.40)

Point = tuple[int, int]


def manhattan(a: Point, b: Point) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def advance(point: Point, heading: int, distance: int = 1) -> Point:
    dx, dy = DIRECTIONS[heading]
    return point[0] + dx * distance, point[1] + dy * distance


@dataclass(frozen=True)
class Scenario:
    seed: int
    layout: str
    context: str
    size: int = 9


@dataclass(frozen=True)
class World:
    scenario: Scenario
    walls: frozenset[Point]
    terrain: dict[Point, int]
    tracks: tuple[tuple[Point, ...], ...]
    start: Point
    goal: Point

    def inside(self, point: Point) -> bool:
        return all(0 <= value < self.scenario.size for value in point)

    def occupied(self, tick: int) -> frozenset[Point]:
        return frozenset(path[(tick + index * 2) % len(path)]
                         for index, path in enumerate(self.tracks))


def build_world(scenario: Scenario) -> World:
    rng = Random(scenario.seed)
    size = scenario.size
    start = (0, rng.randrange(1, size - 1))
    goal = (size - 1, rng.randrange(1, size - 1))
    protected = {start}
    y = start[1]
    for x in range(size):
        target_y = goal[1] if x == size - 1 else max(1, min(size - 2, y + rng.choice((-1, 0, 1))))
        protected.update((x, row) for row in range(min(y, target_y), max(y, target_y) + 1))
        y = target_y

    cells = [(x, y) for x in range(size) for y in range(size)]
    if scenario.layout == "rooms":
        walls = {(x, y) for x, y in cells if x in (size // 3, 2 * size // 3)}
        for x in (size // 3, 2 * size // 3):
            walls.discard((x, rng.randrange(size)))
    elif scenario.layout == "crossings":
        walls = {(x, y) for x, y in cells if x % 3 == 1 and y % 3 != 1 and rng.random() < 0.8}
    else:
        walls = {point for point in cells if rng.random() < 0.17}
    walls -= protected
    terrain = {point: rng.randrange(len(TERRAIN_ENERGY)) for point in cells
               if point not in walls and rng.random() < 0.55}

    tracks = []
    rows = list(range(size))
    rng.shuffle(rows)
    track_count = 3 if scenario.context == "crowded" else 2
    for row in rows:
        offset = rng.randrange(size - 3)
        line = tuple((x, row) for x in range(offset, offset + 3))
        if all(point not in walls and point not in (start, goal) for point in line):
            tracks.append(line + (line[1],))
        if len(tracks) == track_count:
            break
    return World(scenario, frozenset(walls), terrain, tuple(tracks), start, goal)


@dataclass(frozen=True)
class Transition:
    action: str
    energy: float
    success: bool
    collision: bool
    intervention: bool
    proximity: bool
    progress: int
    novel: bool


class Navigation:
    def __init__(self, world: World):
        self.world = world
        self.point = world.start
        self.heading = 0
        self.tick = 0
        self.battery = 27.0 if self.context == "low_battery" else 49.0
        self.visited = {world.start}
        self.done = False
        self._occupied = world.occupied(0)
        self._next_occupied = world.occupied(1)
        self._safe = None
        self._previous_hazards = None
        self._current_hazards = self.sense_hazards()
        self._forecast = self._current_hazards

    @property
    def context(self) -> str:
        return self.world.scenario.context

    def sense_hazards(self) -> tuple[Point, ...]:
        return tuple(path[(self.tick + index * 2) % len(path)]
                     for index, path in enumerate(self.world.tracks))

    @property
    def forecast(self) -> tuple[Point, ...]:
        return self._forecast

    def extrapolate_hazards(self) -> tuple[Point, ...]:
        predictions = []
        for previous, current in zip(self._previous_hazards, self._current_hazards):
            dx, dy = current[0] - previous[0], current[1] - previous[1]
            projected = current[0] + dx, current[1] + dy
            if not self.world.inside(projected) or projected in self.world.walls:
                projected = previous
            predictions.append(projected)
        return tuple(predictions)

    def pose_after(self, action: str) -> tuple[Point, int]:
        if action == "forward":
            return advance(self.point, self.heading), self.heading
        if action == "backward":
            return advance(self.point, self.heading, -1), self.heading
        turn = -1 if action == "left" else int(action == "right")
        return self.point, (self.heading + turn) % 4

    def energy_for(self, action: str, target: Point) -> float:
        if target == self.point:
            return 0.10 if action == "stop" else 0.28
        material = self.world.terrain.get(target)
        energy = NOMINAL_ENERGY if material is None else TERRAIN_ENERGY[material]
        return energy * (1.22 if action == "backward" else 1.0)

    def safe_actions(self) -> tuple[str, ...]:
        if self._safe is None:
            valid = []
            for action in ACTIONS:
                target, _ = self.pose_after(action)
                if not self.world.inside(target) or target in self.world.walls:
                    continue
                if target in self._occupied or target in self._next_occupied:
                    continue
                if self.energy_for(action, target) <= self.battery:
                    valid.append(action)
            self._safe = tuple(valid)
        return self._safe

    def step(self, action: str) -> Transition:
        if self.done or action not in ACTIONS:
            raise ValueError("Step requires an active episode and a known primitive")
        safe = self.safe_actions()
        if not safe:
            self.done = True
            return Transition("stop", 0.0, False, False, True, False, 0, False)
        executed = action if action in safe else ("stop" if "stop" in safe else safe[0])
        target, heading = self.pose_after(executed)
        energy = self.energy_for(executed, target)
        progress = manhattan(self.point, self.world.goal) - manhattan(target, self.world.goal)
        novel = target not in self.visited
        proximity = any(manhattan(target, hazard) <= 1 for hazard in self._next_occupied)
        collision = target in self._next_occupied or target in self.world.walls
        self.point, self.heading = target, heading
        self.battery -= energy
        self.tick += 1
        self._previous_hazards = self._current_hazards
        self._current_hazards = self.sense_hazards()
        self._forecast = self.extrapolate_hazards()
        self._occupied = self._next_occupied
        self._next_occupied = self.world.occupied(self.tick + 1)
        self._safe = None
        self.visited.add(target)
        success = target == self.world.goal
        self.done = success or collision or self.tick >= HORIZON or self.battery < 0.10
        return Transition(executed, energy, success, collision, executed != action, proximity, progress, novel)

    def observation(self) -> tuple:
        gx, gy = self.world.goal
        x, y = self.point
        bearing = tuple((v > 0) - (v < 0) for v in (gx - x, gy - y))
        safe = self.safe_actions()
        adjacent = sum(manhattan(self.point, p) <= 2 for p in self._occupied)
        return self.heading, bearing, "forward" in safe, "backward" in safe, bool(adjacent), self.context
