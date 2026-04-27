"""
Orbit Wars v2 rebuild agent.

This rebuild keeps the v2 timing-based targeting loop and adds:
- keep a defense reserve on each owned planet
- increase reserve on planets under visible pressure
- prefer neutral expansion over risky enemy attacks
- predict target position and ships at fleet arrival
- avoid over-committing by tracking planned launches per target
"""

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List

try:
    from kaggle_environments.envs.orbit_wars.orbit_wars import Planet
except ModuleNotFoundError:
    @dataclass
    class Planet:
        id: int
        owner: int
        x: float
        y: float
        radius: float
        ships: int
        production: int

DEBUG = False
BOARD_CENTER_X = 50.0
BOARD_CENTER_Y = 50.0
SHIP_SPEED_ESTIMATE = 6.0
FLEET_ETA_TOLERANCE = 1.5
THREAT_HORIZON = 8.0


@dataclass
class FleetInfo:
    id: int
    owner: int
    x: float
    y: float
    angle: float
    from_planet_id: int
    ships: int


@dataclass
class ThreatProfile:
    enemy_inbound: int
    friendly_inbound: int
    pressure: float
    deficit: float
    threatened: bool


def _distance(a: Planet, b: Planet) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _distance_to_point(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x1 - x2, y1 - y2)


def _angle_to_point(source_x: float, source_y: float, target_x: float, target_y: float) -> float:
    return math.atan2(target_y - source_y, target_x - source_x)


def _angle(a: Planet, b: Planet) -> float:
    return _angle_to_point(a.x, a.y, b.x, b.y)


def _enemy_planets(planets: Iterable[Planet], player: int) -> List[Planet]:
    return [planet for planet in planets if planet.owner not in (-1, player)]


def _base_defense_reserve(planet: Planet, enemy_planets: List[Planet]) -> int:
    reserve = max(8, planet.production * 3)
    if not enemy_planets:
        return reserve

    nearest_enemy = min(_distance(planet, enemy) for enemy in enemy_planets)
    if nearest_enemy < 20:
        reserve += 4
    if nearest_enemy < 12:
        reserve += 4
    return reserve


def _raw_fleets(obs):
    return obs.get("fleets", []) if isinstance(obs, dict) else getattr(obs, "fleets", [])


def _parse_fleets(obs) -> List[FleetInfo]:
    fleets = []
    for fleet in _raw_fleets(obs):
        if len(fleet) < 7:
            continue
        fleets.append(FleetInfo(*fleet[:7]))
    return fleets


def _angular_velocity(obs) -> float:
    raw_value = obs.get("angular_velocity", 0.0) if isinstance(obs, dict) else getattr(obs, "angular_velocity", 0.0)
    return float(raw_value or 0.0)


def _travel_time_between_points(source_x: float, source_y: float, target_x: float, target_y: float) -> float:
    return _distance_to_point(source_x, source_y, target_x, target_y) / SHIP_SPEED_ESTIMATE


def _travel_time(source: Planet, target: Planet) -> float:
    return _distance(source, target)


def _fleet_eta_to_point(fleet: FleetInfo, target_x: float, target_y: float) -> float:
    return _travel_time_between_points(fleet.x, fleet.y, target_x, target_y)


def _orbital_radius(planet: Planet) -> float:
    return math.hypot(planet.x - BOARD_CENTER_X, planet.y - BOARD_CENTER_Y)


def _is_orbiting(planet: Planet) -> bool:
    orbital_radius = _orbital_radius(planet)
    return orbital_radius > 0 and orbital_radius + planet.radius < BOARD_CENTER_X


def _predict_target_position(target: Planet, eta: float, angular_velocity: float) -> tuple[float, float]:
    if not _is_orbiting(target) or angular_velocity == 0.0:
        return target.x, target.y

    orbital_radius = _orbital_radius(target)
    current_angle = math.atan2(target.y - BOARD_CENTER_Y, target.x - BOARD_CENTER_X)
    future_angle = current_angle + (angular_velocity * eta)
    predicted_x = BOARD_CENTER_X + (orbital_radius * math.cos(future_angle))
    predicted_y = BOARD_CENTER_Y + (orbital_radius * math.sin(future_angle))
    return predicted_x, predicted_y


def _predict_target_ships(target: Planet, eta: float) -> int:
    if target.owner == -1:
        return int(target.ships)

    return int(math.ceil(target.ships + (target.production * eta)))


def _inbound_fleet_totals(
    target: Planet,
    eta: float,
    friendly_fleets: List[FleetInfo],
    enemy_fleets: List[FleetInfo],
    angular_velocity: float,
) -> tuple[int, int]:
    predicted_x, predicted_y = _predict_target_position(target, eta, angular_velocity)
    friendly_inbound = 0
    enemy_inbound = 0

    for fleet in friendly_fleets:
        if _fleet_eta_to_point(fleet, predicted_x, predicted_y) <= eta + FLEET_ETA_TOLERANCE:
            friendly_inbound += fleet.ships

    for fleet in enemy_fleets:
        if _fleet_eta_to_point(fleet, predicted_x, predicted_y) <= eta + FLEET_ETA_TOLERANCE:
            enemy_inbound += fleet.ships

    return friendly_inbound, enemy_inbound


def _nearby_enemy_pressure(planet: Planet, enemy_planets: List[Planet]) -> float:
    pressure = 0.0
    for enemy in enemy_planets:
        distance = _distance(planet, enemy)
        if distance > 28:
            continue
        pressure += enemy.ships * max(0.0, 1.0 - (distance / 28.0)) * 0.2
    return pressure


def _evaluate_threats(
    my_planets: List[Planet],
    enemy_planets: List[Planet],
    friendly_fleets: List[FleetInfo],
    enemy_fleets: List[FleetInfo],
    angular_velocity: float,
) -> Dict[int, ThreatProfile]:
    profiles: Dict[int, ThreatProfile] = {}

    for planet in my_planets:
        future_ships = _predict_target_ships(planet, THREAT_HORIZON)
        friendly_inbound, enemy_inbound = _inbound_fleet_totals(
            planet,
            THREAT_HORIZON,
            friendly_fleets,
            enemy_fleets,
            angular_velocity,
        )
        pressure = enemy_inbound + _nearby_enemy_pressure(planet, enemy_planets)
        deficit = pressure - (future_ships + friendly_inbound)
        threatened = deficit > 0
        profiles[planet.id] = ThreatProfile(
            enemy_inbound=enemy_inbound,
            friendly_inbound=friendly_inbound,
            pressure=pressure,
            deficit=deficit,
            threatened=threatened,
        )

    return profiles


def _defense_reserve(
    planet: Planet,
    enemy_planets: List[Planet],
    threat_profiles: Dict[int, ThreatProfile],
) -> int:
    reserve = _base_defense_reserve(planet, enemy_planets)
    profile = threat_profiles.get(planet.id)
    if not profile or not profile.threatened:
        return reserve

    reserve += min(12, 4 + int(math.ceil(profile.deficit * 0.35)))
    return reserve


def _debug_log(source_id: int, reserve: int, threatened: bool, target_id: int | None, ships_sent: int) -> None:
    if not DEBUG:
        return
    print(
        f"src={source_id} reserve={reserve} threatened={int(threatened)} "
        f"target={target_id if target_id is not None else '-'} ships={ships_sent}"
    )


def _target_score(
    source: Planet,
    target: Planet,
    predicted_x: float,
    predicted_y: float,
    ships_needed: int,
    is_neutral: bool,
) -> float:
    distance = math.hypot(predicted_x - source.x, predicted_y - source.y)
    efficiency = target.production / max(ships_needed, 1)
    neutral_bonus = 8.0 if is_neutral else -3.0
    capture_bonus = 2.5 if ships_needed <= source.ships * 0.35 else 0.0
    return neutral_bonus + (efficiency * 30.0) + capture_bonus - (distance * 0.45)


def agent(obs):
    player = obs.get("player", 0) if isinstance(obs, dict) else obs.player
    raw_planets = obs.get("planets", []) if isinstance(obs, dict) else obs.planets
    angular_velocity = _angular_velocity(obs)

    planets = [Planet(*planet) for planet in raw_planets]
    my_planets = [planet for planet in planets if planet.owner == player]
    targets = [planet for planet in planets if planet.owner != player]
    enemy_planets = _enemy_planets(planets, player)
    fleets = _parse_fleets(obs)
    friendly_fleets = [fleet for fleet in fleets if fleet.owner == player]
    enemy_fleets = [fleet for fleet in fleets if fleet.owner not in (-1, player)]

    moves = []
    planned_ships: Dict[int, int] = {}

    if not my_planets or not targets:
        return moves

    threat_profiles = _evaluate_threats(my_planets, enemy_planets, friendly_fleets, enemy_fleets, angular_velocity)

    for source in sorted(my_planets, key=lambda planet: (-planet.ships, planet.id)):
        reserve = _defense_reserve(source, enemy_planets, threat_profiles)
        available = int(source.ships - reserve)
        if available <= 0:
            profile = threat_profiles.get(source.id)
            _debug_log(source.id, reserve, bool(profile and profile.threatened), None, 0)
            continue

        best_target = None
        best_score = float("-inf")
        best_ships = 0
        best_angle = 0.0

        for target in targets:
            already_planned = planned_ships.get(target.id, 0)
            eta = _travel_time(source, target)
            predicted_x, predicted_y = _predict_target_position(target, eta, angular_velocity)
            predicted_ships = _predict_target_ships(target, eta)
            ships_needed = int(predicted_ships + 1 - already_planned)
            if ships_needed <= 0 or ships_needed > available:
                continue

            is_neutral = target.owner == -1
            if not is_neutral:
                close_enough = eta <= 22
                weak_enough = ships_needed <= max(10, int(available * 0.55))
                if not (close_enough and weak_enough):
                    continue

            score = _target_score(source, target, predicted_x, predicted_y, ships_needed, is_neutral)
            if score > best_score or (
                math.isclose(score, best_score) and best_target is not None and target.id < best_target.id
            ):
                best_target = target
                best_score = score
                best_ships = ships_needed
                best_angle = _angle_to_point(source.x, source.y, predicted_x, predicted_y)

        if best_target is None:
            profile = threat_profiles.get(source.id)
            _debug_log(source.id, reserve, bool(profile and profile.threatened), None, 0)
            continue

        moves.append([source.id, best_angle, best_ships])
        planned_ships[best_target.id] = planned_ships.get(best_target.id, 0) + best_ships
        profile = threat_profiles.get(source.id)
        _debug_log(source.id, reserve, bool(profile and profile.threatened), best_target.id, best_ships)

    return moves
