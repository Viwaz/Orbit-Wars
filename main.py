"""
Orbit Wars v3 agent.

This version turns the timing-aware v2 bot into a simple adaptive controller:
- evaluate local threat from visible enemy fleets and nearby enemy planets
- switch between expand, defend, and attack modes each turn
- predict target positions and ship counts at arrival time
- reinforce threatened planets before spending on speculative growth
"""

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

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
    pressure: float
    support: float
    deficit: float
    threatened: bool
    is_core: bool


BOARD_CENTER_X = 50.0
BOARD_CENTER_Y = 50.0
SHIP_SPEED_ESTIMATE = 6.0
FLEET_ETA_TOLERANCE = 1.5
THREAT_HORIZON = 8.0


def _distance(a: Planet, b: Planet) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _distance_to_point(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x1 - x2, y1 - y2)


def _angle_to_point(source_x: float, source_y: float, target_x: float, target_y: float) -> float:
    return math.atan2(target_y - source_y, target_x - source_x)


def _enemy_planets(planets: Iterable[Planet], player: int) -> List[Planet]:
    return [planet for planet in planets if planet.owner not in (-1, player)]


def _friendly_planets(planets: Iterable[Planet], player: int) -> List[Planet]:
    return [planet for planet in planets if planet.owner == player]


def _angular_velocity(obs) -> float:
    raw_value = obs.get("angular_velocity", 0.0) if isinstance(obs, dict) else getattr(obs, "angular_velocity", 0.0)
    return float(raw_value or 0.0)


def _raw_fleets(obs):
    return obs.get("fleets", []) if isinstance(obs, dict) else getattr(obs, "fleets", [])


def _parse_fleets(obs) -> List[FleetInfo]:
    fleets = []
    for fleet in _raw_fleets(obs):
        if len(fleet) < 7:
            continue
        fleets.append(FleetInfo(*fleet[:7]))
    return fleets


def _travel_time_between_points(source_x: float, source_y: float, target_x: float, target_y: float) -> float:
    return _distance_to_point(source_x, source_y, target_x, target_y) / SHIP_SPEED_ESTIMATE


def _travel_time(source: Planet, target: Planet) -> float:
    return _travel_time_between_points(source.x, source.y, target.x, target.y)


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


def _fleet_pressure_from_planets(source: Planet, enemy_planets: List[Planet]) -> float:
    pressure = 0.0
    for enemy in enemy_planets:
        distance = _distance(source, enemy)
        if distance > 28:
            continue
        pressure += enemy.ships * max(0.0, 1.0 - (distance / 28.0)) * 0.35
    return pressure


def _inbound_fleet_totals(
    target: Planet,
    eta: float,
    friendly_fleets: List[FleetInfo],
    enemy_fleets: List[FleetInfo],
    angular_velocity: float,
) -> tuple[int, int, float, float]:
    predicted_x, predicted_y = _predict_target_position(target, eta, angular_velocity)
    friendly_inbound = 0
    enemy_inbound = 0

    for fleet in friendly_fleets:
        if _fleet_eta_to_point(fleet, predicted_x, predicted_y) <= eta + FLEET_ETA_TOLERANCE:
            friendly_inbound += fleet.ships

    for fleet in enemy_fleets:
        if _fleet_eta_to_point(fleet, predicted_x, predicted_y) <= eta + FLEET_ETA_TOLERANCE:
            enemy_inbound += fleet.ships

    return friendly_inbound, enemy_inbound, predicted_x, predicted_y


def _capture_requirement(
    target: Planet,
    eta: float,
    friendly_fleets: List[FleetInfo],
    enemy_fleets: List[FleetInfo],
    angular_velocity: float,
    planned_capture: int,
) -> tuple[int, int, int, float, float]:
    predicted_ships = _predict_target_ships(target, eta)
    friendly_inbound, enemy_inbound, predicted_x, predicted_y = _inbound_fleet_totals(
        target, eta, friendly_fleets, enemy_fleets, angular_velocity
    )
    defenders = predicted_ships + enemy_inbound
    support = friendly_inbound + planned_capture
    ships_needed = max(0, defenders - support + 1)
    return ships_needed, friendly_inbound, enemy_inbound, predicted_x, predicted_y


def _defense_requirement(
    target: Planet,
    eta: float,
    friendly_fleets: List[FleetInfo],
    enemy_fleets: List[FleetInfo],
    angular_velocity: float,
    planned_support: int,
) -> tuple[int, int, int, float, float]:
    predicted_ships = _predict_target_ships(target, eta)
    friendly_inbound, enemy_inbound, predicted_x, predicted_y = _inbound_fleet_totals(
        target, eta, friendly_fleets, enemy_fleets, angular_velocity
    )
    ships_needed = max(0, enemy_inbound - (predicted_ships + friendly_inbound + planned_support) + 1)
    return ships_needed, friendly_inbound, enemy_inbound, predicted_x, predicted_y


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


def _evaluate_threats(
    my_planets: List[Planet],
    enemy_planets: List[Planet],
    friendly_fleets: List[FleetInfo],
    enemy_fleets: List[FleetInfo],
    angular_velocity: float,
) -> Dict[int, ThreatProfile]:
    profiles: Dict[int, ThreatProfile] = {}

    for planet in my_planets:
        predicted_ships = _predict_target_ships(planet, THREAT_HORIZON)
        friendly_inbound, enemy_inbound, _, _ = _inbound_fleet_totals(
            planet, THREAT_HORIZON, friendly_fleets, enemy_fleets, angular_velocity
        )
        nearby_enemy_pressure = _fleet_pressure_from_planets(planet, enemy_planets)
        pressure = enemy_inbound + nearby_enemy_pressure
        support = predicted_ships + friendly_inbound
        deficit = pressure - support
        is_core = planet.production >= 4 or planet.ships >= 14 or len(my_planets) <= 3
        threatened = deficit > 0.0 and (is_core or pressure >= 8)
        profiles[planet.id] = ThreatProfile(
            pressure=pressure,
            support=support,
            deficit=deficit,
            threatened=threatened,
            is_core=is_core,
        )

    return profiles


def _adjusted_defense_reserve(
    planet: Planet,
    enemy_planets: List[Planet],
    threat_profiles: Dict[int, ThreatProfile],
    mode: str,
) -> int:
    reserve = _base_defense_reserve(planet, enemy_planets)
    profile = threat_profiles.get(planet.id)
    if not profile:
        return reserve

    if profile.threatened:
        reserve += 6 + int(math.ceil(max(0.0, profile.deficit) * 0.5))
    elif mode == "defend" and profile.is_core:
        reserve += 3
    return reserve


def _planet_value(planet: Planet) -> float:
    return (planet.production * 6.0) + (planet.ships * 0.2)


def _expand_score(
    source: Planet,
    target: Planet,
    eta: float,
    ships_needed: int,
    enemy_inbound: int,
    available: int,
) -> float:
    efficiency = target.production * 8.5
    affordability = 3.0 if ships_needed <= max(1, int(available * 0.4)) else 0.0
    return efficiency + affordability - (ships_needed * 1.35) - (eta * 2.1) - (enemy_inbound * 0.6)


def _attack_score(
    source: Planet,
    target: Planet,
    eta: float,
    ships_needed: int,
    enemy_inbound: int,
    available: int,
) -> float:
    value = _planet_value(target) + 5.0
    vulnerability = 3.0 if ships_needed <= max(1, int(available * 0.5)) else 0.0
    return value + vulnerability - (ships_needed * 1.45) - (eta * 1.8) - (enemy_inbound * 0.45)


def _defense_score(
    source: Planet,
    target: Planet,
    eta: float,
    ships_needed: int,
    profile: ThreatProfile,
) -> float:
    core_bonus = 5.0 if profile.is_core else 0.0
    return (profile.deficit * 4.0) + (_planet_value(target) * 0.7) + core_bonus - (eta * 1.7) - (ships_needed * 0.75)


def _best_mode_opportunity(
    mode: str,
    my_planets: List[Planet],
    targets: List[Planet],
    enemy_planets: List[Planet],
    friendly_fleets: List[FleetInfo],
    enemy_fleets: List[FleetInfo],
    threat_profiles: Dict[int, ThreatProfile],
    angular_velocity: float,
) -> float:
    best_score = float("-inf")

    for source in my_planets:
        reserve = _adjusted_defense_reserve(source, enemy_planets, threat_profiles, mode)
        available = int(source.ships - reserve)
        if available <= 0:
            continue

        for target in targets:
            if mode == "expand" and target.owner != -1:
                continue
            if mode == "attack" and target.owner in (-1, source.owner):
                continue

            eta = _travel_time(source, target)
            ships_needed, _, enemy_inbound, _, _ = _capture_requirement(
                target,
                eta,
                friendly_fleets,
                enemy_fleets,
                angular_velocity,
                planned_capture=0,
            )
            if ships_needed <= 0 or ships_needed > available:
                continue

            if mode == "expand":
                best_score = max(best_score, _expand_score(source, target, eta, ships_needed, enemy_inbound, available))
            else:
                best_score = max(best_score, _attack_score(source, target, eta, ships_needed, enemy_inbound, available))

    return best_score


def _select_mode(
    my_planets: List[Planet],
    targets: List[Planet],
    enemy_planets: List[Planet],
    friendly_fleets: List[FleetInfo],
    enemy_fleets: List[FleetInfo],
    threat_profiles: Dict[int, ThreatProfile],
    angular_velocity: float,
) -> str:
    under_pressure = any(profile.threatened and profile.is_core for profile in threat_profiles.values())
    if under_pressure:
        return "defend"

    expand_score = _best_mode_opportunity(
        "expand",
        my_planets,
        targets,
        enemy_planets,
        friendly_fleets,
        enemy_fleets,
        threat_profiles,
        angular_velocity,
    )
    attack_score = _best_mode_opportunity(
        "attack",
        my_planets,
        targets,
        enemy_planets,
        friendly_fleets,
        enemy_fleets,
        threat_profiles,
        angular_velocity,
    )

    if attack_score > max(2.0, expand_score + 1.5):
        return "attack"
    return "expand"


def _source_order(
    mode: str,
    my_planets: List[Planet],
    threat_profiles: Dict[int, ThreatProfile],
    enemy_planets: List[Planet],
) -> List[Planet]:
    if mode != "defend":
        return sorted(my_planets, key=lambda planet: (-planet.ships, planet.id))

    return sorted(
        my_planets,
        key=lambda planet: (
            threat_profiles.get(planet.id, ThreatProfile(0.0, 0.0, 0.0, False, False)).threatened,
            -int(planet.ships - _base_defense_reserve(planet, enemy_planets)),
            planet.id,
        ),
    )


def _best_support_move(
    source: Planet,
    my_planets: List[Planet],
    available: int,
    threat_profiles: Dict[int, ThreatProfile],
    planned_support: Dict[int, int],
    friendly_fleets: List[FleetInfo],
    enemy_fleets: List[FleetInfo],
    angular_velocity: float,
) -> Optional[tuple[int, float, int, int]]:
    best_choice = None
    best_score = float("-inf")

    for target in my_planets:
        if target.id == source.id:
            continue

        profile = threat_profiles.get(target.id)
        if not profile or not profile.threatened:
            continue

        eta = _travel_time(source, target)
        ships_needed, _, _, predicted_x, predicted_y = _defense_requirement(
            target,
            eta,
            friendly_fleets,
            enemy_fleets,
            angular_velocity,
            planned_support.get(target.id, 0),
        )
        if ships_needed <= 0:
            continue

        ships_to_send = min(available, ships_needed)
        if ships_to_send <= 0:
            continue

        score = _defense_score(source, target, eta, ships_to_send, profile)
        if score > best_score:
            best_score = score
            best_choice = (
                target.id,
                _angle_to_point(source.x, source.y, predicted_x, predicted_y),
                ships_to_send,
                target.id,
            )

    return best_choice


def _best_capture_move(
    mode: str,
    source: Planet,
    targets: List[Planet],
    available: int,
    friendly_fleets: List[FleetInfo],
    enemy_fleets: List[FleetInfo],
    angular_velocity: float,
    planned_capture: Dict[int, int],
) -> Optional[tuple[int, float, int, int]]:
    best_choice = None
    best_score = float("-inf")

    for target in targets:
        if mode == "expand" and target.owner != -1:
            continue
        if mode == "attack" and target.owner in (-1, source.owner):
            continue

        eta = _travel_time(source, target)
        ships_needed, _, enemy_inbound, predicted_x, predicted_y = _capture_requirement(
            target,
            eta,
            friendly_fleets,
            enemy_fleets,
            angular_velocity,
            planned_capture.get(target.id, 0),
        )
        if ships_needed <= 0 or ships_needed > available:
            continue

        if mode == "attack":
            close_enough = eta <= 4.5
            weak_enough = ships_needed <= max(10, int(available * 0.65))
            if not (close_enough and weak_enough):
                continue
            score = _attack_score(source, target, eta, ships_needed, enemy_inbound, available)
        else:
            score = _expand_score(source, target, eta, ships_needed, enemy_inbound, available)

        if score > best_score:
            best_score = score
            best_choice = (
                target.id,
                _angle_to_point(source.x, source.y, predicted_x, predicted_y),
                ships_needed,
                target.id,
            )

    return best_choice


def agent(obs):
    player = obs.get("player", 0) if isinstance(obs, dict) else obs.player
    raw_planets = obs.get("planets", []) if isinstance(obs, dict) else obs.planets
    angular_velocity = _angular_velocity(obs)

    planets = [Planet(*planet) for planet in raw_planets]
    my_planets = _friendly_planets(planets, player)
    targets = [planet for planet in planets if planet.owner != player]
    enemy_planets = _enemy_planets(planets, player)

    fleets = _parse_fleets(obs)
    friendly_fleets = [fleet for fleet in fleets if fleet.owner == player]
    enemy_fleets = [fleet for fleet in fleets if fleet.owner not in (-1, player)]

    moves = []
    planned_capture: Dict[int, int] = {}
    planned_support: Dict[int, int] = {}

    if not my_planets or not targets:
        return moves

    threat_profiles = _evaluate_threats(my_planets, enemy_planets, friendly_fleets, enemy_fleets, angular_velocity)
    mode = _select_mode(
        my_planets,
        targets,
        enemy_planets,
        friendly_fleets,
        enemy_fleets,
        threat_profiles,
        angular_velocity,
    )

    for source in _source_order(mode, my_planets, threat_profiles, enemy_planets):
        reserve = _adjusted_defense_reserve(source, enemy_planets, threat_profiles, mode)
        available = int(source.ships - reserve)
        if available <= 0:
            continue

        chosen_move = None
        if mode == "defend":
            chosen_move = _best_support_move(
                source,
                my_planets,
                available,
                threat_profiles,
                planned_support,
                friendly_fleets,
                enemy_fleets,
                angular_velocity,
            )
            if chosen_move is None:
                chosen_move = _best_capture_move(
                    "expand",
                    source,
                    targets,
                    available,
                    friendly_fleets,
                    enemy_fleets,
                    angular_velocity,
                    planned_capture,
                )
        elif mode == "attack":
            chosen_move = _best_capture_move(
                "attack",
                source,
                targets,
                available,
                friendly_fleets,
                enemy_fleets,
                angular_velocity,
                planned_capture,
            )
            if chosen_move is None:
                chosen_move = _best_capture_move(
                    "expand",
                    source,
                    targets,
                    available,
                    friendly_fleets,
                    enemy_fleets,
                    angular_velocity,
                    planned_capture,
                )
        else:
            chosen_move = _best_capture_move(
                "expand",
                source,
                targets,
                available,
                friendly_fleets,
                enemy_fleets,
                angular_velocity,
                planned_capture,
            )
            if chosen_move is None:
                chosen_move = _best_capture_move(
                    "attack",
                    source,
                    targets,
                    available,
                    friendly_fleets,
                    enemy_fleets,
                    angular_velocity,
                    planned_capture,
                )

        if chosen_move is None:
            continue

        target_id, angle, ships_to_send, planned_id = chosen_move
        moves.append([source.id, angle, ships_to_send])
        if mode == "defend" and any(planet.id == target_id and planet.owner == player for planet in my_planets):
            planned_support[planned_id] = planned_support.get(planned_id, 0) + ships_to_send
        else:
            planned_capture[planned_id] = planned_capture.get(planned_id, 0) + ships_to_send

    return moves
