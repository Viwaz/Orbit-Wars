"""
Orbit Wars v3.4 agent.

This version keeps the v3.3 opening and pressure logic and adds:
- conservative evacuation from clearly doomed planets
- safer ship preservation into stronger owned planets
- the same arrival-based targeting, reserves, and opening tempo heuristics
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

DEBUG = False
BOARD_CENTER_X = 50.0
BOARD_CENTER_Y = 50.0
SHIP_SPEED_ESTIMATE = 6.0
FLEET_ETA_TOLERANCE = 1.5
THREAT_HORIZON = 8.0
MIN_POST_ATTACK_GARRISON = 8
OPENING_STEPS_4P = 90
MIN_DOOMED_GARRISON = 3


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
    doomed: bool


def _distance(a: Planet, b: Planet) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _distance_to_point(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.hypot(x1 - x2, y1 - y2)


def _angle_to_point(source_x: float, source_y: float, target_x: float, target_y: float) -> float:
    return math.atan2(target_y - source_y, target_x - source_x)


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
    return _travel_time_between_points(source.x, source.y, target.x, target.y)


def _fleet_eta_to_point(fleet: FleetInfo, target_x: float, target_y: float) -> float:
    return _travel_time_between_points(fleet.x, fleet.y, target_x, target_y)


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


def _target_eta_for_ships(target: Planet, eta: float) -> float:
    if target.owner == -1:
        return eta
    return eta / SHIP_SPEED_ESTIMATE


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
        doomed = deficit > max(10.0, future_ships * 0.55)
        profiles[planet.id] = ThreatProfile(
            enemy_inbound=enemy_inbound,
            friendly_inbound=friendly_inbound,
            pressure=pressure,
            deficit=deficit,
            threatened=threatened,
            doomed=doomed,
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


def _player_count(planets: List[Planet]) -> int:
    owners = {planet.owner for planet in planets if planet.owner >= 0}
    return len(owners)


def _is_four_player_opening(obs, planets: List[Planet]) -> bool:
    step = obs.get("step", 0) if isinstance(obs, dict) else getattr(obs, "step", 0)
    return _player_count(planets) >= 4 and step <= OPENING_STEPS_4P


def _opening_reserve_adjustment(
    reserve: int,
    threatened: bool,
    is_four_player_opening: bool,
) -> int:
    if threatened or not is_four_player_opening:
        return reserve
    return max(MIN_POST_ATTACK_GARRISON, reserve - 4)


def _attack_window(
    source: Planet,
    target: Planet,
    available: int,
    ships_needed: int,
    threatened: bool,
    is_four_player_opening: bool,
) -> bool:
    if threatened or target.owner == -1:
        return False

    eta = _travel_time(source, target)
    if eta > (12 if is_four_player_opening else 18):
        return False

    if ships_needed > max(10 if is_four_player_opening else 12, int(available * (0.55 if is_four_player_opening else 0.72))):
        return False

    return target.production >= 3 or ships_needed <= max(6, int(available * 0.45))


def _reserve_with_attack_window(
    source: Planet,
    target: Planet,
    base_reserve: int,
    threatened: bool,
    ships_needed: int,
    is_four_player_opening: bool,
) -> int:
    if not _attack_window(
        source,
        target,
        int(source.ships - base_reserve),
        ships_needed,
        threatened,
        is_four_player_opening,
    ):
        return base_reserve

    relaxed_reserve = max(MIN_POST_ATTACK_GARRISON, base_reserve - 4)
    if source.ships - ships_needed < relaxed_reserve:
        return base_reserve
    return relaxed_reserve


def _debug_log(
    source_id: int,
    reserve: int,
    threatened: bool,
    doomed: bool,
    deficit: float,
    target_id: int | None,
    target_type: str,
    ships_sent: int,
) -> None:
    if not DEBUG:
        return
    print(
        f"src={source_id} reserve={reserve} threatened={int(threatened)} "
        f"doomed={int(doomed)} safe={int(not threatened)} deficit={max(0.0, deficit):.1f} "
        f"target={target_id if target_id is not None else '-'} type={target_type} ships={ships_sent}"
    )


def _evacuation_target_score(
    source: Planet,
    target: Planet,
    target_profile: ThreatProfile | None,
) -> float:
    target_deficit = target_profile.deficit if target_profile else 0.0
    threat_bonus = 6.0 if not (target_profile and target_profile.threatened) else 0.0
    value_bonus = target.production * 4.0
    distance_penalty = _travel_time(source, target) * 1.4
    deficit_penalty = max(0.0, target_deficit) * 2.0
    return threat_bonus + value_bonus - distance_penalty - deficit_penalty


def _best_evacuation_move(
    source: Planet,
    my_planets: List[Planet],
    threat_profiles: Dict[int, ThreatProfile],
    planned_support: Dict[int, int],
    reserve: int,
) -> tuple[int, float, int, int] | None:
    source_profile = threat_profiles.get(source.id)
    if not source_profile or not source_profile.doomed:
        return None

    best_target = None
    best_score = float("-inf")

    for target in my_planets:
        if target.id == source.id:
            continue

        target_profile = threat_profiles.get(target.id)
        if target_profile and target_profile.doomed:
            continue

        score = _evacuation_target_score(source, target, target_profile)
        if score > best_score:
            best_score = score
            best_target = target

    if best_target is None:
        return None

    already_planned = planned_support.get(best_target.id, 0)
    ships_to_send = max(0, int(source.ships - min(MIN_DOOMED_GARRISON, reserve)))
    if ships_to_send <= 0:
        return None

    ships_to_send = max(0, ships_to_send - already_planned)
    if ships_to_send <= 0:
        return None

    angle = _angle_to_point(source.x, source.y, best_target.x, best_target.y)
    return best_target.id, angle, ships_to_send, best_target.id


def _target_score(
    source: Planet,
    target: Planet,
    eta: float,
    ships_needed: int,
    is_neutral: bool,
    available: int,
    threatened: bool,
    is_four_player_opening: bool,
) -> float:
    distance = math.hypot(predicted_x - source.x, predicted_y - source.y)
    efficiency = target.production / max(ships_needed, 1)
    neutral_bonus = 8.0 if is_neutral else -3.0
    capture_bonus = 2.5 if ships_needed <= source.ships * 0.35 else 0.0
    score = neutral_bonus + (efficiency * 30.0) + capture_bonus - (distance * 0.45)

    if not is_neutral:
        weak_now = ships_needed <= max(8, int(available * 0.4))
        if _attack_window(source, target, available, ships_needed, threatened, is_four_player_opening):
            score += 10.0
        if weak_now:
            score += 4.0
        if is_four_player_opening:
            score -= 6.0
    else:
        score -= 1.5
        if is_four_player_opening:
            score += 6.5
            if ships_needed <= max(8, int(available * 0.45)):
                score += 3.0

    return score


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

    fleets = _parse_fleets(obs)
    friendly_fleets = [fleet for fleet in fleets if fleet.owner == player]
    enemy_fleets = [fleet for fleet in fleets if fleet.owner not in (-1, player)]

    moves = []
    planned_ships: Dict[int, int] = {}
    planned_support: Dict[int, int] = {}

    if not my_planets or not targets:
        return moves

    threat_profiles = _evaluate_threats(my_planets, enemy_planets, friendly_fleets, enemy_fleets, angular_velocity)
    four_player_opening = _is_four_player_opening(obs, planets)

    for source in sorted(my_planets, key=lambda planet: (-planet.ships, planet.id)):
        reserve = _defense_reserve(source, enemy_planets, threat_profiles)
        profile = threat_profiles.get(source.id)
        threatened = bool(profile and profile.threatened)
        doomed = bool(profile and profile.doomed)
        deficit = profile.deficit if profile else 0.0
        reserve = _opening_reserve_adjustment(reserve, threatened, four_player_opening)
        available = int(source.ships - reserve)
        if available <= 0:
            evacuation = _best_evacuation_move(source, my_planets, threat_profiles, planned_support, reserve)
            if evacuation is not None:
                target_id, angle, ships_to_send, planned_id = evacuation
                moves.append([source.id, angle, ships_to_send])
                planned_support[planned_id] = planned_support.get(planned_id, 0) + ships_to_send
                _debug_log(source.id, reserve, threatened, doomed, deficit, target_id, "O", ships_to_send)
                continue
            _debug_log(source.id, reserve, threatened, doomed, deficit, None, "-", 0)
            continue

        best_target = None
        best_score = float("-inf")
        best_ships = 0
        best_angle = 0.0
        best_target_type = "-"
        best_reserve = reserve

        evacuation = _best_evacuation_move(source, my_planets, threat_profiles, planned_support, reserve)
        if evacuation is not None:
            target_id, angle, ships_to_send, planned_id = evacuation
            moves.append([source.id, angle, ships_to_send])
            planned_support[planned_id] = planned_support.get(planned_id, 0) + ships_to_send
            _debug_log(source.id, reserve, threatened, doomed, deficit, target_id, "O", ships_to_send)
            continue

        for target in targets:
            already_planned = planned_ships.get(target.id, 0)
            eta = _travel_time(source, target)
            predicted_x, predicted_y = _predict_target_position(target, eta, angular_velocity)
            predicted_ships = _predict_target_ships(target, _target_eta_for_ships(target, eta))
            ships_needed = int(predicted_ships + 1 - already_planned)
            if ships_needed <= 0:
                continue

            is_neutral = target.owner == -1
            candidate_reserve = _reserve_with_attack_window(
                source,
                target,
                reserve,
                threatened,
                ships_needed,
                four_player_opening,
            )
            candidate_available = int(source.ships - candidate_reserve)
            if ships_needed > candidate_available:
                continue

            if not is_neutral:
                close_enough = eta <= (18 if four_player_opening else 24)
                weak_enough = ships_needed <= max(
                    9 if four_player_opening else 12,
                    int(candidate_available * (0.5 if four_player_opening else 0.68)),
                )
                if not (close_enough and weak_enough):
                    continue

            score = _target_score(
                source,
                target,
                predicted_x,
                predicted_y,
                ships_needed,
                is_neutral,
                candidate_available,
                threatened,
                four_player_opening,
            )
            if score > best_score or (
                math.isclose(score, best_score) and best_target is not None and target.id < best_target.id
            ):
                best_target = target
                best_score = score
                best_ships = ships_needed
                best_angle = _angle_to_point(source.x, source.y, predicted_x, predicted_y)
                best_target_type = "N" if is_neutral else "E"
                best_reserve = candidate_reserve

        if best_target is None:
            _debug_log(source.id, reserve, threatened, doomed, deficit, None, "-", 0)
            continue

        reserve = best_reserve
        moves.append([source.id, best_angle, best_ships])
        planned_ships[best_target.id] = planned_ships.get(best_target.id, 0) + best_ships
        _debug_log(source.id, reserve, threatened, doomed, deficit, best_target.id, best_target_type, best_ships)

    return moves
