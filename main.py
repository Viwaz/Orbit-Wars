"""
Orbit Wars v1 agent.

This baseline is intentionally simple and explainable:
- keep a defense reserve on each owned planet
- prefer neutral expansion over risky enemy attacks
- score targets by production, required ships, and distance
- avoid over-committing by tracking planned launches per target
"""

import math
from typing import Dict, Iterable, List

from kaggle_environments.envs.orbit_wars.orbit_wars import Planet


def _distance(a: Planet, b: Planet) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _angle(a: Planet, b: Planet) -> float:
    return math.atan2(b.y - a.y, b.x - a.x)


def _enemy_planets(planets: Iterable[Planet], player: int) -> List[Planet]:
    return [planet for planet in planets if planet.owner not in (-1, player)]


def _defense_reserve(planet: Planet, enemy_planets: List[Planet]) -> int:
    reserve = max(8, planet.production * 3)
    if not enemy_planets:
        return reserve

    nearest_enemy = min(_distance(planet, enemy) for enemy in enemy_planets)
    if nearest_enemy < 20:
        reserve += 4
    if nearest_enemy < 12:
        reserve += 4
    return reserve


def _target_score(
    source: Planet,
    target: Planet,
    ships_needed: int,
    is_neutral: bool,
) -> float:
    distance = _distance(source, target)
    efficiency = target.production / max(ships_needed, 1)
    neutral_bonus = 8.0 if is_neutral else -3.0
    capture_bonus = 2.5 if ships_needed <= source.ships * 0.35 else 0.0
    return neutral_bonus + (efficiency * 30.0) + capture_bonus - (distance * 0.45)


def agent(obs):
    player = obs.get("player", 0) if isinstance(obs, dict) else obs.player
    raw_planets = obs.get("planets", []) if isinstance(obs, dict) else obs.planets

    planets = [Planet(*planet) for planet in raw_planets]
    my_planets = [planet for planet in planets if planet.owner == player]
    targets = [planet for planet in planets if planet.owner != player]
    enemy_planets = _enemy_planets(planets, player)

    moves = []
    planned_ships: Dict[int, int] = {}

    if not my_planets or not targets:
        return moves

    for source in sorted(my_planets, key=lambda planet: (-planet.ships, planet.id)):
        reserve = _defense_reserve(source, enemy_planets)
        available = int(source.ships - reserve)
        if available <= 0:
            continue

        best_target = None
        best_score = float("-inf")
        best_ships = 0

        for target in targets:
            already_planned = planned_ships.get(target.id, 0)
            ships_needed = int(target.ships + 1 - already_planned)
            if ships_needed <= 0 or ships_needed > available:
                continue

            is_neutral = target.owner == -1
            if not is_neutral:
                close_enough = _distance(source, target) <= 22
                weak_enough = ships_needed <= max(10, int(available * 0.55))
                if not (close_enough and weak_enough):
                    continue

            score = _target_score(source, target, ships_needed, is_neutral)
            if score > best_score or (
                math.isclose(score, best_score) and best_target is not None and target.id < best_target.id
            ):
                best_target = target
                best_score = score
                best_ships = ships_needed

        if best_target is None:
            continue

        moves.append([source.id, _angle(source, best_target), best_ships])
        planned_ships[best_target.id] = planned_ships.get(best_target.id, 0) + best_ships

    return moves
