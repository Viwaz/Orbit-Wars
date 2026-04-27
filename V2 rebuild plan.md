# V2 Rebuild Plan: Threat-Aware Reserves

## Summary
This rebuild starts from the stable v2 timing-based agent and adds only one defensive improvement from the v3 experiment: threat-aware reserve sizing. The core targeting loop, arrival-based aiming, and neutral-first scoring are intentionally preserved to avoid the broader regression introduced by global mode switching.

## Core Design
- Keep the existing v2 policy:
  - one-pass source iteration
  - arrival-time target prediction
  - neutral expansion preference
  - conservative nearby enemy attack filter
- Add a small threat layer used only for reserve adjustment:
  - parse visible fleets from the observation
  - estimate friendly and enemy inbound ships to owned planets over a short horizon
  - add a light nearby-enemy pressure term
  - mark a planet as threatened only when projected pressure exceeds projected support
- Adjust reserves conservatively:
  - reuse the old production-and-distance reserve as the base
  - add a limited extra reserve only when a threat deficit exists
  - cap the extra reserve to avoid turning the bot overly passive

## Debugging
- A module-level `DEBUG` flag defaults to `False`
- When enabled, the agent prints compact per-source summaries:
  - source id
  - final reserve
  - threatened flag
  - chosen target id, if any
  - ships sent
- The logging is intentionally small so Kaggle agent logs remain readable

## Why This Rebuild
- v2 outperformed v3 on the ladder
- v3 likely regressed because it changed too many things at once:
  - global mode switching
  - broad defensive behavior
  - more rigid tactical branching
- This rebuild isolates the lowest-risk defensive idea without disrupting v2’s expansion tempo

## Future Follow-Ups
- If this rebuild helps, the next safe extension is visible-fleet-aware target sizing
- If it regresses, revert to pure v2 and use the debug output to inspect exposure cases before adding more logic
