# V3 Plan: Threat-Aware Mode Switching

## Summary
Version 3 upgrades the agent from a timing-aware expander into a simple adaptive controller. The bot now evaluates visible threat, selects a single global mode each turn, and applies arrival-based tactical execution under that mode. The three modes are:

- `expand`: take efficient neutral planets while staying safe
- `defend`: reinforce threatened owned planets before speculative growth
- `attack`: pressure enemy planets when defense is stable and enemy captures are favorable

The submission contract remains unchanged: `main.py` is still the Kaggle upload file and the last function remains `agent(obs)`.

## Core Design
- Threat evaluation uses three inputs:
  - visible enemy fleets likely to arrive soon
  - visible friendly fleets likely to support soon
  - nearby enemy planets as local pressure
- Mode selection uses one global mode per turn:
  - `defend` when an important planet is materially threatened
  - `attack` when enemy captures outperform neutral expansion and defense is stable
  - `expand` otherwise
- Tactical execution keeps arrival-based prediction from v2:
  - orbiting targets are aimed at their predicted arrival position
  - owned and enemy planets grow ships over ETA
  - visible fleets are counted conservatively if they can plausibly arrive by the same ETA window

## Implementation Notes
- The agent keeps separate planning ledgers for:
  - support already committed to owned planets
  - capture ships already committed to non-owned targets
- Defense reserves are no longer static:
  - the old production-and-distance reserve remains the base
  - threatened planets hold back additional ships
  - defense mode prefers less-threatened sources when sending reinforcements
- v3 deliberately stays short of full simulation:
  - no exact combat sequencing
  - no comet-path logic
  - no synchronized multi-source attack timing

## Test Focus
- Threat detection:
  - incoming enemy fleets should increase threat on owned planets
  - friendly inbound fleets should offset threat
- Mode selection:
  - safe boards should prefer `expand`
  - threatened core planets should force `defend`
  - strong enemy opportunities should allow `attack`
- Tactical validation:
  - support launches should be possible in `defend`
  - neutral captures should still work in `expand`
  - enemy capture sizing should include visible fleet pressure in `attack`

## Future Follow-Ups
- Replace conservative fleet-window accounting with ordered arrival simulation
- Add multi-source attack coordination
- Add comet-aware targeting and hazard avoidance
- Add replay instrumentation for explicit mode and threat debugging
