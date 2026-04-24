# V2 Plan: Arrival-Based Target Timing

## Summary
Upgrade the current rule-based agent so target selection and firing angles are based on the target’s predicted state at fleet arrival, not its current snapshot. Keep the submission entrypoint as `main.py` for Kaggle upload compatibility. The first timing upgrade will stay intentionally narrow: predict future target position and future ship count on arrival, then use that future state in scoring and launch decisions.

## Key Changes
- Add a small prediction layer inside the agent logic:
  - Read `angular_velocity` from the observation.
  - Classify whether a planet is orbiting or stationary using its current position relative to the center and the known orbit rule from the competition notes.
  - Estimate fleet travel time from source to target using the same distance measure the bot already uses for targeting.
  - Predict the target planet’s position at arrival time.
  - Predict the target’s ship count at arrival time using current owner and production only.
- Replace current-snapshot targeting with arrival-state targeting:
  - Compute launch angle toward the predicted future target position.
  - Replace `ships_needed = target.ships + 1` with `predicted_target_ships + 1`.
  - Score targets using predicted arrival distance/angle viability and predicted ships needed.
  - Keep the existing “prefer neutral, conservative on enemies” behavior, but apply it to predicted arrival state.
- Preserve the current overall structure:
  - Keep defense reserve logic unchanged for v2.
  - Keep one-pass source-planet iteration and `planned_ships` tracking.
  - Keep the public agent entrypoint as the last `def agent(obs)` in `main.py`.
- Handle naming without breaking submission:
  - Do not replace Kaggle’s submission entrypoint with only `submission.py`.
  - If a rename is still desired during implementation, use `submission.py` as the internal logic module and keep `main.py` as the upload file that exposes `agent(obs)`.

## Implementation Details
- Introduce helper functions for:
  - extracting `angular_velocity` safely from `obs`;
  - deciding whether a planet should be treated as orbiting;
  - predicting `(x, y)` at arrival for orbiting planets;
  - predicting future ship count at arrival;
  - computing target score from predicted state.
- Use these defaults:
  - Center is `(50, 50)`.
  - Stationary planets keep current `(x, y)`.
  - Neutral planets do not gain production before capture.
  - Owned/enemy planets gain `production * ETA`, rounded conservatively so the bot does not under-send.
  - ETA is derived from current source-target distance with the same movement assumption already implicit in v1; do not add a new physics model in this step.
- Keep v2 deliberately out of scope:
  - no comet-path targeting;
  - no visible incoming-fleet accounting;
  - no multi-source synchronized attacks;
  - no defense rewrite.

## Test Plan
- Static behavior checks against crafted observations:
  - Orbiting neutral target: launch angle should differ from the current-position angle and point ahead of motion.
  - Stationary target: predicted targeting should match or nearly match current v1 behavior.
  - Fast-growing enemy target: required ships should increase with longer ETA.
  - Neutral target: future ships should remain unchanged aside from current ships count.
  - Two candidate targets with similar current value but different ETA: bot should prefer the one with better arrival-state efficiency.
- Regression checks:
  - `agent(obs)` still returns a list of `[source_id, angle, ship_count]`.
  - No launches occur when available ships are at or below reserve.
  - `planned_ships` still prevents obvious oversending to the same target in one turn.
- Local comparison run:
  - Compare v1 and v2 on a small batch of local matches and inspect replays/logs for fewer “random-looking” launches and better early neutral captures.

## Assumptions
- We are implementing the narrow “arrival-only” version first.
- `main.py` remains the authoritative Kaggle upload file.
- The first timing pass will use only planet motion and production growth visible from the observation, not fleet interactions.
- Conservative rounding is preferred when estimating ships needed, to reduce near-miss captures.
