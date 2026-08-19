# G1 receding relative-goal follower

`g1_receding_relative_goal_follower.py` is an experimental, supervised local
goal controller for the G1 on a compliant floor. It is separate from the
previous live-tested probes so their behavior and evidence remain unchanged.

## What it changes

The target is converted once from startup body coordinates into `odom_lio`.
The controller then repeats:

1. choose one body translation axis from a stable endpoint;
2. send one bounded velocity pulse;
3. send a redundant zero-velocity burst;
4. wait for a robust one-second cluster of settled FAST-LIO poses;
5. recompute the error to the original target.

When deviation from the original route reaches 3 cm, a usable lateral error
is corrected before another longitudinal pulse. This prevents the old x-first
policy from continuing forward/backward while compliant-floor gait drift is
already growing sideways.

Settling now checks every pose in the final window against a median/circular
mean pose. Matching first and last endpoints are therefore not enough to hide
an oscillation in the middle of the window.

## Fixed safety envelope

- Goal distance: greater than 7 cm and at most 30 cm.
- This first gate accepts longitudinal goals only: `--left 0`.
- Default: at most 6 corrections and 45 seconds.
- Hard maximum: 8 corrections and 60 seconds.
- Longitudinal command: `0.20 m/s`; lateral command: `0.15 m/s`.
- One non-zero translation axis per pulse; `omega` is always zero.
- Hard route deviation: 15 cm; radial geofence: 55 cm.
- Settled-endpoint travel budget: 75 cm.
- FAST-LIO must have one fresh publisher with exact
  `odom_lio -> base_footprint` frames.
- Start state must be exact FSM 501, `fsm_mode 0`; runtime modes are limited to
  0 and 1.
- The script contains no FSM transition and does not exit walking mode.
- Every request uses a 250 ms watchdog. After the command phase begins, every
  exit attempts five final stop requests.
- Trace files are created with exclusive, non-overwriting semantics.

The flags `--feet-loaded`, `--harness`, `--clear-area`, and
`--operator-ready` are operator attestations, not sensor measurements.

## Deliberately unsupported

This first gate does **not** consume an RTAB-Map `map` goal, a dashboard click,
a Nav2 path, a costmap, RGB-D obstacles, or dynamic obstacles. It does not
claim autonomous navigation. Those require a validated `map -> odom_lio`
localization contract, validated footprint/calibration, and a separate
supervised path-execution boundary.

## Offline check

The following is a dry run. It creates no ROS node, DDS participant, SDK
client, lock, trace, or robot command:

```bash
cd ~/unitree_g1_vibes
source activate.sh

python3 g1_receding_relative_goal_follower.py \
  --interface eno2 \
  --forward 0.25 \
  --left 0
```

Focused tests:

```bash
cd ~/unitree_g1_vibes
source activate.sh

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q \
  tests/test_g1_receding_relative_goal_follower.py
```

## Future supervised live gate

Do not execute until the isolated FAST-LIO stack has passed its stationary
preflight and `/g1/lio/odom` is live. The execute path additionally requires
the exact confirmation token:

```text
G1 RECEDING RELATIVE GOAL
```

Use a new trace filename on every attempt. A live test should start with one
25 cm goal in a clear, supervised area. Inspect the settled action sequence,
final error, maximum route deviation, safety events, and physical displacement
before attempting another direction.

## Files

- `g1_receding_relative_goal_follower.py`: command-capable controller; dry-run
  by default.
- `tests/test_g1_receding_relative_goal_follower.py`: deterministic offline
  recovery, settling, safety-boundary, and side-effect tests.
- `telemetry/navigation/*.json`: non-overwriting live traces when execution is
  explicitly authorized.
