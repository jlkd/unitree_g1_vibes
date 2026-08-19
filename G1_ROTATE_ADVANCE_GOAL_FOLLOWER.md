# G1 rotate-then-advance relative-goal follower

`g1_rotate_advance_goal_follower.py` is the second supervised local-navigation
gate. It follows the accepted 25 cm marked run, where FAST-LIO and the physical
floor measurement agreed to the available measurement precision but lateral
strafe corrections were not repeatable on the soft mat.

## Policy

The controller latches one body-relative goal into `odom_lio` at the initial
robust settled pose. It then repeats one of two mutually exclusive actions:

1. yaw-only pulse, zero burst, settle, remeasure; or
2. forward-only pulse, zero burst, settle, remeasure.

The desired heading is recomputed from the latest robust settled pose to the
same fixed goal. No command combines translation and yaw, and `vy` is always
zero. This is a differential-drive-style local gate; it does not assume that a
lateral G1 step has a repeatable displacement on the compliant mat.

## First live envelope

- Body goal: greater than 10 cm and at most 30 cm.
- Forward component must be positive.
- Initial bearing is limited to plus or minus 45 degrees.
- Rough-goal tolerance: 10 cm.
- Heading correction threshold: 8 degrees.
- Yaw command: `+/-0.25 rad/s` for 0.35 through 1.00 seconds.
- Forward command: `0.20 m/s` for 0.35 through 0.75 seconds.
- Default limit: 10 actions and 75 seconds; hard limits are 12 actions and
  90 seconds.
- Every pulse is followed by five immediate stop requests and a robust
  one-second settled-pose window.
- Start state must be exact FSM 501, `fsm_mode 0`; runtime modes may only be 0
  or 1. The tool never changes FSM.
- `/g1/lio/odom` must have exactly one fresh publisher and exact
  `odom_lio -> base_footprint` frames.
- Each request carries the factory 250 ms watchdog. Every command-phase exit
  attempts five final zero requests.
- A cooperative command-owner lock prevents another reviewed tool from
  commanding at the same time.
- JSON output is non-overwriting and retains the last robust endpoint on a
  bounded abort.

The execute flags are operator attestations. They are not measurements from a
foot-force sensor or an obstacle detector.

## Unsupported

This is not autonomous navigation. It accepts no dashboard click, RTAB-Map
`map` goal, Nav2 path, costmap, RGB-D obstacle, or dynamic obstacle. It makes no
mode transition. The passive dashboard remains a separate observer.

## Offline validation

Dry run (no ROS node, DDS participant, SDK client, lock, file, or command):

```bash
cd ~/unitree_g1_vibes
source activate.sh

python3 g1_rotate_advance_goal_follower.py \
  --interface eno2 \
  --forward 0.25 \
  --left 0.10
```

Tests:

```bash
cd ~/unitree_g1_vibes

PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -q \
  tests/test_g1_rotate_advance_goal_follower.py \
  tests/test_g1_receding_relative_goal_follower.py \
  tests/test_g1_relative_goal_probe.py \
  tests/test_g1_pulsed_relative_goal_probe.py \
  tests/test_g1_bounded_planar_probe.py \
  tests/test_g1_bounded_turn_smoke.py
```

## First supervised live test

The proposed first target is 25 cm forward and 10 cm left, or 26.9 cm at a
21.8-degree bearing. First start the already-reviewed passive FAST-LIO,
RTAB-Map, and dashboard runner using the current-boot schema-v2 DDS baseline.
Do not start a second dashboard or LIO owner.

After that runner reports that mapping observation has started, use a separate
terminal:

```bash
cd ~/unitree_g1_vibes
source activate.sh

python3 g1_rotate_advance_goal_follower.py \
  --interface eno2 \
  --forward 0.25 \
  --left 0.10 \
  --max-duration 75 \
  --max-actions 10 \
  --output telemetry/navigation/live_rotate_advance_f025_l010_01.json \
  --execute \
  --feet-loaded \
  --harness \
  --clear-area \
  --operator-ready \
  --confirmation 'G1 ROTATE ADVANCE RELATIVE GOAL'
```

Use a new trace filename for every attempt. The first run should be physically
marked and measured as forward, left/right, straight-line displacement, and
approximate final heading. `Ctrl+C` requests cleanup; the SDK watchdog also
expires a command after 250 ms if refresh stops.
