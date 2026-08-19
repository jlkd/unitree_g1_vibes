# G1 direct-control progress — 2026-07-27

## Stop state

Work stopped because the robot battery is low. No further robot command should
be sent until the battery is charged.

- Robot-facing interface used: `eno2` (`192.168.123.222/24`).
- Arm preflight observed factory `ai` ownership, FSM `802`, and `fsm_mode 0`.
- The final arm process exited with code 0.
- The `rt/arm_sdk` publisher was closed.
- The factory `g1_arm_example` service reported restored.
- No right-leg hardware command has been sent.

## Verified arm result

Two guarded tests completed successfully:

1. No-displacement ownership smoke test: acquired `rt/arm_sdk` at the freshly
   measured live upper-body pose, held it for one second, released ownership,
   closed DDS, and restored `g1_arm_example`.
2. Left shoulder-roll test: global joint 16 moved `+5 deg` over 3 seconds,
   held for 0.5 seconds, returned to the captured pose, released ownership,
   closed DDS, and restored `g1_arm_example`.

The final read-only sample showed the returned left shoulder roll at about
`0.151 rad` (`8.66 deg`) with `dq` near zero. The pre-test settled value was
about `0.152 rad`, so telemetry confirms the out-and-back return.

## Important arm handoff finding

Early ownership attempts were stopped by the velocity watchdog. The issue was
the handoff packet, not the requested five-degree trajectory. The corrected
packet follows the current official high-level `rt/arm_sdk` example:

- stop `g1_arm_example` before custom arm ownership and restore it afterward;
- recapture all upper-body positions immediately before ownership;
- first ownership packet uses weight slot 29 `q=1.0` at that live pose;
- joints 12..28 use `kp=60`, `kd=1.5`, `dq=0`, and `tau=0`;
- leave `LowCmd.mode_machine` and every `MotorCmd.mode` at generated defaults;
- never write leg slots 0..11;
- release weight smoothly to zero, close the publisher, then restore service.

The older slow ownership ramp allowed an arm transient after the factory arm
service was stopped. It should not be restored. `MotorCmd.mode=1` belongs to
the low-level command path and must not be copied into `rt/arm_sdk`.

On a speed, torque, timing, or feedback fault, the current controller sends one
best-effort weight-zero packet, skips a positive-weight recovery trajectory,
closes the publisher, and restores the factory arm service.

## Files

- `g1_left_arm_lift_test.py`: verified guarded Python arm CLI.
- `LEFT_ARM_LIFT_TEST.md`: arm usage and safety guide.
- `tests/test_g1_left_arm_lift_test.py`: 10 passing offline tests.
- `g1_native_control/g1_suspended_right_leg_userctrl_test.cpp`: suspended-only
  right-leg controller; not tested on hardware.
- `g1_native_control/README.md`: right-leg build and execution guide.
- `build/g1_native_control/bin/g1_suspended_right_leg_userctrl_test`: built
  native right-leg executable.

## Commands for the next charged session

Arm dry run (no DDS/RPC or robot contact):

```bash
cd ~/unitree_g1_vibes
source activate.sh
python3 g1_left_arm_lift_test.py \
  --interface eno2 \
  --shoulder-pitch-deg 0 \
  --shoulder-roll-deg 5 \
  --elbow-deg 0
```

Arm ownership-only smoke test:

```bash
python3 g1_left_arm_lift_test.py \
  --interface eno2 \
  --shoulder-pitch-deg 0 \
  --shoulder-roll-deg 5 \
  --elbow-deg 0 \
  --ownership-smoke-test \
  --manage-factory-arm-service \
  --execute
```

Verified five-degree arm motion:

```bash
python3 g1_left_arm_lift_test.py \
  --interface eno2 \
  --shoulder-pitch-deg 0 \
  --shoulder-roll-deg 5 \
  --elbow-deg 0 \
  --manage-factory-arm-service \
  --execute
```

Both hardware commands require typing the exact phrase printed by the tool.

Right-leg dry run and offline self-test:

```bash
cd ~/unitree_g1_vibes
./build/g1_native_control/bin/g1_suspended_right_leg_userctrl_test --iface eno2
./build/g1_native_control/bin/g1_suspended_right_leg_userctrl_test --self-test
```

Do not execute the right-leg hardware path while the feet are on the ground.
At the next session, first charge the battery and explicitly confirm that the
robot is secured on a rated hanger with both feet clear. Only then enter
Damping/FSM 1 and use the hardware command documented in
`g1_native_control/README.md`.

## Resumed suspended-leg test — 2026-07-28

After the operator confirmed adequate battery, rated suspension, both feet
clear, sweep clearance, and remote/e-stop readiness:

- `eno2` and `192.168.123.161` connectivity passed;
- the controller's offline self-tests passed;
- the robot was switched from FSM 802 to FSM 1 and FSM 1 was read back;
- the original `-0.20/+0.40/-0.20 rad` profile was rejected before ownership
  because the captured ankle (`-0.639 rad`) plus its offset crossed the guarded
  limit; no command or ownership change occurred on that attempt;
- a reduced profile was executed: hip `-0.10 rad`, knee `+0.20 rad`, ankle
  unchanged, 3-second ramp, 0.5-second hold;
- captured targets were hip `-0.139 -> -0.239 rad`, knee `0.831 -> 1.031 rad`,
  ankle `-0.639 -> -0.639 rad`;
- user control held all 29 joints, completed the lift and return, and reported
  internal PASSIVE control restored;
- final readback was FSM 1, hip about `-0.140 rad`, knee about `0.827 rad`, and
  selected-joint velocities near zero.

No feet-loaded leg control has been attempted. The reduced verified profile is
now the executable's default and the recommended first suspended test.

### Larger suspended profile

After the reduced profile passed, the operator explicitly approved a doubled
motion. The following profile also completed successfully:

- hip delta `-0.20 rad` (`-11.5 deg`);
- knee delta `+0.40 rad` (`+22.9 deg`);
- ankle unchanged;
- 4-second cosine ramp each way and 1-second lifted hold;
- captured hip `-0.142 -> -0.342 rad`, knee `0.789 -> 1.189 rad`, ankle
  `-0.660 -> -0.660 rad`;
- internal PASSIVE control restored and FSM 1 verified afterward;
- final readback: hip about `-0.153 rad`, knee `0.791 rad`, ankle `-0.660 rad`,
  with near-zero joint rates.

This profile remains strictly suspended-only. It does not provide balance
control and is not authorization for a feet-loaded single-leg motion.

### Suspended 30-degree left-elbow profile

The direct user-control probe was extended with a left-elbow-only mode. Offline
tests verify that only global joint 18 changes in the target, the live absolute
joint limit is enforced, frozen-elbow tracking is detected, all 29 motors are
held during ownership, and internal PASSIVE restoration is retried.

The operator requested and approved a clearly visible 30-degree test:

- captured elbow `1.446 rad` (`82.8 deg`);
- extension delta `-0.523599 rad` (`-30.0 deg`);
- target `0.922 rad` (`52.8 deg`);
- 4-second cosine ramp, 1-second hold, and 4-second return;
- sequence completed with exit code 0;
- internal PASSIVE restored and FSM 1 verified;
- final Damping readback about `1.422 rad` with near-zero velocity.

No finger command was involved. The installed hands are mechanically static;
this test controlled the left elbow actuator only while holding all other
joint targets at their captured values.
