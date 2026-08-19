# G1 native control probes

`g1_suspended_right_leg_userctrl_test` is a deliberately narrow, dry-run-first
test for a mechanically suspended 29-DoF G1. It uses Unitree's current official
full-body user-control route:

- subscribe to `rt/lowstate`;
- require FSM 1 (Damping/PASSIVE);
- publish all 29 joints on `rt/user_lowcmd`;
- call `SwitchToUserCtrl()`;
- smoothly coordinate right hip pitch, knee, and ankle pitch;
- return to the captured pose; and
- call `SwitchToInternalCtrl(PASSIVE)` on success, failure, or interrupt.

It does **not** use a foot-load or balance-state gate because this test is only
for a suspended robot. It retains command limits, a 100 ms low-state watchdog,
tracking-error checks, a rate limit, interrupt handling, and repeated
internal-control restoration attempts.

The normal and kd-only handover packets explicitly set `MotorCmd.mode = 1`.
This follows Unitree's documented HG low-command meaning (`1` enabled, `0`
disabled) instead of relying on the current `user_lowcmd` sample's implicit
default value. A selected-joint watchdog also aborts if hip, knee, or ankle
tracking error remains above 0.15 rad for 0.25 seconds.

Build:

```bash
cd ~/unitree_g1_vibes
cmake -S g1_native_control -B build/g1_native_control \
  -DUNITREE_SDK2_DIR="$HOME/unitree_sdk2"
cmake --build build/g1_native_control -j2
```

Safe dry run (does not initialize DDS):

```bash
./build/g1_native_control/bin/g1_suspended_right_leg_userctrl_test \
  --iface eno2
```

Offline command/watchdog/restoration tests (also no DDS):

```bash
./build/g1_native_control/bin/g1_suspended_right_leg_userctrl_test --self-test
```

Do not use the following sequence until the robot is physically suspended with
both feet clear, the remote's emergency Damping command is ready, and the full
body sweep volume is clear. Enter FSM 1 only after suspension:

```bash
/home/jykd/unitree_sdk2/build/bin/g1_loco_client \
  --network_interface=eno2 --damp

./build/g1_native_control/bin/g1_suspended_right_leg_userctrl_test \
  --iface eno2 --suspended --execute
```

Execution also requires the exact phrase printed by the program. The tool does
not switch the robot into Damping itself, and it returns ownership to internal
PASSIVE/Damping rather than enabling walking while the robot is still hung.

The current defaults are the first profile verified on hardware on 2026-07-28:
right hip pitch `-0.10 rad`, right knee `+0.20 rad`, ankle unchanged, 3-second
out/return ramps, and a 0.5-second hold. The captured Damping pose had ankle
pitch near `-0.639 rad`; the older `-0.20 rad` ankle offset was correctly
rejected before ownership because it crossed the guarded model limit. The
verified profile completed, returned to the captured pose, and restored FSM 1.

A larger profile was subsequently verified on the same suspended robot:

```bash
./build/g1_native_control/bin/g1_suspended_right_leg_userctrl_test \
  --iface eno2 \
  --hip-delta -0.20 \
  --knee-delta 0.40 \
  --ankle-delta 0.0 \
  --ramp-seconds 4.0 \
  --hold-seconds 1.0 \
  --suspended --execute
```

This is a suspended-only test profile, not a balancing one-leg stance. It must
not be used with either foot bearing weight.

## Suspended left-elbow control

The same verified full-body user-control handoff also supports a
left-elbow-only profile. All 29 joints are held at their captured positions,
but only global joint 18 receives a changing target. The following 30-degree
extension was verified on hardware on 2026-07-28:

```bash
./build/g1_native_control/bin/g1_suspended_right_leg_userctrl_test \
  --iface eno2 \
  --left-elbow-delta -0.523599 \
  --ramp-seconds 4.0 \
  --hold-seconds 1.0 \
  --suspended --execute
```

Enter the elbow-specific confirmation phrase when prompted:

```text
SUSPENDED LEFT ELBOW G1
```

For the verified run, the live target was `1.446 -> 0.922 rad`. The controller
completed the extension and return, restored internal PASSIVE control, and FSM
1 was verified afterward. Final Damping readback was about `1.422 rad` with
near-zero velocity. This direct user-control profile is suspended-only.
