# G1 High-Level Mode Switching and FSM Guide

This guide records the mode behavior observed on this G1 EDU and explains how
to switch and verify modes without confusing the waist-controller variant,
the walk/run controller version, or low-level development control.

The robot-facing network interface on this laptop is `eno2` with address
`<ROBOT_LAN_IP>/24`.

## 1. Two independent distinctions

Two separate differences appear in the FSM numbers:

1. **Regular motion waist variant:** `500` versus `501`
2. **Walk/run controller generation:** `801` versus `802`

They must not be treated as the same distinction.

| FSM ID | Meaning | Waist/version note |
|---:|---|---|
| `0` | Zero Torque / 闆跺姏鐭?| No balance control; motors are passive. An unsupported robot can collapse. |
| `1` | Damping / 闃诲凹 | No balance control; motors provide damping. Emergency fallback. |
| `2` | Position-controlled squat / 浣嶆帶涓嬭共 | No balance control. |
| `3` | Position-controlled sit / 浣嶆帶钀藉骇 | No balance control. |
| `4` | Locked stand or ready / 閿佸畾绔欑珛銆佸噯澶?| No balance controller; prepares the robot for motion control. |
| `200` | Legacy `Start` state | Present in older SDK documentation; not observed during the live tests on this robot. |
| `500` | Regular motion / 甯歌杩愭帶 | Controller for the locked or 1-DoF waist configuration. |
| `501` | Regular motion, 3-DoF waist / 甯歌杩愭帶-3DoF-waist | Current unlocked-waist regular controller. |
| `702` | Lie-down/stand-up transition / 韬鸿捣 | Transitional behavior. |
| `706` | Balanced squat/stand / 骞宠　涓嬭共銆佽共璧?| Transitional behavior. |
| `801` | Older walk/run controller / 璧拌窇杩愭帶 | Legacy value documented for the 29-DoF controller. |
| `802` | Updated walk/run controller / 璧拌窇杩愭帶 | Replaces `801` on 29-DoF systems using `ai_sport` 8.6.x.x or later. |

For this robot, unlocking the waist and selecting regular motion produced
`FSM 501`. The earlier locked-waist selection produced `FSM 500`. Selecting
the current walk/run mode produced `FSM 802`; `801` was also observed when the
older walk/run selection was active.

Do not infer the current mode from the physical robot configuration alone.
Always read `GetFsmId()` after a transition.

## 2. Live mappings verified on this robot

The following values were read directly from the motion service during the
July 2026 investigation:

| Operator-selected state | Live FSM response |
|---|---:|
| Zero Torque | `0` |
| Damping | `1` |
| Ready/locked stand | `4` |
| Regular motion with locked/1-DoF waist | `500` |
| Regular motion with unlocked 3-DoF waist | `501` |
| Older walk/run selection | `801` |
| Current walk/run selection | `802` |

The observations occurred at different times. A previous reading of `500`
and a later reading of `501` are not contradictory: the active controller was
changed between the reads.

## 3. `fsm_id`, `fsm_mode`, and `mode_machine` are different

- **`fsm_id`** identifies the high-level behavior/controller, such as `501`
  or `802`.
- **`fsm_mode`** reports whether that controller is static or dynamic:
  - `0`: static; normally eligible for a mode transition.
  - `1`: dynamic; most transitions can be rejected for balance safety.
- **LowState `mode_machine`** is a low-level controller field. Values such as
  `5` or `6` are not substitutes for the high-level FSM ID.

Read the FSM through `LocoClient.GetFsmId()` or, on firmware 1.5.1 and later,
subscribe to `rt/sportmodestate` using the `unitree_hg` `SportModeState_`
message. That message provides `fsm_id`, `fsm_mode`, `task_id`, and
`task_time`.

## 4. Safe mode-switch procedure

1. Put the robot in a clear area and retain access to the physical remote.
2. Support the robot before selecting Zero Torque, Damping, or another mode
   without balance control.
3. Read and record the current `fsm_id` and `fsm_mode`.
4. Except when entering Damping as an emergency fallback, request a normal
   transition only while `fsm_mode == 0`.
5. Send one mode request using the physical remote or the supported
   high-level API.
6. Poll `GetFsmId()` until it equals the expected target or a timeout expires.
7. Confirm fresh LowState data, reasonable IMU attitude, and the expected
   physical behavior before sending movement or arm commands.
8. If the transition does not occur, send zero velocity and investigate. Do
   not repeatedly try undocumented FSM IDs.

An RPC return code of `0` means the request was accepted by the service. It
does **not** prove that the state machine completed the transition. During the
live investigation, some mode-related calls returned `0` while the reported
FSM and joint behavior remained unchanged.

### Physical remote on this robot

The current remote profile uses these safety-critical transitions:

| Remote input | Intended result | Live FSM seen |
|---|---|---:|
| `L2 + Y` | Zero Torque | `0` |
| `L2 + B` | Damping | `1` |
| `L2 + Up` | Ready/locked stand | `4` |
| `R2 + A` from Ready | Enter the selected main motion controller | Verify after every use |

The exact main-controller result depends on the selected waist and locomotion
profile. After entering main control:

- the locked/1-DoF regular profile should report `500`;
- the unlocked 3-DoF regular profile should report `501`;
- the old walk/run profile reports `801`;
- the current updated walk/run profile reports `802`.

The remote START button is documented as the balanced-standing/continuous-
walking selector. Use the bound physical remote for that toggle and verify
the result from `fsm_mode` and actual leg behavior. Synthetic START messages
and the legacy `SetBalanceMode(1)` call were not sufficient to demonstrate a
transition on this robot.

Remote mappings have changed across firmware revisions. If the physical
remote label, installed Unitree manual, and this table disagree, stop and
read the current FSM instead of trying additional combinations.

### Read-only Python check

Run from the SDK environment connected through `eno2`:

```python
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient

ChannelFactoryInitialize(0, "eno2")

loco = LocoClient()
loco.SetTimeout(3.0)
loco.Init()

code, fsm_id = loco.GetFsmId()
print("code:", code, "fsm_id:", fsm_id)
```

### Guarded transition pattern

Use an explicit, locally verified target rather than relying on `Start()`,
because different SDK copies map `Start()` to different IDs:

```python
import time

target_fsm = 501  # Example only: verified regular 3-DoF-waist controller
code = loco.SetFsmId(target_fsm)
if code != 0:
    raise RuntimeError(f"SetFsmId request failed: {code}")

deadline = time.monotonic() + 10.0
while time.monotonic() < deadline:
    code, actual_fsm = loco.GetFsmId()
    if code == 0 and actual_fsm == target_fsm:
        break
    time.sleep(0.1)
else:
    loco.StopMove()
    raise RuntimeError("FSM transition did not complete")
```

The example is a programming pattern, not a command to run without the
physical safety checks above.

## 5. Regular motion versus walk/run mode

For the current unlocked 3-DoF waist configuration:

- Use `501` when the intended controller is regular motion with the 3-DoF
  waist enabled.
- Use `802` when the intended controller is the updated walk/run policy.

For the earlier locked/1-DoF waist configuration, regular motion reported
`500`. The old walk/run ID documented by Unitree is `801`.

The waist being physically capable of three degrees of freedom does not prove
that the 3-DoF policy is active. `FSM 500` can still be selected on the same
hardware. `GetFsmId()` is the authoritative check.

## 6. Standing, continuous gait, and command duration

These three concepts are easy to confuse:

- **Balanced standing:** with zero velocity and a stable robot, the feet stop
  stepping; the controller steps only when needed to maintain balance.
- **Continuous gait:** when enabled, the controller continues stepping even
  when commanded velocity is zero.
- **Continuous velocity response:** `Move(..., continuous_move=True)` or a
  long `SetVelocity(..., duration)` controls how long the last velocity
  command remains valid. It does not by itself identify an FSM.

Some SDK versions expose `ContinuousGait(bool)`. Other local copies expose
older `SetBalanceMode()` behavior, and the getter may not be supported. Verify
continuous gait from the current FSM state and actual lower-body motion rather
than from a successful return code alone.

For keyboard control, prefer short velocity durations refreshed at a fixed
rate. Releasing a key should immediately send zero velocity, and the short
duration acts as a watchdog if the process or network stops.

## 7. Upper-body control while locomotion remains active

The high-level motion service is intended to support upper-limb tasks while
the built-in locomotion controller remains active. The documented upper-body
DDS overlay is `rt/arm_sdk`:

- `motor_cmd[12:28]` contains waist and upper-limb commands.
- `motor_cmd[29].q` is the command weight in the range `[0.0, 1.0]`.

This high-level arm overlay is not the same as publishing full-body commands
to `rt/lowcmd`. Do not run an uncoordinated full-body low-level controller
against an active high-level balance controller.

The supplied high-level documentation says the arm DDS interface is valid in
locked stance and the supported motion-control modes. The factory arm action
service was also live-tested successfully in `FSM 500` and `FSM 802` using
the `release_arm` action. Always release the arm action in cleanup.

## 8. Debug mode and User Development Mode

Physical Debug Mode exits the built-in operation controller. Consequently,
the high-level locomotion service becomes unavailable in that mode.

Unitree's User Development Mode is a separate, controlled handoff mechanism:

- `SwitchToUserCtrl()` temporarily hands full-body control to the user.
- User commands are published on `rt/user_lowcmd`.
- `SwitchToInternalCtrl(LAST)` returns to the previous internal controller.
- `SwitchToInternalCtrl(PASSIVE)` returns to Damping.
- `SwitchToInternalCtrl(WALKRUN)` returns to walk/run control.

Both the first and last pose of a custom full-body controller must be a known,
standard standing posture before switching between the built-in controller
and User Development Mode.

Do not confuse these interfaces:

| Interface | Intended ownership |
|---|---|
| High-level `LocoClient` | Built-in whole-body locomotion controller |
| `rt/arm_sdk` | Upper-body overlay supported alongside built-in locomotion |
| `rt/user_lowcmd` | Explicit User Development Mode full-body handoff |
| `rt/lowcmd` | Direct low-level motor control; requires a validated exclusive-control procedure |

## 9. Recommended labels for logs and dashboards

Record raw numbers as well as human-readable labels:

```text
fsm_id=501
fsm_label=regular_motion_3dof_waist
fsm_mode=0
waist_policy=unlocked_3dof
```

For the current walk/run controller:

```text
fsm_id=802
fsm_label=walk_run_updated
fsm_mode=0
waist_policy=unlocked_3dof
```

Keeping the raw ID prevents a future firmware update or naming difference
from silently changing the meaning of previously collected datasets.

## 10. Current robot-specific conclusions

- The current unlocked-waist regular controller is `FSM 501`.
- The previous locked-waist regular controller is `FSM 500`.
- The current updated walk/run controller is `FSM 802`.
- `FSM 801` is the older documented walk/run value and was also observed when
  that selection was active.
- A mode-change request must be verified by reading the resulting FSM.
- `fsm_mode == 0` means static; it does not mean Zero Torque.
- LowState `mode_machine` is not the high-level FSM ID.
