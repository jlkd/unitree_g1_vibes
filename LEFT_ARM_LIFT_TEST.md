# G1 guarded left-arm lift test

`g1_left_arm_lift_test.py` is a small, reversible hardware probe for the G1
29-DoF upper-body interface.  It uses the official `rt/arm_sdk` overlay and
does not publish `rt/lowcmd`, release the locomotion controller, change FSM,
or write leg motor slots 0 through 11.

The default relative motion is intentionally modest:

- left shoulder pitch: -5 degrees;
- left shoulder roll: +10 degrees;
- left elbow: +8 degrees;
- all other waist/arm joints: copied from the fresh live pose.

The tool first takes ownership at the freshly captured live pose using the
current official `rt/arm_sdk` handoff (`weight=1`, `kp=60`, `kd=1.5`, generated
mode fields unchanged). It then lifts, holds for 0.5 seconds, returns to the
captured pose, and smoothly releases the arm ownership weight. `Ctrl+C`
requests the same
return-and-release sequence.  Stale feedback, a controller/FSM change,
excessive rate, tracking error, torque, or a second `rt/arm_sdk` stream aborts
the test.

## SDK selection

Do not use the older patched checkout at
`~/unitree_g1_vibes/unitree_sdk2_python`.  The script prepends and verifies
the current clean official checkout at `~/unitree_sdk2_python`, even when the
`g1_vibes` environment is active.  It prints the verified imported file before
any hardware publisher is created.

## Dry run

```bash
cd ~/unitree_g1_vibes
source activate.sh

python3 g1_left_arm_lift_test.py --interface eno2
```

Dry run does not import the SDK, initialize DDS, call an RPC, or contact the
robot.

## Hardware execution (only after the operator has cleared the arm)

The factory `g1_arm_example` service and any other `rt/arm_sdk` publisher
must not compete with this probe.  The explicit management option stops that
service before ownership and restores it during cleanup:

```bash
cd ~/unitree_g1_vibes
source activate.sh

python3 g1_left_arm_lift_test.py \
  --interface eno2 \
  --shoulder-pitch-deg 0 \
  --shoulder-roll-deg 5 \
  --elbow-deg 0 \
  --manage-factory-arm-service \
  --execute
```

That is the recommended first hardware probe: only global joint 16 moves by
`+5 deg`. The larger three-joint defaults remain useful for later testing but
are not the first physical command.

This exact five-degree probe and the preceding no-displacement ownership smoke
test completed successfully on 2026-07-27 in FSM 802. See
`G1_DIRECT_CONTROL_PROGRESS_20260727.md` for the recorded stop state and next
session checklist.

Execution still requires the exact interactive phrase printed by the tool.
It accepts the current static factory controller when `MotionSwitcher` reports
`ai` ownership and the FSM is one of 4, 500, 501, 801, or 802.  It does not
hard-code FSM 501 and it does not switch modes.  To assert a mode selected by
the operator, add (for example) `--require-fsm 501`.

Before entering the phrase, keep the physical remote/e-stop in hand and clear
the entire left-arm sweep volume.  Do not run `run_geoff_gui.py`, an arm action
example, an RL arm controller, or another arm publisher at the same time.

## Offline verification

```bash
cd ~/unitree_g1_vibes
python3 -m py_compile g1_left_arm_lift_test.py
python3 -m unittest -v tests.test_g1_left_arm_lift_test
```
