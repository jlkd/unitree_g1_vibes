# G1 passive expert-demonstration recorder

`g1_expert_recorder.py` is a standalone, read-only dashboard for collecting
manually taught G1 trajectories. It subscribes only to `rt/lowstate`; it does
not publish a DDS command, call a locomotion client, or enter/leave any robot
mode.

## Safety boundary

- A G1 in whole-body Zero Torque cannot stand by itself. The robot must be
  carried by a correctly rated harness or rigid support before that mode is
  selected.
- This application does **not** select Zero Torque, Damp, walking or balance
  mode. Mode selection and recovery remain separate operator procedures.
- `Start recording` only opens local dataset files. `Stop & Save` only closes
  and validates those files.
- For a later standing collection workflow, keep the lower body balanced and
  use only a separately verified upper-body compliant/free mode.

## Files

| File | Purpose |
|---|---|
| `g1_expert_recorder.py` | PyQt5 dashboard, Start/Stop button and CLI |
| `expert_recorder_core.py` | `LowState` copying, health monitoring, writer and exporter |
| `tests/test_expert_recorder_core.py` | Mapping, conversion and episode tests |
| `tests/test_expert_recorder_passive.py` | AST checks proving the recorder has no command path |

## Validate without connecting to DDS

```bash
cd ~/unitree_g1_vibes
source activate.sh
python3 g1_expert_recorder.py --validate-only --iface eno2
```

`--validate-only` imports the required modules and checks the 29-joint mapping
and 14-arm action mask. It does not initialize DDS or open a network stream.

## Offline dashboard test

```bash
cd ~/unitree_g1_vibes
source activate.sh
python3 g1_expert_recorder.py \
  --demo \
  --collection-regime normal_mode_static_test \
  --mechanical-support none
```

Demo mode generates synthetic 50 Hz `LowState` data and opens no DDS.

The earlier real JSONL capture can also be replayed without DDS:

```bash
python3 g1_expert_recorder.py \
  --replay ~/Documents/xwechat_files/wxid_f44mat2kid9412_9cef/msg/file/2026-07/g1_joint_sensor_20260721_101434.jsonl
```

## First connected test: robot stays in its current safe mode

Use this before any manual teaching. It records for five seconds but sends no
robot command:

```bash
cd ~/unitree_g1_vibes
source activate.sh
python3 g1_expert_recorder.py \
  --iface eno2 \
  --headless-seconds 5 \
  --collection-regime normal_mode_static_test \
  --mechanical-support none \
  --cup-state none
```

## Supported Zero-Torque teaching session

After the robot is physically supported and the operator has independently
selected the intended mode:

```bash
cd ~/unitree_g1_vibes
source activate.sh
python3 g1_expert_recorder.py \
  --iface eno2 \
  --task reach_hold_lift \
  --collection-regime whole_body_zero_torque_supported \
  --mechanical-support harness \
  --cup-state empty
```

For the 449.1 g filled case, replace `--cup-state empty` with
`--cup-state filled_300ml`.

The window waits for two seconds of fresh state data before enabling Start.
During recording, optional marker buttons label `approach`, `contact`,
`bilateral_hold`, `lift_start`, `lift_apex` and `release`. Press the same red
button to stop and save.

## Episode layout

By default, episodes are saved outside the Git repository:

```text
~/g1_expert_data/reach_hold_lift/
└── session_YYYYMMDD_HHMMSS/
    └── episode_000001/
        ├── samples.jsonl
        ├── events.jsonl
        ├── trajectory.npz
        ├── metadata.json
        └── manifest.json
```

While recording, the directory ends in `.partial`. The JSONL streams are
flushed periodically so an interrupted partial episode can be diagnosed. A
successful Stop validates the samples, creates `trajectory.npz`, writes SHA-256
checksums, and atomically removes the `.partial` suffix.

`samples.jsonl` preserves all 35 firmware motor slots plus the robot IMU and
opaque `LowState` fields. Slots 0–28 are the named G1 physical joints; slots
29–34 are retained only as raw firmware fields.

The raw DDS callback may arrive substantially faster than the training rate.
The monitor always keeps the newest callback, while the dataset is sampled at
50 Hz by default (`--sample-hz 50`). Both the raw callback sequence and the
record sequence are retained so acquisition behavior remains auditable.

`trajectory.npz` contains:

- `q29`, `dq29`, `ddq29`, `tau_est29`;
- raw 35-slot motor arrays and motor diagnostics;
- pelvis IMU quaternion, gyro, acceleration and RPY;
- host monotonic/UTC timestamps and raw robot tick;
- `action_mask29 = [0 × 15, 1 × 14]`;
- `target_q29`, derived approximately 100 ms into the future;
- validity masks that prevent training across gaps or mode transitions.

The raw `tau_est` field is estimated motor torque. It is not a commanded torque
or measured cup-contact force and is never exported as an action.

## Training ownership

The recorder observes all 29 joints, but the initial manipulation policy owns
only arms 15–28. Legs 0–11 and waist 12–14 remain observations and stay under
the walking/balance controller during deployment. Metadata records this
ownership explicitly so zero-torque leg motion cannot accidentally become an
expert action.

RGB-D/YOLO collection is intentionally not required by this recorder. The cup
coordinate viewer may run separately; a later synchronized perception stream
can be attached without changing the raw joint episode contract.
