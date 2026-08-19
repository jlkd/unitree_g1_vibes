# Passive robust cup coordinates

This path adds FOYES cup detection and metric RGB-D coordinates without
starting any walking, arm, hand, or low-level command publisher. Keep it in a
separate window from `g1_sensor_dashboard.py` for the first hardware tests so
an inference failure cannot affect the proven sensor/SLAM view.

## Components

- `jetson_realsense_suite.py` runs on G1 PC2 (`192.168.123.164`). It preserves
  Unitree's factory RGB service and sends colorized depth, stereo IR, IMU, and
  raw Z16 metric depth. TCP port 5604 includes depth/color calibration.
- `g1_sensor_dashboard.py` is the existing laptop RGB/depth/IR/IMU/LiDAR
  dashboard. It is passive unless `--enable-drive` is explicitly supplied.
- `g1_cup_coordinate_viewer.py` is the new laptop viewer. It uses stock RGB,
  robust-v2 ONNX inference, metric depth, read-only waist feedback, and the
  pelvis IMU. Its recording panel saves static repeatability/reference data.
- `cup_coordinate_backend.py` implements ONNX decoding, the depth protocol,
  RGB/depth projection, target stability, the initial pelvis/camera transform,
  and gravity-aligned `base_stabilized` coordinates.
- `calibration/g1_rgbd_calibration.json` contains a user-confirmed Z-only
  upper-lid height offset. Gravity-aligned X/Y are intentionally not fitted.
- `static_calibration.py` calculates repeatability and a multi-point rigid
  transform candidate. Candidates are recorded but never applied automatically.
- `models/foyes_cup_robust_v2/` contains the replacement ONNX model and its
  training/augmentation metadata. Runtime inference uses OpenCV, not Torch or
  Ultralytics.

## Deploy PC2 sender

From the laptop:

```bash
cd ~/unitree_g1_vibes
scp jetson_realsense_suite.py unitree@192.168.123.164:~/
ssh unitree@192.168.123.164
```

On PC2:

```bash
export PYTHONPATH="$HOME/venvs/realsense-g1/site-packages${PYTHONPATH:+:$PYTHONPATH}"
python3 ~/jetson_realsense_suite.py \
  --client-ip 192.168.123.222 \
  --serial 346522073096
```

The sender should report UDP 5602/5603/5605 and metric Z16 TCP 5604. It does
not request RealSense color or stop `video_hub_pc4`.

## Laptop windows

In laptop terminal 1:

```bash
cd ~/unitree_g1_vibes
source activate.sh
export LD_LIBRARY_PATH="$PWD/livox-SDK2/build/sdk_core${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3 g1_sensor_dashboard.py --iface eno2
```

In laptop terminal 2:

```bash
cd ~/unitree_g1_vibes
source activate.sh
python3 g1_cup_coordinate_viewer.py --iface eno2
```

Do the first coordinate test with the robot stationary and the sensor
dashboard passive. The viewer should progress from RGB, to cup detection, to
stable metric 3-D after TCP 5604 connects.

## Coordinate frames and current limitation

`camera_color_optical` is metric camera space: X right, Y down, Z forward.
`pelvis/base_link` is body-fixed: X forward, Y left, and Z tilts with the
pelvis. `base_stabilized` keeps the pelvis origin and robot heading but removes
IMU roll/pitch, so X/Y are horizontal and Z is gravity-up. Use
`base_stabilized` when comparing to a level/tape measurement.

The viewer shows two stabilized values: `gravity-only` uses no offset;
`Z-adjusted` adds only `[0, 0, +0.02790] m`. X and Y therefore remain the live
gravity-aligned values. The accepted fixed-pose cup-center Y is approximately
`+0.020` to `+0.035 m`, while the upper-lid Z target is approximately `0.22`
to `0.23 m`. The rough manual X is `0.478 m`, and the near table edge is about
`0.31 m` from the same setup reference. These rough X/Y values are validation
references, not fitted translations.

The yellow marker in the RGB view is the median metric 3-D surface point; the
cyan box is the depth sampling ROI. The green marker remains the YOLO box
centre. The Z offset remains a same-pose height check, not independent accuracy
evidence. Validate it at additional poses before relying on it for deployment.

## Static validation procedure

Use the viewer's `Static coordinate recording` panel with the robot stationary:

1. Define one exact physical target point, preferably the center of a rigid
   fiducial/ChArUco board. Do not alternate between bottle center, label center,
   lid edge, and visible depth surface.
2. Record at least six measured positions spanning left/right, near/far, and
   two or more heights. Use at least three non-collinear positions for fitting.
3. Enter measurements in `base_stabilized`, in metres. Each 10-second record
   is written under `telemetry/cup_calibration/YYYYMMDD_HHMMSS/`.
4. Reserve at least three additional positions as validation only. Do not use
   them when fitting.
5. Require static per-axis standard deviation no greater than 10 mm. For the
   withheld points, calculate both Euclidean and per-axis error; an initial
   acceptance target is maximum Euclidean error at or below 30 mm and RMSE at
   or below 20 mm throughout the intended grasp workspace.

A flexible cup and its visually estimated lid center are poor calibration
standards. Calibrate with a rigid target first, then separately quantify cup
localization error.

The robust-v2 package was trained with deterministic logo pixelation,
context blocks, soft occluders, stronger color/geometric augmentation,
MixUp, and erasing. Its archive does not include held-out real-scene metrics,
so v1 versus v2 accuracy should be measured on a separate labeled office
test set rather than inferred only from training settings.
