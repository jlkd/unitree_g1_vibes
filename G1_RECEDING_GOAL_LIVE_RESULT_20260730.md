# G1 receding-goal live result — 2026-07-30

Two supervised 25 cm forward goals were run on the compliant mat while
FAST-LIO published `/g1/lio/odom` at approximately 10 Hz. The controller did
not change FSM 501, command yaw, or publish a low-level motor command.

## Marked measurement run

The marked run stopped normally at its six-correction limit. Its final robust
settled pose, retained in the last action record, was:

- 22.73 cm forward from the marked start;
- 8.03 cm right of the requested route;
- 24.11 cm straight-line displacement;
- 9.87 degrees right of the starting heading;
- 8.35 cm from the fixed 25 cm forward target.

The independent floor measurement was approximately 23 cm forward, 6–8 cm
right and 23–24 cm straight-line displacement. This agrees with FAST-LIO at
the measurement precision available in the test.

The result validates the short differential pose measurement. It does not
validate repeatable lateral control: one lateral correction reduced route
error, while a later one increased it on the compliant mat. The next gate
therefore uses settled rotate-then-advance corrections instead of assuming
that repeated lateral strafes are deterministic.

Machine-readable operator measurement:
`telemetry/navigation/live_receding_forward025_marked_20260730_a2_ground_truth.json`.
