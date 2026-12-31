# ARK Perception Subsystem Selection Task 2026–27

**Pratham Sharma** · IIT Kharagpur

[Read the report](Report.pdf) · [Watch the optical flow output](optical-flow/results/flow.mp4)

| Task | Implementation and results | Report |
|---|---|---|
| 2.1 Deep residual learning | [Residual block diagram](resnet/block.png) | Page 1 |
| 2.2 Smart meter reading | [Training, live reader and tests](smart-meter/) · [Validation results](smart-meter/results/comparison.csv) · [INT8 model](smart-meter/models/meter_best_int8.tflite) | Pages 2–3 |
| 2.3 Optical flow | [Lucas–Kanade implementation](optical-flow/optical_flow.py) · [Run instructions](optical-flow/) · [Feature matches](optical-flow/results/feature_mapping.png) | Page 4 |

## Meter reader

The YOLO11n detector locates the digits. Between detections, the reader samples the seven segments and decimal point at fixed positions. If reference patches move, it suppresses the reading and requests another detection. The [training curves](smart-meter/results/plot0.svg) and [model comparison](smart-meter/results/comparison.csv) are from the Colab run. The [LiteRT reader](smart-meter/results/direct.csv) matched all 12 labelled display strings on the validation split at confidence 0.40, including the all-on test frame. The [geometry checks](smart-meter/results/geometry.txt) used labelled boxes and a simulated camera shift. The 30 FPS target still needs verification on a Raspberry Pi.

## Tracking and collision prediction

[Subject A](optical-flow/results/subject_A.png) · [Subject B](optical-flow/results/subject_B.png) · [Combined trajectories](optical-flow/results/paths.png) · [Track data](optical-flow/results/tracks.csv)

The estimate is in the coordinates of the wide shot. The camera cuts before contact, so the marked point is a prediction. The video retains the original frame timings.

![Predicted meeting point on frame 222](optical-flow/results/collision.png)

## Reproduction

Run each task from its own directory in a separate Python environment. The task READMEs link to the supplied dataset and original video.
