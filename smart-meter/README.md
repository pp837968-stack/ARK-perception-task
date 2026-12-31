# Smart meter reading on the edge

The first question I had was whether the camera actually had to find the same digit 30 times in a second. Once we know where the seven bars are, a change from 8 to 1 just changes which of those bars are glowing.

See [Report.pdf](../Report.pdf), pages 2–3, for the architecture, experiments and limitations.

## What to run

Run commands from this folder. The folder is ready to use as a project directory. Keep the dataset and local logs out of version control. The [exported model](models/meter_best_int8.tflite) is included.

### 1. Reader on a camera computer

Use a Python environment with NumPy, OpenCV and the LiteRT interpreter. On a Pi with a system OpenCV installation, use a virtual environment with access to system packages and install the remaining packages there. No PyTorch or Ultralytics import is needed by the reader.

    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python live.py --source 0 --model models/meter_best_int8.tflite

Press q to stop. For a recorded video replace 0 with the path. For a timed run without a window use a fresh log filename each time.

    python live.py --headless --frames 900 --log first_run.csv

The camera loop requests 1280 by 720 at 30 FPS. The terminal prints actual frames per second and accepted numeric readings per second. CSV elapsed time includes startup. The loop_ms column measures capture and processing before drawing. Use total elapsed time for throughput. Check the time between RECOVERING and the next VALUE while gently moving the camera. Watch for a stale measurement. A valid reading has to agree twice. The saved state ALL_ON describes 8.8.8. and is excluded from the valid numeric rate.

Use the same three-slot right-aligned green meter with visible PCB detail around it. Start on a readable value with at least two digits if possible. Keep all slots and the area around them in frame. There is a periodic check every five seconds. The defaults are --conf 0.40 and --limit 240. Inspect the blue boxes if readings fail. Set a lower green threshold only after checking an unlit and a lit segment. The geometry assumes the last visible digit occupies the last physical slot. A different layout, colour, strong reflections, or missing marks require recalibration. The classical reader handles numbers and decimal points. It cannot read A, V or U. A failed segment can resemble another valid digit. Do not treat the screen as a verified instrument reading.

### 2. Reproduce the evaluation

Use the [provided data](https://drive.google.com/drive/folders/1f4piccR7Dy0C2fZFfpI0JiDTISqucMeH) with images/train, images/val, labels/train, labels/val and data.yaml inside dataset/. The dataset is separate. The included data.yaml preserves all 15 class IDs. Copy it into dataset/ if it is missing. A new three-class dataset was not created.

    python check.py --labels-only --dataset dataset
    python check.py --dataset dataset --model models/meter_best_int8.tflite

The first command explicitly uses labelled boxes to check geometry. The second passes images through LiteRT and reads labels only for scoring. The grid is selected to match the initial detection, so the same-frame match is a consistency check. The check also reuses the grid from frame 0003 on 0004. It tests recovery by translating a frame 48 pixels and substituting known translated boxes for detector responses. Timings use a repeated frame on the machine running the script. Neither these timings nor the Colab model measurements are a Pi camera benchmark.

### 3. Reproduce training on a training machine

In a separate Colab or Linux x86 environment use the original dataset. The training script writes a path-adjusted YAML under runs/ and preserves the original. It accepts --device cpu if CUDA is unavailable. The recorded run used a T4, Ultralytics 8.4.263, and the best checkpoint from epoch 78. Reproducing training may give different numbers.

    python -m pip install -r requirements-training.txt
    python train.py --dataset dataset --device 0

To export an existing checkpoint without retraining, run this instead.

    python train.py --dataset dataset --checkpoint /path/to/meter_best.pt

The exporter creates models/meter_best_int8.tflite. It uses the 48 training images for calibration. The interpreter expects the 1 by 3 by 640 by 640 float interface and 19 by 8400 normalized output from this export. Do not rename a PyTorch checkpoint to .tflite.

### Files and evidence

- detector.py handles letterboxing, raw inference, inverse box mapping and per-class NMS.
- segments.py estimates three slots, samples 24 patches and decodes abcdefg plus the decimal.
- reader.py checks alignment and keeps a single background job. live.py handles capture and logging.
- results/comparison.csv, readings.txt, training.txt, thresholds.txt, validation.txt, plot0.svg (curves) and plot1.svg (confusion matrix) come from the saved notebook. The square batch-one comparison is the source of the report table. The training log also contains a separate end-of-training validation.
- results/geometry* covers the controlled tests using labelled boxes. The two example images are annotated views of ARK validation frames. The [direct evaluation](results/direct.csv) uses the included weights and the custom decoder. See [the full check](results/direct.txt) for the limitations of the simulated shift and timing tests.
