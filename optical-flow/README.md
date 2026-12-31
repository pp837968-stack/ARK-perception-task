# Optical flow and collision prediction

ARK Perception 2.3  |  Pratham Sharma

## Run

Download [the video in the brief](https://drive.google.com/file/d/1K1DkL_vBCBkUSf3lyZKcf9AT_sHRhEsz/view) and save it as `input.mp4` in the same folder as `optical_flow.py`. The camera cuts, dimensions and two search regions in this exercise are specific to this clip.

Using Python 3.12 in the extracted directory, run

```bash
python -m pip install -r requirements.txt
python optical_flow.py
```

## What to open

- results/flow.mp4 shows 239 frames with the original presentation times. The pale green arrows show accepted scene movements from the preceding frame. A small dot means less than half a pixel of motion. The cyan and orange marks show A and B in the wide shot. A cut starts a fresh set of points.
- results/subject_A.png and results/subject_B.png show the individual paths. The squares show the starting positions. Open circles mark the final observations. The dashed lines lead to the estimated meeting point. The y axis increases downwards. The scales differ so that small vertical changes are visible.
- results/paths.png and results/collision.png show the prediction on the combined plot and on frame 222.
- results/feature_mapping.png joins selected corresponding corners from crops of frames 216 and 217. Both panels have the same crop. Compare the horizontal displacement between endpoints. The vertical separation of the panels is for display.
- results/tracks.csv gives the two positions in pixels, timestamps in seconds and the number of matches per subject. Frame numbers start at zero. The two zero counts on frame 153 indicate initialisation. The zero for A at frame 219 means a restart.
- results/prediction.txt records the forecast, closest separation and a separate check using the earlier frames.
- See the last page of [Report.pdf](../Report.pdf) for the one-page write-up.

## How the measurements work

1. The grayscale values range from 0 to 1. For each corner, the algorithm uses the brightness slope in x and y and the change between frames. The NumPy arrays contain one small system of equations per corner. Each system uses all the pixels in a window. The code uses NumPy to solve the two equations after forming the normal matrix. It does not call an optical flow library.
2. At each step, the code checks the second frame at the estimated position. Fractional coordinates use a weighted average of four nearby pixels. It stops after ten corrections or when every correction is less than 0.02 pixels per axis. It rejects patches leaving the image, lacking sufficient detail in two directions or giving a final mean absolute brightness error of 0.09 or more.
3. For scene motion the code chooses fresh corners for each pair and verifies the return trip. For subject motion it searches only the wide shot, frames 153 through 222. The two search regions cover rows 265–298 and columns 90–408 and 439–751. The two subjects stay on their own sides here.
4. To get an initial guess for a large jump, a rough score uses red minus green plus 0.8 times the local brightness difference from a 7 by 7 average. A 9 by 9 average reduces noise. The median coordinates of the highest 144 scores, including ties, give each hint. These settings are empirical. They favour detailed clothing over the green cliff. A different scene can break this assumption.
5. Up to 16 corners in a 23 by 23 area around the last tracked position are followed independently. Their initial displacement points towards the hint. A correction of 9 pixels or more is rejected. The median remaining displacement updates each track. If every match fails, the hint restarts the track. These positions represent patches on the subjects, not exact body centres.
6. The last 12 samples give a recent velocity in pixels per second for each track. The code finds the time when the predicted distance is smallest and takes the midpoint. The wide shot ends before contact. A small predicted separation is not a measurement of real collision error. At frame 218, a separate four-frame forecast misses the two later tracks by 53.31 and 36.83 pixels, illustrating how quickly velocity changes.

## Checks

A translated test image with a known shift of two pixels right and one down was tracked at 50 corners. All had less than 0.001 pixel error in that controlled test. A uniform image was rejected and identical textured frames gave zero displacement. The source and output frame timestamps matched exactly. These checks validate the arithmetic and timing. They do not establish accuracy on the animated subjects.

## Reading

[Dibyendu Biswas, Lucas-Kanade Method for Optical Flow](https://dibyendu-biswas.medium.com/lucas-kanade-method-for-optical-flow-87ea48dd3e69), supplied with ARK task 2.3.
