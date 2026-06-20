# Free Fall Motion Analysis

This project uses Python, OpenCV, NumPy, pandas, and Matplotlib to track a falling object in a slow-motion video and estimate the acceleration due to gravity.

## Project Files

- `freefall_tracker.py`: main analysis script
- `free-fall.mov`: source video used for tracking
- `freefall_tracked_data.csv`: tracked position, velocity, and acceleration data
- `freefall_graphs.png`: combined displacement, velocity, and acceleration graphs
- `displacement_vs_time.png`: displacement graph
- `velocity_vs_time.png`: velocity graph
- `acceleration_vs_time.png`: acceleration graph
- `tracking_check.jpg`: image showing the tracking box and tracked center point
- `freefall_tracking_overlay.mp4`: short overlay video showing the tracking result

## How To Run

Install the required Python packages:

```bash
python3 -m pip install -r requirements.txt
```

Run the analysis:

```bash
python3 freefall_tracker.py
```

The script regenerates the CSV, graph images, tracking check image, and overlay video.

## Experiment Summary

The object was measured to fall a total distance of `1.00 m`. The script uses the clearest pre-impact part of the fall for the acceleration fit, because the final impact frames include motion blur and contact with the floor.

Current output:

```text
Tracked points: 86
Clean tracked displacement used for fit: 0.897 m
Experimental acceleration due to gravity: 9.527 m/s^2
Percent error vs. 9.81 m/s^2: 2.89%
Theoretical time for full 1.00 m drop: 0.452 s
Theoretical impact speed after 1.00 m: 4.429 m/s
```

## Method

The script uses background subtraction and brightness thresholding to isolate the dark falling object from the static ruler and wall. The object's center point is tracked frame by frame. Pixel displacement is converted to meters using the ruler calibration, then a quadratic fit is applied:

```text
y = At^2 + Bt + C
g = 2A
```

The raw acceleration points are noisy because acceleration is calculated from changes in velocity, which amplifies small tracking errors. The quadratic-fit acceleration is the value used for comparison with theoretical gravity.
