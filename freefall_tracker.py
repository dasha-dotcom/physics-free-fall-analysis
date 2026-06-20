import os
from pathlib import Path

import cv2

mpl_cache_dir = Path(__file__).with_name(".matplotlib_cache")
mpl_cache_dir.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache_dir))

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# -----------------------------
# Settings you may need to edit
# -----------------------------

VIDEO_PATH = "free-fall.mov"

# The MOV plays back around 29.22 fps, but this was recorded as slow motion.
# Use the real camera capture rate for physics time calculations.
ANALYSIS_FPS = 240.0

# Calibration: 1.00 meter divided by the measured pixel distance on the ruler.
METERS_PER_PIXEL = 0.0010634498006975583

# The object was measured to fall 1.00 m total. The tracking fit below uses the
# clean visible part before impact, then compares it with this full-drop value.
MEASURED_DROP_M = 1.00
THEORETICAL_G = 9.81

# Crop around the falling object and ruler. Format: x_min, x_max, y_min, y_max.
ROI = (430, 620, 820, 1820)

# Frame 360 has the hand/ruler but the falling object is gone, so it works as a
# clean background for subtracting out the static ruler and wall.
BACKGROUND_FRAME = 360

# Analyze only the free-fall portion: after release and before impact.
START_FRAME = 225
END_FRAME = 310

# Detection thresholds for the dark moving object.
DARK_THRESHOLD = 120
DIFF_THRESHOLD = 18
MIN_AREA = 200
MAX_AREA = 10_000
MIN_WIDTH = 20
MAX_WIDTH = 130
MIN_HEIGHT = 20
MAX_HEIGHT = 260


def read_frame(cap, frame_number):
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ok, frame = cap.read()
    if not ok:
        raise ValueError(f"Could not read frame {frame_number}.")
    return frame


def detect_object(frame, background_gray):
    x_min, x_max, y_min, y_max = ROI
    roi = frame[y_min:y_max, x_min:x_max]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    difference = cv2.absdiff(gray, background_gray)
    dark_mask = cv2.inRange(gray, 0, DARK_THRESHOLD)
    motion_mask = cv2.inRange(difference, DIFF_THRESHOLD, 255)
    mask = cv2.bitwise_and(dark_mask, motion_mask)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, width, height = cv2.boundingRect(contour)

        if not (MIN_AREA < area < MAX_AREA):
            continue
        if not (MIN_WIDTH < width < MAX_WIDTH and MIN_HEIGHT < height < MAX_HEIGHT):
            continue

        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue

        center_x = moments["m10"] / moments["m00"] + x_min
        center_y = moments["m01"] / moments["m00"] + y_min
        candidates.append(
            {
                "area_pixels": area,
                "x_pixels": center_x,
                "y_pixels": center_y,
                "box_x": x + x_min,
                "box_y": y + y_min,
                "box_width": width,
                "box_height": height,
            }
        )

    if not candidates:
        return None, mask

    return max(candidates, key=lambda item: item["area_pixels"]), mask


def track_motion():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise ValueError(f"Could not open {VIDEO_PATH}.")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video playback FPS: {video_fps:.2f}")
    print(f"Video frame count: {frame_count}")
    print(f"Using analysis FPS: {ANALYSIS_FPS:.2f}")

    background = read_frame(cap, BACKGROUND_FRAME)
    x_min, x_max, y_min, y_max = ROI
    background_gray = cv2.cvtColor(background[y_min:y_max, x_min:x_max], cv2.COLOR_BGR2GRAY)

    rows = []
    cap.set(cv2.CAP_PROP_POS_FRAMES, START_FRAME)

    for frame_number in range(START_FRAME, END_FRAME + 1):
        ok, frame = cap.read()
        if not ok:
            break

        detection, _ = detect_object(frame, background_gray)
        if detection is None:
            print(f"Warning: no object detected on frame {frame_number}.")
            continue

        rows.append({"frame": frame_number, **detection})

    cap.release()

    if len(rows) < 10:
        raise ValueError("Not enough tracked points. Check ROI, thresholds, or start/end frames.")

    data = pd.DataFrame(rows)
    data["time_s"] = (data["frame"] - data["frame"].iloc[0]) / ANALYSIS_FPS
    data["displacement_m"] = (data["y_pixels"] - data["y_pixels"].iloc[0]) * METERS_PER_PIXEL

    coefficients = np.polyfit(data["time_s"], data["displacement_m"], 2)
    a, b, c = coefficients
    data["fit_displacement_m"] = a * data["time_s"] ** 2 + b * data["time_s"] + c
    data["velocity_m_s"] = np.gradient(data["displacement_m"], data["time_s"])
    data["fit_velocity_m_s"] = 2 * a * data["time_s"] + b
    data["acceleration_m_s2"] = np.gradient(data["velocity_m_s"], data["time_s"])
    data["fit_acceleration_m_s2"] = 2 * a

    g_experimental = 2 * a
    percent_error = abs((g_experimental - THEORETICAL_G) / THEORETICAL_G) * 100
    tracked_displacement = data["displacement_m"].iloc[-1]
    tracked_fraction = tracked_displacement / MEASURED_DROP_M * 100
    theoretical_drop_time = np.sqrt(2 * MEASURED_DROP_M / THEORETICAL_G)
    theoretical_impact_speed = np.sqrt(2 * THEORETICAL_G * MEASURED_DROP_M)

    data.to_csv("freefall_tracked_data.csv", index=False)

    print(f"Tracked points: {len(data)}")
    print(f"Fit equation: y = {a:.4f}t^2 + {b:.4f}t + {c:.4f}")
    print(f"Experimental acceleration due to gravity: {g_experimental:.3f} m/s^2")
    print(f"Percent error vs. {THEORETICAL_G:.2f} m/s^2: {percent_error:.2f}%")
    print(f"Measured total drop distance: {MEASURED_DROP_M:.2f} m")
    print(f"Clean tracked displacement used for fit: {tracked_displacement:.3f} m")
    print(f"Clean tracked portion of measured drop: {tracked_fraction:.1f}%")
    print(f"Theoretical time for full 1.00 m drop: {theoretical_drop_time:.3f} s")
    print(f"Theoretical impact speed after 1.00 m: {theoretical_impact_speed:.3f} m/s")
    print("Saved freefall_tracked_data.csv")

    return data, coefficients, g_experimental, percent_error


def save_graphs(data, coefficients, g_experimental):
    a, b, c = coefficients
    time = data["time_s"].to_numpy()
    fit_displacement = a * time**2 + b * time + c
    fit_velocity = 2 * a * time + b
    fit_acceleration = np.full_like(time, g_experimental)

    plt.figure(figsize=(7, 5))
    plt.scatter(time, data["displacement_m"], s=18, label="Tracked data")
    plt.plot(time, fit_displacement, color="black", label="Quadratic fit")
    plt.xlabel("Time (s)")
    plt.ylabel("Downward displacement (m)")
    plt.title("Free Fall: Displacement vs. Time")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("displacement_vs_time.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(time, data["velocity_m_s"], ".", alpha=0.45, label="Numerical velocity")
    plt.plot(time, fit_velocity, color="black", label="Fit velocity")
    plt.xlabel("Time (s)")
    plt.ylabel("Downward velocity (m/s)")
    plt.title("Free Fall: Velocity vs. Time")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("velocity_vs_time.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 5))
    plt.plot(time, data["acceleration_m_s2"], ".", alpha=0.35, label="Numerical acceleration")
    plt.plot(time, fit_acceleration, color="black", label=f"Fit acceleration = {g_experimental:.2f} m/s^2")
    plt.axhline(9.81, color="tab:red", linestyle="--", label="Theoretical g = 9.81 m/s^2")
    plt.xlabel("Time (s)")
    plt.ylabel("Downward acceleration (m/s^2)")
    plt.title("Free Fall: Acceleration vs. Time")
    plt.ylim(-20, 40)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("acceleration_vs_time.png", dpi=200)
    plt.close()

    fig, axes = plt.subplots(3, 1, figsize=(7, 11), sharex=True)
    axes[0].scatter(time, data["displacement_m"], s=16)
    axes[0].plot(time, fit_displacement, color="black")
    axes[0].set_ylabel("Displacement (m)")
    axes[0].set_title("Displacement vs. Time")
    axes[0].grid(True)

    axes[1].plot(time, data["velocity_m_s"], ".", alpha=0.45)
    axes[1].plot(time, fit_velocity, color="black")
    axes[1].set_ylabel("Velocity (m/s)")
    axes[1].set_title("Velocity vs. Time")
    axes[1].grid(True)

    axes[2].plot(time, data["acceleration_m_s2"], ".", alpha=0.35)
    axes[2].plot(time, fit_acceleration, color="black")
    axes[2].axhline(9.81, color="tab:red", linestyle="--")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_ylabel("Acceleration (m/s^2)")
    axes[2].set_title("Acceleration vs. Time")
    axes[2].set_ylim(-20, 40)
    axes[2].grid(True)

    fig.tight_layout()
    fig.savefig("freefall_graphs.png", dpi=200)
    plt.close(fig)

    print("Saved displacement_vs_time.png")
    print("Saved velocity_vs_time.png")
    print("Saved acceleration_vs_time.png")
    print("Saved freefall_graphs.png")


def draw_tracking_overlay(frame, row):
    x_min, x_max, y_min, y_max = ROI
    cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (255, 160, 0), 2)

    x = int(row["box_x"])
    y = int(row["box_y"])
    width = int(row["box_width"])
    height = int(row["box_height"])
    center = (int(row["x_pixels"]), int(row["y_pixels"]))

    cv2.rectangle(frame, (x, y), (x + width, y + height), (0, 255, 0), 3)
    cv2.circle(frame, center, 7, (0, 0, 255), -1)

    label = f"t={row['time_s']:.3f}s  disp={row['displacement_m']:.3f}m"
    cv2.putText(frame, label, (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 5)
    cv2.putText(frame, label, (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
    return frame


def save_tracking_overlay(data):
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise ValueError(f"Could not open {VIDEO_PATH}.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    playback_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    writer = cv2.VideoWriter(
        "freefall_tracking_overlay.mp4",
        cv2.VideoWriter_fourcc(*"mp4v"),
        playback_fps,
        (width, height),
    )

    mid_frame = int(data["frame"].iloc[len(data) // 2])
    saved_check = False

    for _, row in data.iterrows():
        frame = read_frame(cap, int(row["frame"]))
        frame = draw_tracking_overlay(frame, row)
        writer.write(frame)

        if not saved_check and int(row["frame"]) >= mid_frame:
            cv2.imwrite("tracking_check.jpg", frame)
            saved_check = True

    writer.release()
    cap.release()

    print("Saved freefall_tracking_overlay.mp4")
    print("Saved tracking_check.jpg")


def main():
    data, coefficients, g_experimental, _ = track_motion()
    save_graphs(data, coefficients, g_experimental)
    save_tracking_overlay(data)


if __name__ == "__main__":
    main()
