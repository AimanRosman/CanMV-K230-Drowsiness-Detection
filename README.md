# CanMV K230 Drowsiness Detection Prototype

An embedded computer-vision application for the CanMV K230 that detects faces, extracts facial landmarks, and overlays eye, mouth, and head-direction indicators on a local display. The application combines KModel inference with geometric measurements and frame-based alert logic.

This is an experimental monitoring demo. The repository does not contain validation sufficient to establish driver-safety performance.

## Implementation

The application in [main.py](main.py) follows this pipeline:

```text
Camera frame -> 90-degree clockwise rotation -> face detection
             -> face landmarks -> EAR / MAR / head-direction heuristic
             -> display overlay and serial status
```

- **Eye aspect ratio (EAR):** compares eye landmark distances against an eye-closure threshold.
- **Mouth aspect ratio (MAR):** compares mouth opening against a yawning threshold.
- **Baseline calibration:** collects 30 mouth measurements below the opening threshold for the displayed yawn-intensity indicator.
- **Frame counters:** delay eye-closure, yawning, and head-turn alerts.
- **Display:** draws face boxes, landmarks, measurements, calibration progress, and alert banners.

The file header mentions web configuration, but the committed application has no web server, remote configuration route, or network upload implementation. Frames are processed for local display; the script does not explicitly save camera images.

## Hardware and runtime requirements

- CanMV K230 board with a camera sensor supported by its installed firmware.
- A compatible LCD or HDMI display. The default `DISPLAY_MODE` is `lcd2_4`; `lcd3_5` and `hdmi` branches are also present.
- CanMV's Python runtime and device libraries: `libs.PipeLine`, `libs.AIBase`, `libs.AI2D`, `media`, `nncase_runtime`, `ulab.numpy`, `image`, and `aidemo`.
- An SD card containing the matching models and anchor data.

These modules are device dependencies, not standard desktop Python packages. This repository contains `main.py`; the `libs` package, firmware image, models, and anchor data are **not bundled**.

### Required device files

| File expected by the code | Purpose |
| --- | --- |
| `/sdcard/examples/kmodel/face_detection_320.kmodel` | Face detector, input `320 x 320` |
| `/sdcard/examples/kmodel/face_landmark.kmodel` | Landmark model, input `192 x 192` |
| `/sdcard/examples/utils/prior_data_320.bin` | `4200 x 4` detector anchors |

Use artifacts compatible with the board's firmware and expected landmark indexing. The repository does not record model download sources, checksums, or firmware versions, so these must be established before a reproducible deployment.

## Setup and use

1. Prepare the board with compatible CanMV firmware and verify the camera and display using that firmware's examples.
2. Install the required models and anchor file at the paths above, or update their path constants in `main.py`.
3. Copy `main.py` to the board and choose `DISPLAY_MODE` for the connected display. The application rotates incoming images by `-90` degrees; confirm the mounting orientation and overlay alignment on the actual board.
4. Run the script through the CanMV IDE or device console. Desktop `python main.py` cannot supply the hardware runtime.
5. Face the camera with the mouth relaxed while the 30-sample baseline completes. Observe EAR/MAR overlays and the serial output before adjusting thresholds.

The script reports FPS and measurements every 30 frames, then prints session statistics and releases pipeline/model resources when its main loop exits through the exception handler.

## Configuration

| Setting in `Config` | Default | Meaning |
| --- | --- | --- |
| `EYE_AR_THRESH` | `0.24` | Eye-closure threshold |
| `EYE_CLOSED_FRAMES` | `12` | Low-EAR updates needed for an alert |
| `MOUTH_AR_THRESH` | `0.6` | Mouth-opening threshold |
| `YAWN_FRAMES` | `15` | High-MAR updates needed for an alert |
| `EYE_UNDETECTED_FRAMES` | `10` | Updates with insufficient eye points |
| `HEAD_TURN_FRAMES` | `1` | Initial head-turn confirmation |
| `HEAD_TURN_DELAY_FRAMES` | `10` | Further head-turn delay counter |

These delays depend on processed frames rather than elapsed time. Their duration changes with inference speed. `HEAD_LEFT_ANGLE` and `HEAD_RIGHT_ANGLE` are declared but are not used by the current head-direction helper.

## Validation and known limitations

- **Head-direction logic needs correction:** `calculate_head_pose` currently reports `Left` for `abs(yaw_angle) < 100`, including a centered value of zero. It reports `Right` only above `200`; these conditions do not implement the declared `-15`/`15` thresholds. Treat this overlay as unvalidated.
- **Complete face loss is not counted:** the main loop updates alert state only when landmark results exist. Covering the camera or leaving the frame can preserve old measurements and alert state instead of producing a new missing-face alert.
- **Single monitored face:** overlays can include multiple detections, but alert state uses only the first landmark result. There is no persistent identity or face tracking.
- **Landmark assumptions:** eye calculations access eight points even though one length check allows six. Alternative landmark outputs need stricter validation.
- No automated tests, labeled evaluation set, measured accuracy, or published performance benchmark are included. Validate orientation, glasses, lighting, face loss, and multiple faces on the target hardware before drawing conclusions.

## Demonstration

The original project links to a [LinkedIn demonstration](https://www.linkedin.com/posts/aiman-rosman-112b99302_canmv-k230-computervision-activity-7403364074580877313-Dm4b). The demonstration is supplementary context, not a benchmark or reproducibility record.

## Licensing

A repository-wide license file is not currently included. Check the terms of the firmware, libraries, and model artifacts separately.
