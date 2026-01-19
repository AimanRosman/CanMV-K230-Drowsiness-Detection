# CanMV K230 Drowsiness Detection

A real-time drowsiness detection system running on the Cannaan K230 AI accelerator board (CanMV K230). This project uses pre-trained KModel face detection and landmark models to monitor driver alertness.

## Features

- **Eyes Closed Detection**: Monitors Eye Aspect Ratio (EAR) to detect prolonged eye closure.
- **Yawn Detection**: Monitors Mouth Aspect Ratio (MAR) to detect yawning.
- **Head Pose Estimation**: Estimates yaw angle to detect if the driver is looking away (distracted).
- **Detection Alert**: Alerts when eyes are not detected (e.g., camera obstruction or looking completely away).
- **-90 Degree Rotation**: Designed for a vertically mounted camera sensor (or rotated display).

## Preview

Check out the demo video on LinkedIn: [CanMV K230 Drowsiness Detection Demo](https://www.linkedin.com/posts/aiman-rosman-112b99302_canmv-k230-computervision-activity-7403364074580877313-Dm4b?utm_source=share&utm_medium=member_desktop&rcm=ACoAAE1q-l4Bcid-9jS3ECHpZZi2SfeVB3T-Oik)

## Hardware Requirements

- **CanMV K230 Board** (Kendryte K230)
- **Camera Module** (GC2093 or similar supported sensor)
- **Display** (LCD 2.4", 3.5", or HDMI) - Configurable in code.

## File Structure

- `main.py`: The main application script.
- `libs/`: Library files for pipeline and AI operations (PipeLine, AIBase, AI2D).
- `/sdcard/examples/kmodel/`: Path to KModels (face detection and landmarks) on the device SD card.
- `/sdcard/examples/utils/`: Path to anchor data.

## Configuration

You can adjust detection thresholds in the `Config` class within `main.py`:

```python
class Config:
    EYE_AR_THRESH = 0.24       # Threshold for eye closure
    EYE_CLOSED_FRAMES = 12     # Consecutive frames to trigger sleep alert
    MOUTH_AR_THRESH = 0.6      # Threshold for mouth opening (yawn)
    YAWN_FRAMES = 15           # Consecutive frames to trigger yawn alert
    HEAD_TURN_DELAY_FRAMES = 10 # Frames before altering for head turn
```

## Usage

1. Copy the contents of this repository to the CanMV K230 file system (SD card).
2. Ensure the required KModels (`face_detection_320.kmodel`, `face_landmark.kmodel`) and anchor files are present in the specified paths.
3. Run `main.py` directly on the board using the CanMV IDE or serial terminal.

## License

[MIT License](LICENSE)
