# Gesture Mouse

Control your mouse with your hand through a webcam. MediaPipe tracks 21 hand landmarks, and simple distance rules turn them into mouse actions.

| Gesture | Action |
| --- | --- |
| Move your index finger | Move the cursor |
| Touch index and middle fingertips | Left click |
| Touch index fingertip and thumb | Right click |
| Open palm, move hand up or down | Scroll |

The cursor is smoothed between frames, and only the middle of the camera view is mapped to the screen, so you can reach the corners without your hand leaving the frame.

## Run it

```bash
pip install -r requirements.txt
python main.py
```

Press `q` to quit. On macOS, allow camera and accessibility access for your terminal.

The click and scroll thresholds are in `modules/gestures.py`.
