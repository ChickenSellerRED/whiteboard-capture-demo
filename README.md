# Whiteboard Capture Demo

This demo uses a fixed camera to capture a selected whiteboard quadrilateral.
After calibration, the live preview is split into two panes:

- Left: original camera frame with the selected quadrilateral boundary.
- Right: generated document-style whiteboard image on a clean white background.
- A parameter window: sliders plus Chinese explanations for the extraction settings.

The saved `latest.png` is the generated document image, not the raw warped camera crop.

## Install

```powershell
cd D:\work\codex\whiteboard_capture_demo
python -m pip install -r requirements.txt
```

If `opencv-python` and `numpy` are already installed, you can run it directly.

## Run

```powershell
cd D:\work\codex\whiteboard_capture_demo
python .\whiteboard_capture.py --camera 0 --backend dshow
```

Interaction:

1. Aim the camera so the full whiteboard is visible.
2. Press `Space` to take one calibration photo.
3. Left-click the four whiteboard corners in any order.
4. Press `Enter` to confirm.
5. Choose the whiteboard's original aspect ratio: `1:1`, `2:1`, `16:9`, or `4:3`.
6. Press `Enter` to confirm the ratio.
7. The app starts the split live preview and continuously updates the output image.
8. Adjust the sliders in `whiteboard document parameters`; changes apply immediately.

Output files:

- `D:\work\codex\whiteboard_capture_demo\whiteboard_output\latest.png`
- `D:\work\codex\whiteboard_capture_demo\whiteboard_output\calibration.json`
- `D:\work\codex\whiteboard_capture_demo\whiteboard_output\calibration_frame.png`

## Useful Commands

Use another camera or request a larger camera frame:

```powershell
python .\whiteboard_capture.py --camera 1 --backend dshow --width 1920 --height 1080
```

Set generated document size:

```powershell
python .\whiteboard_capture.py --camera 0 --output-width 1920 --output-height 1080
```

Skip the ratio picker and use a known board ratio:

```powershell
python .\whiteboard_capture.py --camera 0 --aspect-ratio 16:9
```

Reuse the last calibration:

```powershell
python .\whiteboard_capture.py --camera 0 --backend dshow --reuse-calibration
```

Also save the raw perspective-corrected camera crop for debugging:

```powershell
python .\whiteboard_capture.py --camera 0 --save-raw-name raw_latest.png
```

Tune ink extraction:

```powershell
python .\whiteboard_capture.py --camera 0 --ink-contrast 10 --color-saturation 24 --edge-low 20 --edge-high 80
```

Lower values catch lighter strokes but may also keep more noise.

Disable the live sliders:

```powershell
python .\whiteboard_capture.py --camera 0 --no-controls
```

## Live Sliders

The tool opens a parameter window with sliders and Chinese explanations:

- `background blur / 背景估计范围`: larger values remove uneven lighting and shadows better, but may weaken local faint strokes.
- `dark ink threshold / 深色笔迹阈值`: lower values catch thinner, lighter, or gray strokes; higher values reduce noise.
- `color ink threshold / 彩色笔迹阈值`: lower values preserve pale red/blue/green strokes; higher values make the result cleaner.
- `edge low/high / 边缘灵敏度`: lower values recover fine line edges; raise them if board texture or reflections become ink.
- `denoise / 去噪`: keep off for very thin writing; turn on when small noise is obvious.
- `stroke width / 笔迹加粗`: thickens the saved/generated strokes only. Try `1` or `2` for thin writing.
- `ink darken / 笔迹压暗`: lower values make detected strokes darker without changing what gets detected.

For thin strokes, start with:

1. Lower `dark ink threshold`.
2. Lower `edge low` and `edge high`.
3. Keep `denoise` off.
4. Increase `stroke width` to `1` or `2`.

## Aspect Ratio Picker

After clicking the four corners, the tool shows four aspect-ratio choices with
simple diagrams:

- `1:1`
- `2:1`
- `16:9`
- `4:3`

Each option displays the corrected output size in pixels. The default calculation
uses the selected quadrilateral's pixel area, so the generated document keeps a
similar camera sampling density while enforcing the chosen original board ratio.
If you pass `--output-width` or `--output-height`, the displayed size follows that
constraint.

## Notes

This version assumes the camera and whiteboard do not move after calibration.
If the camera moves, add marker tracking such as ArUco or AprilTag, or re-detect the
whiteboard corners periodically.
