import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = None
    ImageDraw = None
    ImageFont = None


WINDOW_CAPTURE = "whiteboard calibration - press SPACE"
WINDOW_POINTS = "whiteboard calibration - click 4 corners"
WINDOW_ASPECT = "whiteboard calibration - choose aspect ratio"
WINDOW_STREAM = "whiteboard capture - original | document"
WINDOW_PARAMS = "whiteboard document parameters"

TRACKBAR_BACKGROUND = "1 background blur"
TRACKBAR_INK_CONTRAST = "2 dark ink threshold"
TRACKBAR_COLOR_SATURATION = "3 color ink threshold"
TRACKBAR_EDGE_LOW = "4 edge low"
TRACKBAR_EDGE_HIGH = "5 edge high"
TRACKBAR_CLEANUP = "6 denoise"
TRACKBAR_STROKE_WIDTH = "7 stroke width"
TRACKBAR_INK_DARKEN = "8 ink darken"

ASPECT_RATIOS = [
    ("1:1", 1.0),
    ("2:1", 2.0),
    ("16:9", 16.0 / 9.0),
    ("4:3", 4.0 / 3.0),
]


@dataclass
class Calibration:
    camera: int
    source_points: list[list[float]]
    output_size: list[int]
    calibration_image: str
    created_at: float
    aspect_ratio: str = ""


@dataclass
class DocumentParams:
    background_blur: int
    ink_contrast: int
    color_saturation: int
    edge_low: int
    edge_high: int
    cleanup: int
    stroke_width: int
    ink_darken: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Capture a whiteboard plane from a webcam. First take one photo and "
            "click a quadrilateral, then continuously warp that region and save it."
        )
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index, usually 0.")
    parser.add_argument("--width", type=int, default=0, help="Requested camera width.")
    parser.add_argument("--height", type=int, default=0, help="Requested camera height.")
    parser.add_argument("--fps", type=int, default=0, help="Requested camera FPS.")
    parser.add_argument(
        "--backend",
        choices=["auto", "dshow", "msmf"],
        default="auto",
        help="OpenCV camera backend. On Windows, dshow often opens faster.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("whiteboard_output"),
        help="Directory for latest.png, snapshots, and calibration files.",
    )
    parser.add_argument(
        "--output-name",
        default="latest.png",
        help="Continuously updated document-style output image name.",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=None,
        help="Calibration JSON path. Defaults to <output-dir>/calibration.json.",
    )
    parser.add_argument(
        "--reuse-calibration",
        action="store_true",
        help="Load calibration JSON and skip clicking corners.",
    )
    parser.add_argument(
        "--output-width",
        type=int,
        default=0,
        help="Rectified image width. Default is inferred from clicked quadrilateral.",
    )
    parser.add_argument(
        "--output-height",
        type=int,
        default=0,
        help="Rectified image height. Default is inferred from clicked quadrilateral.",
    )
    parser.add_argument(
        "--aspect-ratio",
        choices=[name for name, _ratio in ASPECT_RATIOS],
        default="",
        help="Skip the aspect-ratio picker and use this board ratio.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=1,
        help="Save every N frames. Use a larger value to reduce disk writes.",
    )
    parser.add_argument(
        "--png-compression",
        type=int,
        default=1,
        choices=range(0, 10),
        help="PNG compression level. 0 is fastest, 9 is smallest.",
    )
    parser.add_argument(
        "--no-preview",
        action="store_true",
        help="Do not show the live split preview window after calibration.",
    )
    parser.add_argument(
        "--preview-height",
        type=int,
        default=720,
        help="Maximum split-preview window image height.",
    )
    parser.add_argument(
        "--background-blur",
        type=int,
        default=41,
        help="Odd blur kernel size used to estimate whiteboard background.",
    )
    parser.add_argument(
        "--ink-contrast",
        type=int,
        default=14,
        help="Minimum local contrast for dark ink detection. Lower catches lighter strokes.",
    )
    parser.add_argument(
        "--color-saturation",
        type=int,
        default=28,
        help="Minimum HSV saturation for colored ink detection. Lower catches paler colors.",
    )
    parser.add_argument(
        "--edge-low",
        type=int,
        default=30,
        help="Lower Canny edge threshold. Lower catches weaker and thinner strokes.",
    )
    parser.add_argument(
        "--edge-high",
        type=int,
        default=110,
        help="Upper Canny edge threshold. Lower catches more edges and more noise.",
    )
    parser.add_argument(
        "--cleanup",
        type=int,
        default=0,
        choices=[0, 1],
        help="Enable small-noise cleanup. Keep off for very thin strokes.",
    )
    parser.add_argument(
        "--stroke-width",
        type=int,
        default=1,
        choices=range(0, 5),
        help="Dilate detected ink by this many iterations in the saved document.",
    )
    parser.add_argument(
        "--ink-darken",
        type=int,
        default=72,
        choices=range(30, 101),
        help="Ink brightness percentage in the generated document. Lower is darker.",
    )
    parser.add_argument(
        "--no-controls",
        action="store_true",
        help="Disable the live parameter sliders.",
    )
    parser.add_argument(
        "--save-raw-name",
        default="",
        help="Optional file name for also saving the raw rectified camera image.",
    )
    return parser.parse_args()


def camera_backend(name: str) -> int:
    if name == "dshow":
        return cv2.CAP_DSHOW
    if name == "msmf":
        return cv2.CAP_MSMF
    return cv2.CAP_ANY


def open_camera(args: argparse.Namespace) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(args.camera, camera_backend(args.backend))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera}.")

    if args.width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if args.fps > 0:
        cap.set(cv2.CAP_PROP_FPS, args.fps)

    return cap


def draw_text(
    image: np.ndarray,
    lines: list[str],
    x: int = 16,
    y: int = 30,
    scale: float = 0.7,
    line_gap: int = 30,
    foreground: tuple[int, int, int] = (255, 255, 255),
    background: tuple[int, int, int] = (0, 0, 0),
    thickness: int = 1,
    background_thickness: int = 4,
) -> np.ndarray:
    out = image.copy()
    for line in lines:
        cv2.putText(
            out,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            background,
            background_thickness,
            cv2.LINE_AA,
        )
        cv2.putText(
            out,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            foreground,
            thickness,
            cv2.LINE_AA,
        )
        y += line_gap
    return out


def normalize_odd_kernel(value: int) -> int:
    value = max(3, int(value))
    return value if value % 2 == 1 else value + 1


def resize_to_height(image: np.ndarray, height: int) -> np.ndarray:
    if image.shape[0] == height:
        return image
    scale = height / image.shape[0]
    width = max(1, int(round(image.shape[1] * scale)))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def fit_preview(image: np.ndarray, max_height: int) -> np.ndarray:
    if max_height <= 0 or image.shape[0] <= max_height:
        return image
    return resize_to_height(image, max_height)


def noop_trackbar(value: int) -> None:
    del value


def background_to_slider(background_blur: int) -> int:
    return max(0, min(60, (normalize_odd_kernel(background_blur) - 3) // 2))


def slider_to_background(position: int) -> int:
    return 3 + 2 * max(0, int(position))


def create_parameter_controls(args: argparse.Namespace) -> None:
    cv2.namedWindow(WINDOW_PARAMS, cv2.WINDOW_NORMAL)
    cv2.createTrackbar(TRACKBAR_BACKGROUND, WINDOW_PARAMS, background_to_slider(args.background_blur), 60, noop_trackbar)
    cv2.createTrackbar(TRACKBAR_INK_CONTRAST, WINDOW_PARAMS, max(0, min(80, int(args.ink_contrast))), 80, noop_trackbar)
    cv2.createTrackbar(TRACKBAR_COLOR_SATURATION, WINDOW_PARAMS, max(0, min(150, int(args.color_saturation))), 150, noop_trackbar)
    cv2.createTrackbar(TRACKBAR_EDGE_LOW, WINDOW_PARAMS, max(0, min(200, int(args.edge_low))), 200, noop_trackbar)
    cv2.createTrackbar(TRACKBAR_EDGE_HIGH, WINDOW_PARAMS, max(1, min(300, int(args.edge_high))), 300, noop_trackbar)
    cv2.createTrackbar(TRACKBAR_CLEANUP, WINDOW_PARAMS, int(args.cleanup), 1, noop_trackbar)
    cv2.createTrackbar(TRACKBAR_STROKE_WIDTH, WINDOW_PARAMS, int(args.stroke_width), 4, noop_trackbar)
    cv2.createTrackbar(TRACKBAR_INK_DARKEN, WINDOW_PARAMS, max(5, min(100, int(args.ink_darken))), 100, noop_trackbar)


def read_document_params(args: argparse.Namespace, controls_enabled: bool) -> DocumentParams:
    if controls_enabled:
        params = DocumentParams(
            background_blur=slider_to_background(cv2.getTrackbarPos(TRACKBAR_BACKGROUND, WINDOW_PARAMS)),
            ink_contrast=cv2.getTrackbarPos(TRACKBAR_INK_CONTRAST, WINDOW_PARAMS),
            color_saturation=cv2.getTrackbarPos(TRACKBAR_COLOR_SATURATION, WINDOW_PARAMS),
            edge_low=cv2.getTrackbarPos(TRACKBAR_EDGE_LOW, WINDOW_PARAMS),
            edge_high=cv2.getTrackbarPos(TRACKBAR_EDGE_HIGH, WINDOW_PARAMS),
            cleanup=cv2.getTrackbarPos(TRACKBAR_CLEANUP, WINDOW_PARAMS),
            stroke_width=cv2.getTrackbarPos(TRACKBAR_STROKE_WIDTH, WINDOW_PARAMS),
            ink_darken=cv2.getTrackbarPos(TRACKBAR_INK_DARKEN, WINDOW_PARAMS),
        )
    else:
        params = DocumentParams(
            background_blur=args.background_blur,
            ink_contrast=args.ink_contrast,
            color_saturation=args.color_saturation,
            edge_low=args.edge_low,
            edge_high=args.edge_high,
            cleanup=args.cleanup,
            stroke_width=args.stroke_width,
            ink_darken=args.ink_darken,
        )

    params.background_blur = normalize_odd_kernel(params.background_blur)
    params.ink_contrast = max(0, int(params.ink_contrast))
    params.color_saturation = max(0, int(params.color_saturation))
    params.edge_low = max(0, int(params.edge_low))
    params.edge_high = max(params.edge_low + 1, int(params.edge_high))
    params.cleanup = 1 if int(params.cleanup) else 0
    params.stroke_width = max(0, int(params.stroke_width))
    params.ink_darken = max(5, min(100, int(params.ink_darken)))
    return params


def find_chinese_font() -> Optional[str]:
    candidates = [
        Path("C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/simhei.ttf"),
        Path("C:/Windows/Fonts/simsun.ttc"),
        Path("C:/Windows/Fonts/arialuni.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    return None


def render_parameter_panel(params: DocumentParams) -> np.ndarray:
    width, height = 920, 470
    if Image is None or ImageDraw is None or ImageFont is None:
        panel = np.full((height, width, 3), 245, dtype=np.uint8)
        lines = [
            "Parameter sliders",
            f"background blur: {params.background_blur}",
            f"dark ink threshold: {params.ink_contrast}",
            f"color ink threshold: {params.color_saturation}",
            f"edge low/high: {params.edge_low}/{params.edge_high}",
            f"denoise: {params.cleanup}",
            f"stroke width: {params.stroke_width}",
            f"ink darken: {params.ink_darken}%",
            "Install pillow to see Chinese explanations in this panel.",
        ]
        return draw_text(panel, lines)

    image = Image.new("RGB", (width, height), (248, 249, 250))
    draw = ImageDraw.Draw(image)
    font_path = find_chinese_font()
    if font_path:
        title_font = ImageFont.truetype(font_path, 26)
        body_font = ImageFont.truetype(font_path, 18)
        small_font = ImageFont.truetype(font_path, 15)
    else:
        title_font = ImageFont.load_default()
        body_font = ImageFont.load_default()
        small_font = ImageFont.load_default()

    draw.rectangle((0, 0, width, 58), fill=(34, 40, 49))
    draw.text((22, 16), "白板笔迹提取参数", fill=(255, 255, 255), font=title_font)

    rows = [
        (
            "1 background blur / 背景估计范围",
            params.background_blur,
            "越大越能消除光照不均和阴影，但太大会让局部淡笔迹变弱。",
        ),
        (
            "2 dark ink threshold / 深色笔迹阈值",
            params.ink_contrast,
            "越小越容易抓到细、浅、灰色笔迹；越大越能减少白板噪点。",
        ),
        (
            "3 color ink threshold / 彩色笔迹阈值",
            params.color_saturation,
            "越小越容易保留浅红、浅蓝等低饱和彩色笔；越大越干净。",
        ),
        (
            "4/5 edge low/high / 边缘灵敏度",
            f"{params.edge_low} / {params.edge_high}",
            "越小越容易补回细线边缘；如果背景纹理被误识别，就调高。",
        ),
        (
            "6 denoise / 去噪",
            "开" if params.cleanup else "关",
            "细笔迹建议先关；噪点明显时再打开。",
        ),
        (
            "7 stroke width / 笔迹加粗",
            params.stroke_width,
            "只影响生成图里的笔画粗细。细笔迹看不清时调到 1 或 2。",
        ),
        (
            "8 ink darken / 笔迹压暗",
            f"{params.ink_darken}%",
            "数值越小笔迹越深；不改变检测范围，只改变输出观感。",
        ),
    ]

    y = 78
    for title, value, description in rows:
        draw.rounded_rectangle((18, y - 8, width - 18, y + 43), radius=6, fill=(255, 255, 255), outline=(220, 224, 230))
        draw.text((32, y), str(title), fill=(28, 32, 38), font=body_font)
        draw.text((420, y), f"当前: {value}", fill=(20, 96, 160), font=body_font)
        draw.text((32, y + 24), description, fill=(88, 96, 105), font=small_font)
        y += 54

    draw.text((24, height - 34), "建议：细笔迹漏检时，先降低 2 和 4/5；仍不明显再增加 7。噪点变多时，提高 2/3 或打开 6。", fill=(50, 56, 64), font=small_font)
    rgb = np.array(image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def make_whiteboard_document(
    rectified: np.ndarray,
    params: DocumentParams,
) -> np.ndarray:
    """Convert a rectified whiteboard photo into a clean scan-like image."""
    blur_kernel = normalize_odd_kernel(params.background_blur)

    denoised = cv2.bilateralFilter(rectified, 7, 45, 45)
    background = cv2.GaussianBlur(denoised, (blur_kernel, blur_kernel), 0)
    normalized = cv2.divide(denoised, background, scale=245)
    normalized = cv2.convertScaleAbs(normalized, alpha=1.16, beta=8)

    gray = cv2.cvtColor(normalized, cv2.COLOR_BGR2GRAY)
    gray_background = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)
    local_dark = cv2.subtract(gray_background, gray)

    _, dark_mask = cv2.threshold(local_dark, int(params.ink_contrast), 255, cv2.THRESH_BINARY)

    hsv = cv2.cvtColor(normalized, cv2.COLOR_BGR2HSV)
    hue, saturation, value = cv2.split(hsv)
    del hue
    color_mask = cv2.inRange(
        saturation,
        int(params.color_saturation),
        255,
    )
    bright_background_mask = cv2.inRange(value, 238, 255)
    color_mask = cv2.bitwise_and(color_mask, cv2.bitwise_not(bright_background_mask))

    edges = cv2.Canny(gray, int(params.edge_low), int(params.edge_high))
    weak_dark_threshold = max(3, int(params.ink_contrast * 0.45))
    weak_color_threshold = max(8, int(params.color_saturation * 0.55))
    _, weak_dark_mask = cv2.threshold(local_dark, weak_dark_threshold, 255, cv2.THRESH_BINARY)
    weak_color_mask = cv2.inRange(saturation, weak_color_threshold, 255)
    weak_ink_mask = cv2.bitwise_or(weak_dark_mask, weak_color_mask)

    ink_mask = cv2.bitwise_or(dark_mask, color_mask)
    edge_ink_mask = cv2.bitwise_and(edges, cv2.dilate(weak_ink_mask, None, iterations=1))
    ink_mask = cv2.bitwise_or(ink_mask, edge_ink_mask)

    cleanup_kernel = np.ones((2, 2), np.uint8)
    if params.cleanup:
        ink_mask = cv2.morphologyEx(ink_mask, cv2.MORPH_OPEN, cleanup_kernel)
        ink_mask = cv2.medianBlur(ink_mask, 3)
    if params.stroke_width > 0:
        ink_mask = cv2.dilate(ink_mask, cleanup_kernel, iterations=int(params.stroke_width))

    ink_hsv = hsv.astype(np.float32)
    ink_hsv[..., 1] = np.clip(ink_hsv[..., 1] * 1.35, 0, 255)
    ink_hsv[..., 2] = np.clip(ink_hsv[..., 2] * (params.ink_darken / 100.0), 0, 235)
    enhanced_ink = cv2.cvtColor(ink_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    document = np.full_like(rectified, 255)
    document[ink_mask > 0] = enhanced_ink[ink_mask > 0]
    return document


def draw_source_boundary(frame: np.ndarray, source_points: np.ndarray) -> np.ndarray:
    out = frame.copy()
    points = source_points.astype(np.int32)
    cv2.polylines(out, [points], True, (0, 255, 255), 3, cv2.LINE_AA)

    fill = out.copy()
    cv2.fillPoly(fill, [points], (0, 255, 255))
    out = cv2.addWeighted(fill, 0.12, out, 0.88, 0)

    for label, point in zip(["TL", "TR", "BR", "BL"], points):
        cv2.circle(out, tuple(point), 5, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(
            out,
            label,
            (int(point[0]) + 8, int(point[1]) + 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return out


def make_split_preview(
    frame: np.ndarray,
    source_points: np.ndarray,
    document: np.ndarray,
    output_path: Path,
    last_save_time: Optional[float],
    max_height: int,
) -> np.ndarray:
    left = draw_source_boundary(frame, source_points)
    age = 0.0 if last_save_time is None else time.time() - last_save_time
    left = draw_text(
        left,
        ["Original", "Q/Esc: quit"],
        scale=0.45,
        line_gap=19,
        thickness=1,
        background_thickness=2,
    )
    right = draw_text(
        document,
        [
            "Generated document",
            f"Projected: {document.shape[1]} x {document.shape[0]} px",
            f"Saving: {output_path.name}    {age:.1f}s ago",
        ],
        scale=0.45,
        line_gap=19,
        thickness=1,
        background_thickness=2,
    )

    largest_height = max(left.shape[0], right.shape[0])
    target_height = min(largest_height, max_height) if max_height > 0 else largest_height
    left = resize_to_height(left, target_height)
    right = resize_to_height(right, target_height)
    divider = np.full((target_height, 4, 3), 48, dtype=np.uint8)
    preview = np.hstack([left, divider, right])
    return fit_preview(preview, max_height)


def capture_calibration_frame(cap: cv2.VideoCapture) -> np.ndarray:
    cv2.namedWindow(WINDOW_CAPTURE, cv2.WINDOW_NORMAL)

    while True:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Failed to read from camera while waiting for calibration photo.")

        shown = draw_text(
            frame,
            [
                "Aim the camera at the full whiteboard.",
                "SPACE: capture calibration photo    Q/Esc: quit",
            ],
        )
        cv2.imshow(WINDOW_CAPTURE, shown)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            raise KeyboardInterrupt
        if key == 32:
            cv2.destroyWindow(WINDOW_CAPTURE)
            return frame.copy()


def order_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32)
    if pts.shape != (4, 2):
        raise ValueError("Expected exactly four 2D points.")

    ordered = np.zeros((4, 2), dtype=np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)

    ordered[0] = pts[np.argmin(sums)]  # top-left
    ordered[2] = pts[np.argmax(sums)]  # bottom-right
    ordered[1] = pts[np.argmin(diffs)]  # top-right
    ordered[3] = pts[np.argmax(diffs)]  # bottom-left
    return ordered


def infer_output_size(ordered_points: np.ndarray) -> tuple[int, int]:
    tl, tr, br, bl = ordered_points
    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    height_right = np.linalg.norm(br - tr)
    height_left = np.linalg.norm(bl - tl)

    width = max(1, int(round(max(width_top, width_bottom))))
    height = max(1, int(round(max(height_left, height_right))))
    return width, height


def quad_area(points: np.ndarray) -> float:
    return float(abs(cv2.contourArea(points.astype(np.float32))))


def size_for_aspect(
    points: np.ndarray,
    aspect_ratio: float,
    output_width: int = 0,
    output_height: int = 0,
) -> tuple[int, int]:
    if output_width > 0 and output_height > 0:
        return int(output_width), int(output_height)
    if output_width > 0:
        return int(output_width), max(1, int(round(output_width / aspect_ratio)))
    if output_height > 0:
        return max(1, int(round(output_height * aspect_ratio))), int(output_height)

    area = quad_area(points)
    if area < 1.0:
        base_width, base_height = infer_output_size(points)
        area = float(base_width * base_height)

    width = max(1, int(round(np.sqrt(area * aspect_ratio))))
    height = max(1, int(round(width / aspect_ratio)))
    return width, height


def aspect_ratio_by_name(name: str) -> float:
    for ratio_name, ratio_value in ASPECT_RATIOS:
        if ratio_name == name:
            return ratio_value
    raise ValueError(f"Unsupported aspect ratio: {name}")


def render_aspect_picker(
    points: np.ndarray,
    selected_index: int,
    output_width: int = 0,
    output_height: int = 0,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    width, height = 980, 640
    card_rects: list[tuple[int, int, int, int]] = []

    if Image is None or ImageDraw is None or ImageFont is None:
        panel = np.full((height, width, 3), 245, dtype=np.uint8)
        lines = [
            "Choose whiteboard aspect ratio",
            "Keys 1-4 select, Enter confirms, Q/Esc quits.",
        ]
        for index, (name, ratio) in enumerate(ASPECT_RATIOS):
            output_size = size_for_aspect(points, ratio, output_width, output_height)
            prefix = ">" if index == selected_index else " "
            lines.append(f"{prefix} {index + 1}. {name}: {output_size[0]} x {output_size[1]} px")
        return draw_text(panel, lines), card_rects

    image = Image.new("RGB", (width, height), (247, 248, 250))
    draw = ImageDraw.Draw(image)
    font_path = find_chinese_font()
    if font_path:
        title_font = ImageFont.truetype(font_path, 30)
        body_font = ImageFont.truetype(font_path, 20)
        small_font = ImageFont.truetype(font_path, 16)
        mono_font = ImageFont.truetype(font_path, 18)
    else:
        title_font = ImageFont.load_default()
        body_font = ImageFont.load_default()
        small_font = ImageFont.load_default()
        mono_font = ImageFont.load_default()

    draw.rectangle((0, 0, width, 72), fill=(31, 37, 46))
    draw.text((28, 18), "选择白板原始比例", fill=(255, 255, 255), font=title_font)
    draw.text((28, 84), "点击选项或按 1-4 选择，按 Enter 确认。下方像素尺寸是投影矫正后的输出尺寸。", fill=(55, 62, 72), font=body_font)

    selected_name, selected_ratio = ASPECT_RATIOS[selected_index]
    selected_size = size_for_aspect(points, selected_ratio, output_width, output_height)
    draw.text(
        (28, 118),
        f"当前选择：{selected_name}    输出：{selected_size[0]} x {selected_size[1]} px",
        fill=(20, 95, 160),
        font=body_font,
    )

    start_x, start_y = 30, 170
    card_w, card_h = 445, 185
    gap_x, gap_y = 30, 28

    for index, (name, ratio) in enumerate(ASPECT_RATIOS):
        col = index % 2
        row = index // 2
        x1 = start_x + col * (card_w + gap_x)
        y1 = start_y + row * (card_h + gap_y)
        x2 = x1 + card_w
        y2 = y1 + card_h
        card_rects.append((x1, y1, x2, y2))

        selected = index == selected_index
        fill = (232, 244, 255) if selected else (255, 255, 255)
        outline = (25, 118, 210) if selected else (215, 221, 229)
        width_line = 4 if selected else 2
        draw.rounded_rectangle((x1, y1, x2, y2), radius=10, fill=fill, outline=outline, width=width_line)

        output_size = size_for_aspect(points, ratio, output_width, output_height)
        draw.text((x1 + 22, y1 + 18), f"{index + 1}. {name}", fill=(28, 34, 44), font=title_font)
        draw.text((x1 + 22, y1 + 58), f"{output_size[0]} x {output_size[1]} px", fill=(20, 95, 160), font=mono_font)

        box_max_w, box_max_h = 180, 92
        if ratio >= 1:
            demo_w = box_max_w
            demo_h = max(18, int(round(demo_w / ratio)))
            if demo_h > box_max_h:
                demo_h = box_max_h
                demo_w = int(round(demo_h * ratio))
        else:
            demo_h = box_max_h
            demo_w = int(round(demo_h * ratio))

        demo_x1 = x2 - 220
        demo_y1 = y1 + 62
        demo_x2 = demo_x1 + demo_w
        demo_y2 = demo_y1 + demo_h
        draw.rounded_rectangle((demo_x1, demo_y1, demo_x1 + box_max_w, demo_y1 + box_max_h), radius=6, fill=(242, 244, 247), outline=(226, 230, 236))
        draw.rectangle((demo_x1, demo_y1, demo_x2, demo_y2), fill=(255, 255, 255), outline=(38, 44, 54), width=3)
        draw.line((demo_x1 + 8, demo_y1 + 12, demo_x2 - 8, demo_y2 - 12), fill=(210, 55, 55), width=3)
        draw.line((demo_x1 + 10, demo_y2 - 16, demo_x2 - 10, demo_y1 + 16), fill=(45, 105, 200), width=3)

        draw.text((x1 + 22, y1 + 104), "示意图按比例绘制", fill=(91, 101, 114), font=small_font)
        draw.text((x1 + 22, y1 + 130), "像素由框选区域面积估算", fill=(91, 101, 114), font=small_font)

    draw.text((30, height - 40), "说明：程序会把选中的四边形投影成所选原始比例，保存的白板图使用上面显示的 px 尺寸。", fill=(54, 61, 71), font=small_font)
    rgb = np.array(image)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), card_rects


def choose_aspect_ratio(
    points: np.ndarray,
    initial_name: str = "",
    output_width: int = 0,
    output_height: int = 0,
) -> tuple[str, tuple[int, int]]:
    selected_index = 0
    if initial_name:
        for index, (name, _ratio) in enumerate(ASPECT_RATIOS):
            if name == initial_name:
                selected_index = index
                break

    card_rects: list[tuple[int, int, int, int]] = []

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        nonlocal selected_index
        del flags, param
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for index, (x1, y1, x2, y2) in enumerate(card_rects):
            if x1 <= x <= x2 and y1 <= y <= y2:
                selected_index = index
                break

    cv2.namedWindow(WINDOW_ASPECT, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_ASPECT, on_mouse)

    while True:
        panel, card_rects = render_aspect_picker(points, selected_index, output_width, output_height)
        cv2.imshow(WINDOW_ASPECT, panel)
        key = cv2.waitKey(20) & 0xFF
        if key == 27 or key == ord("q"):
            raise KeyboardInterrupt
        if key in (ord("1"), ord("2"), ord("3"), ord("4")):
            selected_index = key - ord("1")
        if key in (10, 13):
            cv2.destroyWindow(WINDOW_ASPECT)
            name, ratio = ASPECT_RATIOS[selected_index]
            output_size = size_for_aspect(points, ratio, output_width, output_height)
            return name, output_size


def select_quad(frame: np.ndarray) -> np.ndarray:
    clicked: list[tuple[int, int]] = []

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        del flags, param
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < 4:
            clicked.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and clicked:
            clicked.pop()

    cv2.namedWindow(WINDOW_POINTS, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_POINTS, on_mouse)

    while True:
        shown = frame.copy()

        for index, point in enumerate(clicked):
            cv2.circle(shown, point, 7, (0, 255, 255), -1, cv2.LINE_AA)
            cv2.putText(
                shown,
                str(index + 1),
                (point[0] + 8, point[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
                cv2.LINE_AA,
            )

        if len(clicked) >= 2:
            cv2.polylines(shown, [np.array(clicked, dtype=np.int32)], False, (0, 255, 255), 2)
        if len(clicked) == 4:
            ordered = order_points(np.array(clicked, dtype=np.float32))
            cv2.polylines(shown, [ordered.astype(np.int32)], True, (0, 220, 0), 3)
            labels = ["TL", "TR", "BR", "BL"]
            for label, point in zip(labels, ordered):
                p = tuple(np.round(point).astype(int))
                cv2.putText(
                    shown,
                    label,
                    (p[0] + 8, p[1] + 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 220, 0),
                    2,
                    cv2.LINE_AA,
                )

        shown = draw_text(
            shown,
            [
                "Click 4 whiteboard corners in any order.",
                "Enter: confirm    Right-click/U: undo    R: reset    Q/Esc: quit",
            ],
        )
        cv2.imshow(WINDOW_POINTS, shown)

        key = cv2.waitKey(20) & 0xFF
        if key == 27 or key == ord("q"):
            raise KeyboardInterrupt
        if key == ord("r"):
            clicked.clear()
        if key == ord("u") and clicked:
            clicked.pop()
        if key in (10, 13) and len(clicked) == 4:
            cv2.destroyWindow(WINDOW_POINTS)
            return order_points(np.array(clicked, dtype=np.float32))


def load_calibration(path: Path) -> Calibration:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    return Calibration(
        camera=int(data["camera"]),
        source_points=data["source_points"],
        output_size=data["output_size"],
        calibration_image=data.get("calibration_image", ""),
        created_at=float(data.get("created_at", 0.0)),
        aspect_ratio=data.get("aspect_ratio", ""),
    )


def save_calibration(path: Path, calibration: Calibration) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(asdict(calibration), file, indent=2)


def atomic_write_image(path: Path, image: np.ndarray, png_compression: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp{path.suffix}")
    params = [cv2.IMWRITE_PNG_COMPRESSION, int(png_compression)]
    ok = cv2.imwrite(str(tmp_path), image, params)
    if not ok:
        raise RuntimeError(f"Failed to write image to temporary path {tmp_path}.")
    os.replace(tmp_path, path)


def build_homography(source_points: np.ndarray, output_size: tuple[int, int]) -> np.ndarray:
    width, height = output_size
    destination = np.array(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ],
        dtype=np.float32,
    )
    return cv2.getPerspectiveTransform(source_points.astype(np.float32), destination)


def create_or_load_calibration(
    args: argparse.Namespace,
    cap: cv2.VideoCapture,
    calibration_path: Path,
) -> Calibration:
    if args.reuse_calibration:
        if not calibration_path.exists():
            raise FileNotFoundError(
                f"Calibration file does not exist: {calibration_path}. "
                "Run once without --reuse-calibration."
            )
        return load_calibration(calibration_path)

    frame = capture_calibration_frame(cap)
    points = select_quad(frame)

    if args.aspect_ratio:
        aspect_ratio_name = args.aspect_ratio
        output_width, output_height = size_for_aspect(
            points,
            aspect_ratio_by_name(aspect_ratio_name),
            args.output_width,
            args.output_height,
        )
    else:
        aspect_ratio_name, (output_width, output_height) = choose_aspect_ratio(
            points,
            output_width=args.output_width,
            output_height=args.output_height,
        )

    calibration_image = args.output_dir / "calibration_frame.png"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(calibration_image), frame)

    calibration = Calibration(
        camera=args.camera,
        source_points=points.tolist(),
        output_size=[output_width, output_height],
        calibration_image=str(calibration_image),
        created_at=time.time(),
        aspect_ratio=aspect_ratio_name,
    )
    save_calibration(calibration_path, calibration)
    return calibration


def stream_whiteboard(
    cap: cv2.VideoCapture,
    calibration: Calibration,
    output_path: Path,
    raw_output_path: Optional[Path],
    save_every: int,
    png_compression: int,
    show_preview: bool,
    args: argparse.Namespace,
) -> None:
    source_points = np.array(calibration.source_points, dtype=np.float32)
    output_size = (int(calibration.output_size[0]), int(calibration.output_size[1]))
    homography = build_homography(source_points, output_size)
    controls_enabled = show_preview and not args.no_controls

    if show_preview:
        cv2.namedWindow(WINDOW_STREAM, cv2.WINDOW_NORMAL)
    if controls_enabled:
        create_parameter_controls(args)

    frame_index = 0
    last_save_time: Optional[float] = None

    while True:
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Failed to read from camera during streaming.")

        rectified = cv2.warpPerspective(frame, homography, output_size)
        params = read_document_params(args, controls_enabled)
        document = make_whiteboard_document(
            rectified=rectified,
            params=params,
        )

        if frame_index % save_every == 0:
            atomic_write_image(output_path, document, png_compression)
            if raw_output_path is not None:
                atomic_write_image(raw_output_path, rectified, png_compression)
            last_save_time = time.time()

        if show_preview:
            preview = make_split_preview(
                frame=frame,
                source_points=source_points,
                document=document,
                output_path=output_path,
                last_save_time=last_save_time,
                max_height=args.preview_height,
            )
            cv2.imshow(WINDOW_STREAM, preview)
            if controls_enabled:
                cv2.imshow(WINDOW_PARAMS, render_parameter_panel(params))
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break
        else:
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break

        frame_index += 1


def main() -> int:
    args = parse_args()
    args.output_dir = args.output_dir.resolve()
    calibration_path = (args.calibration or (args.output_dir / "calibration.json")).resolve()
    output_path = (args.output_dir / args.output_name).resolve()
    raw_output_path = (args.output_dir / args.save_raw_name).resolve() if args.save_raw_name else None
    save_every = max(1, int(args.save_every))

    cap = open_camera(args)

    try:
        calibration = create_or_load_calibration(args, cap, calibration_path)
        print(f"Calibration saved/loaded: {calibration_path}")
        print(f"Updating document-style image: {output_path}")
        if raw_output_path is not None:
            print(f"Also updating raw rectified image: {raw_output_path}")
        print("Press Q or Esc in the preview window to quit.")
        stream_whiteboard(
            cap=cap,
            calibration=calibration,
            output_path=output_path,
            raw_output_path=raw_output_path,
            save_every=save_every,
            png_compression=args.png_compression,
            show_preview=not args.no_preview,
            args=args,
        )
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
