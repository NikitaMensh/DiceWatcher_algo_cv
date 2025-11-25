from typing import List, Dict, Tuple

import base64
import io

import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, UploadFile, File, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel


# ============================================================
# DICE PIPELINE CONSTANTS
# ============================================================

GAUSSIAN_KERNEL = (5, 5)
ADAPTIVE_BLOCK_SIZE = 21     # must be odd
ADAPTIVE_C = 5
MEDIAN_KERNEL_SIZE = 3

MIN_CIRCULARITY = 0.65
MAX_CIRCULARITY = 1.20
MIN_AREA = 34
MAX_AREA = 1000


# ============================================================
# DICE PROCESSING PIPELINE
# ============================================================

def preprocess_and_threshold(gray: np.ndarray) -> np.ndarray:
    """Gaussian blur + adaptive threshold + median blur."""
    img_blur = cv2.GaussianBlur(gray, GAUSSIAN_KERNEL, 0)

    th = cv2.adaptiveThreshold(
        img_blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        ADAPTIVE_BLOCK_SIZE,
        ADAPTIVE_C,
    )

    th = cv2.medianBlur(th, MEDIAN_KERNEL_SIZE)
    return th


def find_dice_and_points(th: np.ndarray):
    """
    Use RETR_TREE:
      - Dice contours: contours that have both parent and children.
      - Pip candidates: leaf contours whose parent is a dice contour.
    """
    contours, hierarchy = cv2.findContours(
        th, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None or len(hierarchy) == 0:
        return [], {}, contours

    hierarchy = hierarchy[0]

    dice_indices: List[int] = []
    points_in_die: Dict[int, List[np.ndarray]] = {}

    # Dice = contours with parent != -1 and child != -1
    for i, h in enumerate(hierarchy):
        child_i = h[2]
        parent_i = h[3]
        if child_i != -1 and parent_i != -1:
            dice_indices.append(i)

    dice_set = set(dice_indices)

    # Pip candidates = leaf contours with a dice parent
    for i, h in enumerate(hierarchy):
        parent_i = h[3]
        child_i = h[2]

        if parent_i in dice_set and child_i == -1:
            if parent_i not in points_in_die:
                points_in_die[parent_i] = []
            points_in_die[parent_i].append(contours[i])

    return dice_indices, points_in_die, contours


def compute_candidates(points_in_die: Dict[int, List[np.ndarray]]):
    """
    Compute (cx, cy, area, aspect, circ) for each pip candidate.
    """
    candidates: Dict[int, List[Tuple[float, float, float, float, float]]] = {}

    for die_idx, contour_list in points_in_die.items():
        lst: List[Tuple[float, float, float, float, float]] = []
        for c in contour_list:
            area = cv2.contourArea(c)
            if area <= 0:
                continue

            bx, by, bw, bh = cv2.boundingRect(c)
            aspect = max(bw, bh) / float(min(bw, bh) + 1e-6)

            perim = cv2.arcLength(c, True)
            circ = 4.0 * np.pi * area / (perim * perim + 1e-6)

            M = cv2.moments(c)
            if M["m00"] == 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]

            lst.append((cx, cy, area, aspect, circ))
        candidates[die_idx] = lst

    return candidates


def filter_candidates(
    candidates: Dict[int, List[Tuple[float, float, float, float, float]]],
    min_circ: float,
    min_area: int
) -> Dict[int, List[Tuple[float, float, float, float, float]]]:
    """
    Global pip filtering by circularity and area.
    """
    filtered: Dict[int, List[Tuple[float, float, float, float, float]]] = {}

    for die_idx, pts in candidates.items():
        new_pts: List[Tuple[float, float, float, float, float]] = []
        for (cx, cy, area, aspect, circ) in pts:
            if (
                min_area <= area <= MAX_AREA
                and min_circ <= circ <= MAX_CIRCULARITY
            ):
                new_pts.append((cx, cy, area, aspect, circ))
        filtered[die_idx] = new_pts

    return filtered


def make_dice_bboxes(
    dice_indices: List[int], contours: List[np.ndarray]
) -> List[Tuple[int, int, int, int]]:
    """Axis-aligned bounding boxes for dice."""
    bboxes: List[Tuple[int, int, int, int]] = []
    for idx in dice_indices:
        x, y, w, h = cv2.boundingRect(contours[idx])
        bboxes.append((x, y, w, h))
    return bboxes


def annotate_image(
    gray: np.ndarray,
    dice_indices: List[int],
    dice_bboxes: List[Tuple[int, int, int, int]],
    filtered: Dict[int, List[Tuple[float, float, float, float, float]]],
) -> np.ndarray:
    """Produce annotated BGR image (dice boxes, pip centers, counts)."""
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # Draw dice boxes + counts
    for k, die_idx in enumerate(dice_indices):
        x, y, w, h = dice_bboxes[k]
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)

        count = len(filtered.get(die_idx, []))
        cv2.putText(
            img,
            str(count),
            (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # Draw pip centers
    for die_idx, pts in filtered.items():
        for (cx, cy, area, aspect, circ) in pts:
            cv2.circle(img, (int(round(cx)), int(round(cy))), 4, (0, 0, 255), -1)

    return img


def process_frame(frame: np.ndarray, min_circ: float = 0.65, min_area: int = 34):
    """
    Full pipeline for a given frame (BGR or grayscale).

    Returns:
        dice_bboxes: list[ (x, y, w, h) ]
        pip_counts: list[int] – pip count per die (same order as dice_bboxes)
        annotated_img: BGR image
    """
    if frame.ndim == 3:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    else:
        gray = frame.copy()

    th = preprocess_and_threshold(gray)
    dice_indices, points_in_die, contours = find_dice_and_points(th)
    candidates = compute_candidates(points_in_die)
    filtered = filter_candidates(candidates, min_circ, min_area)
    dice_bboxes = make_dice_bboxes(dice_indices, contours)

    pip_counts = [len(filtered.get(d_idx, [])) for d_idx in dice_indices]
    annotated = annotate_image(gray, dice_indices, dice_bboxes, filtered)

    return dice_bboxes, pip_counts, annotated


# ============================================================
# FASTAPI APP (DICE OCR API)
# ============================================================

class Box(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float  
    cls: int     
    label: str   


class PredictResponse(BaseModel):
    boxes: List[Box]
    numbers: List[int]
    image_b64: str


app = FastAPI(title="Dice OCR API (Classical)", version="1.0.0")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(...),
    min_circ: float = Query(0.65, ge=0, le=1),
    min_area: int = Query(34, ge=0, le=1000),
    sort: str = Query("none", pattern="^(none|x|y)$")
):
    # Read image, convert to BGR numpy
    pil_img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    img_np = np.array(pil_img)  # RGB
    frame_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    # Run classical pipeline
    dice_bboxes, pip_counts, annotated_bgr = process_frame(frame_bgr, min_circ, min_area)

    # Build boxes with same semantics as YOLO version:
    # cls = pip_count - 1, label = str(pip_count), conf = 1.0
    boxes: List[Dict] = []
    for (x, y, w, h), count in zip(dice_bboxes, pip_counts):
        x1 = float(x)
        y1 = float(y)
        x2 = float(x + w)
        y2 = float(y + h)
        cls = max(count - 1, 0)  # 0..5 for counts 1..6; clamp if 0
        boxes.append({
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "conf": 1.0,
            "cls": cls,
            "label": str(count),
        })

    # Optional sorting by x or y of bbox
    if sort == "x":
        boxes.sort(key=lambda z: z["x1"])
    elif sort == "y":
        boxes.sort(key=lambda z: z["y1"])

    # Recompute numbers list in sorted order
    numbers = [int(b["label"]) for b in boxes]

    # Annotated image → base64 PNG
    ok, buf = cv2.imencode(".png", annotated_bgr)
    if not ok:
        return JSONResponse(
            content={"detail": "Failed to encode annotated image"},
            status_code=500,
        )
    img_b64 = base64.b64encode(buf.tobytes()).decode()
    img_b64_url = f"data:image/png;base64,{img_b64}"

    return PredictResponse(
        boxes=[Box(**b) for b in boxes],
        numbers=numbers,
        image_b64=img_b64_url,
    )
