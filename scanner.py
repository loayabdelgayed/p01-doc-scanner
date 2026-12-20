"""Automatic document / ID scanner.

Turns an angled phone photo of a page or an ID card into a flat, rectified scan:
Canny edges -> contour + quadrilateral search -> homography -> warp -> adaptive
threshold for a clean 'scanned' look.
"""

from __future__ import annotations

import argparse
import os
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np


def order_corners(points: np.ndarray) -> np.ndarray:
    """Return the four corners as top-left, top-right, bottom-right, bottom-left."""
    pts = points.reshape(4, 2).astype(np.float32)
    ordered = np.zeros((4, 2), dtype=np.float32)

    total = pts.sum(axis=1)
    ordered[0] = pts[np.argmin(total)]      # top-left has the smallest x + y
    ordered[2] = pts[np.argmax(total)]      # bottom-right the largest

    diff = np.diff(pts, axis=1).ravel()     # y - x
    ordered[1] = pts[np.argmin(diff)]       # top-right
    ordered[3] = pts[np.argmax(diff)]       # bottom-left
    return ordered


def find_page_quad(image: np.ndarray, work_side: int = 1400) -> Optional[np.ndarray]:
    """Find the largest 4-corner contour, which is the page or card.

    Detection runs on a working copy whose long side is at most ``work_side``
    pixels, and the corners are scaled back to the input resolution.  The Canny
    thresholds, the 5x5 closing kernel and the ``approxPolyDP`` epsilon are all
    in pixels, so on a 12-megapixel phone photo the page outline stops closing
    into a single contour and nothing is found.  Normalising the working
    resolution first is what makes the same code work on a real camera file.
    """
    height, width = image.shape[:2]
    scale = max(height, width) / float(work_side)
    if scale > 1.0:
        small = cv2.resize(image, (int(round(width / scale)), int(round(height / scale))),
                           interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        small = image

    quad = _find_page_quad_at_scale(small)
    if quad is None or scale == 1.0:
        return quad
    return quad * scale


def _find_page_quad_at_scale(image: np.ndarray) -> Optional[np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    # close small gaps so the page outline is a single contour
    kernel = np.ones((5, 5), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    edges = cv2.erode(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

    image_area = image.shape[0] * image.shape[1]
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 0.15 * image_area:        # too small to be the page
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_corners(approx.reshape(4, 2))
    return None


def find_page_quad_lines(image: np.ndarray, work_side: int = 1400) -> Optional[np.ndarray]:
    """Fallback for a page whose outline will not close into one contour.

    Straight lines are fitted with a Hough transform and the four extreme
    intersections are taken as the page corners.  Used only when the contour
    search fails.
    """
    height, width = image.shape[:2]
    scale = max(height, width) / float(work_side)
    if scale > 1.0:
        small = cv2.resize(image, (int(round(width / scale)), int(round(height / scale))),
                           interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
        small = image

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 60, 180)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                            minLineLength=int(0.35 * min(small.shape[:2])), maxLineGap=12)
    if lines is None or len(lines) < 4:
        return None

    points: list = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4)[:120]:
        points.extend([(float(x1), float(y1)), (float(x2), float(y2))])
    pts = np.asarray(points, dtype=np.float32)
    total = pts.sum(axis=1)
    diff = pts[:, 1] - pts[:, 0]
    quad = np.array([pts[np.argmin(total)], pts[np.argmin(diff)],
                     pts[np.argmax(total)], pts[np.argmax(diff)]], dtype=np.float32)
    area = cv2.contourArea(quad)
    if area < 0.15 * small.shape[0] * small.shape[1] or not cv2.isContourConvex(quad.astype(np.int32)):
        return None
    return quad * scale


def warp_to_page(image: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Rectify the quad into a fronto-parallel view."""
    top_left, top_right, bottom_right, bottom_left = corners

    width = int(max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left)))
    height = int(max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right)))

    destination = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(corners, destination)
    return cv2.warpPerspective(image, H, (width, height))


def scan_effect(image: np.ndarray) -> np.ndarray:
    """Adaptive threshold to get the flat, high-contrast 'scanned document' look.

    The block size scales with the page so the threshold always sees whole characters:
    a fixed 21 px window is right for a phone snapshot but turns into pure pen-stroke
    noise on a 12 MP photograph of the same sheet.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 3)

    block = max(21, min(gray.shape) // 60)
    if block % 2 == 0:
        block += 1
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 10
    )


def scan(path: str, out_path: str = "scan.png", draw_detection: Optional[str] = None,
         work_side: int = 1400) -> np.ndarray:
    image = cv2.imread(path)
    if image is None:
        raise FileNotFoundError(path)

    corners = find_page_quad(image, work_side=work_side)
    if corners is None:
        corners = find_page_quad_lines(image, work_side=work_side)
    if corners is None:
        raise RuntimeError("page contour not found - try a shot with more contrast against the background")

    if draw_detection:
        preview = image.copy()
        cv2.polylines(preview, [corners.astype(np.int32)], True, (0, 0, 255), 4)
        for i, point in enumerate(corners.astype(int)):
            cv2.circle(preview, tuple(point), 12, (0, 255, 0), -1)
            cv2.putText(preview, str(i), tuple(point + 16), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        cv2.imwrite(draw_detection, preview)

    rectified = warp_to_page(image, corners)
    scanned = scan_effect(rectified)
    cv2.imwrite(out_path, scanned)
    return scanned


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan a photographed document into a flat image.")
    parser.add_argument("input", help="photo of a page or an ID card")
    parser.add_argument("--out", default="scan.png")
    parser.add_argument("--draw", default=None, help="optional path for the corner-detection preview")
    parser.add_argument("--work-side", type=int, default=1400,
                        help="long side of the working copy used for detection (default 1400)")
    args = parser.parse_args()
    result = scan(args.input, args.out, args.draw, work_side=args.work_side)
    print(f"scanned -> {args.out} {result.shape[1]}x{result.shape[0]}")


if __name__ == "__main__":
    main()
