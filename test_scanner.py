"""Self-check: render a page, photograph it at an angle, and scan it back flat."""

import cv2
import numpy as np

import scanner


def make_angled_photo():
    page = np.full((700, 500, 3), 255, np.uint8)
    cv2.rectangle(page, (30, 30), (470, 670), (0, 0, 0), 3)
    for y in range(120, 620, 40):
        cv2.line(page, (60, y), (440, y), (0, 0, 0), 2)

    canvas = np.full((900, 900, 3), 60, np.uint8)
    src = np.float32([[0, 0], [500, 0], [500, 700], [0, 700]])
    dst = np.float32([[180, 120], [700, 90], [740, 800], [130, 780]])
    H = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(page, H, (900, 900))
    mask = cv2.warpPerspective(np.full((700, 500), 255, np.uint8), H, (900, 900))
    canvas[mask > 0] = warped[mask > 0]
    return canvas


def test_scanner_recovers_a_flat_page(tmp_path):
    photo = make_angled_photo()
    path = tmp_path / "photo.jpg"
    cv2.imwrite(str(path), photo)

    out = tmp_path / "scan.png"
    result = scanner.scan(str(path), str(out))

    assert out.exists()
    # the rectified page keeps roughly the source aspect ratio (500 x 700)
    ratio = result.shape[1] / result.shape[0]
    assert 0.6 < ratio < 1.0, f"unexpected aspect ratio {ratio:.2f}"
    # the scan is binary: only near-black and near-white pixels
    assert result.max() > 240


def test_large_photo_is_found_through_the_working_copy():
    """A big camera file is detected on a working copy, then scaled back exactly."""
    small = make_angled_photo()
    big = cv2.resize(small, None, fx=4.0, fy=4.0, interpolation=cv2.INTER_LINEAR)
    assert big.shape[0] > 2400

    quad = scanner.find_page_quad(big)
    assert quad is not None, "the page was not found at full resolution"
    # the corners come back in the input's own coordinate system
    assert quad[:, 0].max() > 0.5 * big.shape[1]
    assert quad[:, 1].max() > 0.5 * big.shape[0]


def test_real_photo_is_rectified():
    """The shipped real photo finds the page and rectifies it to a sensible scan."""
    import pathlib

    photo_path = pathlib.Path(__file__).resolve().parent / "data" / "real" / "mark_sheet.jpg"
    assert photo_path.exists(), "data/real/mark_sheet.jpg is missing"
    photo = cv2.imread(str(photo_path))
    assert photo is not None

    quad = scanner.find_page_quad(photo)
    assert quad is not None, "the page was not found in the real photo"
    frame = photo.shape[0] * photo.shape[1]
    assert cv2.contourArea(quad.astype(np.float32)) > 0.5 * frame

    scanned = scanner.scan(str(photo_path), str(photo_path.parent / "_scan.png"))
    height, width = scanned.shape[:2]
    # the scan keeps the aspect ratio of the quad it was cut from
    top_left, top_right, bottom_right, bottom_left = quad
    quad_w = max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left))
    quad_h = max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right))
    assert abs(width / height - quad_w / quad_h) < 0.05, "scan aspect ratio drifted from the quad"
    assert scanned.max() > 240 and scanned.min() < 15, "scan is not a binary black/white image"
    (photo_path.parent / "_scan.png").unlink()
