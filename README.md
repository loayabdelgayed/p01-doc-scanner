# Automatic Document & ID Scanner

Author: Loay Abdelgayed - ID 220469
Built for the CSE381 Computer Vision capstone, Project 1 of 18, Tier 1

Turns a phone photo of a page or an ID card taken at an angle into a flat, rectified scan — the
CamScanner problem, solved with classical computer vision only.


![pipeline](docs/pipeline.jpg)

*Left: the angled phone photo. Middle: the detected page quad. Right: the rectified, thresholded scan.*

## How it works

1. **Edges** — grayscale, Gaussian blur, Canny (50/150), then a small dilate/erode pair so the page
   outline closes into one contour.
2. **Quadrilateral search** — contours sorted by area; the largest convex polygon with exactly four
   vertices that covers at least 15 % of the frame is taken as the page.
3. **Corner ordering** — the four points are sorted into top-left, top-right, bottom-right, bottom-left
   by their `x + y` sum and `y - x` difference, so the warp never rotates the page.
4. **Rectification** — `cv2.getPerspectiveTransform` from the detected quad to an axis-aligned
   rectangle whose size comes from the quad's own edge lengths, then `cv2.warpPerspective`.
5. **Scan look** — median blur plus `cv2.adaptiveThreshold`, which flattens uneven lighting and leaves
   clean black text on white.

## How to run

```bash
git clone https://github.com/loayabdelgayed/p01-doc-scanner.git && cd p01-doc-scanner
pip install -r requirements.txt
python scanner.py demo/photo_angled.jpg --out scan.png --draw detection.png
python scanner.py data/real/mark_sheet.jpg --out real_scan.png --draw real_detection.png
python test_scanner.py
```

Point it at any photo of a page or card you took yourself; `--work-side` sets the
long side of the working copy used for detection (default 1400 px).

## Results

The demo photo is a page shot from roughly 30° at 2100x1900 px. The detector finds the quad with all
four corners within a few pixels of the true ones, and the rectified output comes out at 1711x1365 —
straightened, cropped to the page, with the text sharp and the background gone.

## Results on real data

The numbers above come from a synthetic page. This section is the same code on a real camera photo,
`data/real/mark_sheet.jpg`: a Japanese multiple-choice answer sheet on a dark desk, shot at an angle
at 3072x2304 and shipped here resized to 1600x1200 (author and licence in `CREDITS.md`).

![real photo](docs/real_photo.jpg)

Left: the real photo with the quad the detector found, corners numbered in the order it returns them.
Right: the rectified, thresholded output.

- **It finds the page.** On the shipped 1600x1200 file the contour search returns
  `[(80, 43), (1518, 25), (1551, 1147), (57, 1154)]`, a quad covering 85.2 % of the
  frame, in 0.02 s. The four corners land on the sheet's own edges; the sheet fills
  the frame in this shot, so there is little background to reject.
- **The rectified scan comes out at 1493x1122**, straight, with the printed grid and
  the option letters legible, in 0.11 s end to end. 9.3 % of the output is ink.
- **The Hough-line fallback is not needed here.** `find_page_quad_lines` returns
  `None` on this photo (the sheet edge is a soft shadow, not a long straight edge
  line); it exists for photos where the contour search fails, and on this one the
  contour search succeeds first.
- **The resolution fix is what makes the original file work.** The Canny thresholds,
  the 5x5 closing kernel and the `approxPolyDP` epsilon are all in pixels, so on a
  large photo the page outline stops closing into one contour. Measured on this
  photo, with detection run at full resolution instead of on the working copy:

  | long side | full-resolution detection | working-copy detection (shipped) |
  |---|---|---|
  | 1200 px | quad found | quad found |
  | 1600 px | quad found | quad found |
  | 2000 px | quad found | quad found |
  | 2400 px | **not found** | quad found |
  | 2800 px | **not found** | quad found |
  | 3072 px (the original upload) | **not found** (`RuntimeError: page contour not found`) | quad found |

  So the same photo of the same page scans at 2000 px and fails at 2400 px until the
  detector is normalised to a working resolution, which is the fix shipped here:
  detection runs on a copy with a 1400 px long side and the corners are scaled back
  to the input resolution.
- **What is not verified:** corner accuracy is checked by eye against the sheet edge
  in the figure above, not against hand-labelled ground truth. This is one photo, so
  it shows the path works and where it broke; it is not an accuracy benchmark.

## Limitations

- The page must contrast with the background; a white page on a white desk defeats the Canny stage.
- A hand or shadow across a corner breaks the quadrilateral; the shipped fallback is a Hough line
  intersection when `approxPolyDP` does not give four vertices, but on the real photo in `data/real`
  that fallback finds nothing, so it is untested against a page it actually rescues.
- Detection runs on a 1400 px working copy, so a page that occupies a small part of a huge frame is
  found at reduced precision. The corners are scaled back exactly, but the quad itself is only as
  precise as the working copy.
- The real-photo result is one photo of one page. No corner ground truth was labelled, so the claim
  is "it finds and rectifies the page", not a corner error in pixels.

## License

MIT — see [LICENSE](LICENSE).
