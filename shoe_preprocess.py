#!/usr/bin/env python3
"""
shoe_preprocess.py - preprocessing step for the footwear scanning table.

Turns five raw camera frames into the per-shoe cut-outs that shoe_ai.py reads.

Stages:
  1. Load       the five frames (and the same five of the empty table)
  2. Undistort  remove lens distortion using each camera's calibration
  3. Rectify    warp the top and bottom cameras onto the table plane (mm)
  4. Stitch     merge the two bottom cameras into one sole image
  5. Segment    find shoes by comparing with the empty-table frames
  6. Cut out    one image per shoe per view; the same slot number in all views
  7. Measure    sole length and width in mm from the bottom view
  8. Write      scan/slot_XX/{top,angled_a,angled_b,bottom}.png + meta.json

Input (one folder per capture; file names are the camera names):
  raw_0001/   top.png  angled_a.png  angled_b.png  bottom_1.png  bottom_2.png
  empty/      the same five frames with nothing on the table
  calibration/
    rig.json        {"table_mm": [1200, 900], "px_per_mm": 2.0}
    top.json ...    {"size": [w, h], "K": 3x3, "dist": [...], "H": 3x3}
                    K, dist = lens model;  H = undistorted pixel -> table mm

Usage:
  python shoe_preprocess.py calibrate-lens --camera top --images chess_top/ \
         --board 9x6 --square-mm 25 --calibration calibration/
  python shoe_preprocess.py register --camera top --points top_points.json \
         --calibration calibration/ --table-mm 1200 900 --px-per-mm 3
  python shoe_preprocess.py run --raw raw_0001/ --empty empty/ \
         --calibration calibration/ --out scan_0001/
  python shoe_preprocess.py export-catalogue --scan scan_known/ \
         --labels labels.json --out catalogue/     (reference images from the rig)
  python shoe_preprocess.py detect-shoes --images 5cameratest/ --out rig_crops/
         (testing only: crops shoes out of any photo, no calibration needed)
  python shoe_preprocess.py pick-points --crops rig_crops/ --camera cam0
         (once per set-up: click matching spots so bottom cameras can be grouped)
  python shoe_preprocess.py group-shoes --crops rig_crops/
         (one folder per physical shoe with its view from every camera)
  python shoe_preprocess.py make-demo     (fake rig + frames in rig_demo/)
  python shoe_preprocess.py selftest

register points file: [[u, v, X, Y], ...]  - at least 4 spots on the table
surface; u, v = pixel in the RAW camera image, X, Y = table position in mm.

Requires: numpy, opencv-python. make-demo and selftest also need shoe_ai.py
(and pillow) in the same folder.
"""
import argparse
import json
import sys
import tempfile
from pathlib import Path

from shoe_errors import ShoeError

import cv2
import numpy as np

CAMERAS = ["top", "angled_a", "angled_b", "bottom_1", "bottom_2"]
PLANE_VIEWS = {"top": ["top"], "bottom": ["bottom_1", "bottom_2"]}
ANGLED = ["angled_a", "angled_b"]
EXTS = [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]

# ---- settings to tune on the real rig ---------------------------------------
DIFF_THRESHOLD = 25         # 0-255 difference from the empty table that counts as shoe
CLOSE_MM = 4.0              # gaps smaller than this inside a shoe are filled
MIN_SHOE_AREA_MM2 = 4000    # smaller blobs on the table are ignored
MIN_ANGLED_AREA_FRAC = 3e-4 # same, for angled cameras, as a fraction of the frame
CUTOUT_MARGIN_PX = 8        # empty border around each cut-out
ROW_GAP_MM = 120            # shoes further apart than this (table Y) are separate rows
BOTTOM_AS_SEEN_FROM_BELOW = True  # matches BOTTOM_VIEW_MIRRORED in shoe_ai.py
# -----------------------------------------------------------------------------


# ================================ file I/O ===================================
def imread(path):
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ShoeError(f"Cannot read image {path}")
    return img


def imwrite(path, img):
    ok, buf = cv2.imencode(Path(path).suffix, img)
    if not ok:
        raise ShoeError(f"Cannot write image {path}")
    buf.tofile(str(path))


def read_frames(folder):
    """{camera name: BGR image} for every camera frame present in a folder."""
    out = {}
    for name in CAMERAS:
        for ext in EXTS:
            p = Path(folder) / f"{name}{ext}"
            if p.exists():
                out[name] = imread(p)
                break
    return out


def load_cam(cal_dir, name):
    p = Path(cal_dir) / f"{name}.json"
    if not p.exists():
        return {}
    cam = json.loads(p.read_text())
    for k in ("K", "dist", "H"):
        if cam.get(k) is not None:
            cam[k] = np.array(cam[k], np.float64)
    return cam


def save_cam(cal_dir, name, cam):
    Path(cal_dir).mkdir(parents=True, exist_ok=True)
    out = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in cam.items()}
    (Path(cal_dir) / f"{name}.json").write_text(json.dumps(out, indent=1))


def load_rig(cal_dir):
    p = Path(cal_dir) / "rig.json"
    if not p.exists():
        raise ShoeError(f"{p} not found. Run 'register' with --table-mm W H --px-per-mm P first.")
    return json.loads(p.read_text())


# ========================= stages 2-4: geometry ==============================
def undistort(img, cam):
    if cam.get("K") is None:
        return img
    return cv2.undistort(img, cam["K"], cam["dist"])


def plane_matrix(cam, rig):
    """Undistorted pixel -> table canvas pixel."""
    s = rig["px_per_mm"]
    return np.diag([s, s, 1.0]) @ cam["H"]


def canvas_size(rig):
    s = rig["px_per_mm"]
    return int(round(rig["table_mm"][0] * s)), int(round(rig["table_mm"][1] * s))


def rectify(img, cam, rig):
    """Warp an undistorted frame onto the table plane. Returns image + valid mask."""
    M, size = plane_matrix(cam, rig), canvas_size(rig)
    out = cv2.warpPerspective(img, M, size, flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), M, size,
                                flags=cv2.INTER_NEAREST)
    return out, valid


def mosaic(parts):
    """Blend rectified images. Each camera's weight fades towards the edge of
    what it sees, so the seam between the two bottom cameras is smooth."""
    if len(parts) == 1:
        return parts[0]
    acc = np.zeros(parts[0][0].shape, np.float32)
    wsum = np.zeros(parts[0][0].shape[:2], np.float32)
    for img, valid in parts:
        w = cv2.distanceTransform(valid, cv2.DIST_L2, 3)
        acc += img.astype(np.float32) * w[..., None]
        wsum += w
    out = (acc / np.maximum(wsum, 1e-6)[..., None]).astype(np.uint8)
    return out, ((wsum > 0) * 255).astype(np.uint8)


# ======================== stage 5: segmentation ==============================
def segment(frame, empty, valid, close_px, min_area_px):
    """Mask of everything that differs from the empty table."""
    if empty is None:  # no reference: assume the table is mostly one colour
        sample = frame[::8, ::8].reshape(-1, 3)
        empty = np.empty_like(frame)
        empty[:] = np.median(sample, axis=0).astype(np.uint8)
    diff = cv2.absdiff(cv2.GaussianBlur(frame, (5, 5), 0),
                       cv2.GaussianBlur(empty, (5, 5), 0)).max(axis=2)
    mask = ((diff > DIFF_THRESHOLD) * 255).astype(np.uint8)
    if valid is not None:
        mask[valid == 0] = 0
    k = max(3, int(close_px) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(mask)
    for c in contours:  # drawing filled outer contours also fills holes
        if cv2.contourArea(c) >= min_area_px:
            cv2.drawContours(out, [c], -1, 255, cv2.FILLED)
    return out


def components(mask):
    """Separate blobs of a mask: bounding box, centre and a cropped mask each."""
    n, lab, stats, cent = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        out.append({"x": x, "y": y, "w": w, "h": h, "area": area,
                    "cx": float(cent[i][0]), "cy": float(cent[i][1]),
                    "mask": lab[y:y + h, x:x + w] == i})
    return out


# ================== stage 6: slots, matching and cut-outs ====================
def order_slots(comps, px_per_mm):
    """Number shoes row by row (table Y), left to right (table X)."""
    comps = sorted(comps, key=lambda c: c["cy"])
    rows, gap = [], ROW_GAP_MM * px_per_mm
    for c in comps:
        if rows and c["cy"] - rows[-1][0]["cy"] <= gap:
            rows[-1].append(c)
        else:
            rows.append([c])
    return [c for row in rows for c in sorted(row, key=lambda c: c["cx"])]


def label_image(slots, shape):
    lab = np.zeros(shape, np.uint16)
    for i, c in enumerate(slots, 1):
        lab[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]][c["mask"]] = i
    return lab


def match_to_slots(comps, lab, n_slots):
    """Give each blob to the slot whose footprint it overlaps most (one each)."""
    cands = []
    for ci, c in enumerate(comps):
        under = lab[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]][c["mask"]]
        counts = np.bincount(under, minlength=n_slots + 1)[1:]
        cands += [(int(counts[si]), ci, int(si)) for si in np.nonzero(counts)[0]]
    used_c, out = set(), {}
    for _, ci, si in sorted(cands, reverse=True):
        if ci not in used_c and si not in out:
            used_c.add(ci)
            out[si] = comps[ci]
    return out


def cutout(img, c, flip=False):
    """BGRA crop of one blob; everything that is not this shoe is transparent."""
    m = CUTOUT_MARGIN_PX
    H, W = img.shape[:2]
    x0, y0 = max(0, c["x"] - m), max(0, c["y"] - m)
    x1, y1 = min(W, c["x"] + c["w"] + m), min(H, c["y"] + c["h"] + m)
    out = np.zeros((y1 - y0, x1 - x0, 4), np.uint8)
    sub = out[c["y"] - y0:c["y"] - y0 + c["h"], c["x"] - x0:c["x"] - x0 + c["w"]]
    crop = img[c["y"]:c["y"] + c["h"], c["x"]:c["x"] + c["w"]].copy()
    # shoe_ai.py treats near-black as background, so keep black shoes just above it
    crop[crop.max(axis=2) < 16] = 16
    sub[..., :3][c["mask"]] = crop[c["mask"]]
    sub[..., 3][c["mask"]] = 255
    return cv2.flip(out, 1) if flip else out


# =========================== stage 7: measuring ==============================
def measure(c, px_per_mm):
    contours, _ = cv2.findContours(c["mask"].astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
    (_, _), (a, b), angle = cv2.minAreaRect(max(contours, key=cv2.contourArea))
    return {"length_mm": round(max(a, b) / px_per_mm, 1),
            "width_mm": round(min(a, b) / px_per_mm, 1),
            "angle_deg": round(float(angle if a >= b else angle + 90) % 180, 1)}


# ============================ the whole pipeline =============================
def overview(img, slots, path):
    """Picture of the table with every slot outlined and numbered."""
    vis = img.copy()
    for i, c in enumerate(slots, 1):
        cs, _ = cv2.findContours(c["mask"].astype(np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE, offset=(c["x"], c["y"]))
        cv2.drawContours(vis, cs, -1, (0, 255, 0), 2)
        cv2.putText(vis, str(i), (int(c["cx"]) - 12, int(c["cy"]) + 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    imwrite(path, vis)


def process(raw_dir, empty_dir, cal_dir, out_dir):
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.glob("slot_*")):
        raise ShoeError(f"{out_dir}/ already contains slot folders; delete it or pick another folder.")
    rig = load_rig(cal_dir)
    ppm = rig["px_per_mm"]
    cams = {n: load_cam(cal_dir, n) for n in CAMERAS}

    # stages 1-2
    raw = read_frames(raw_dir)
    if not raw:
        raise ShoeError(f"No camera frames (top.png, bottom_1.png, ...) found in {raw_dir}")
    empty = read_frames(empty_dir) if empty_dir else {}
    if not empty:
        print("Warning: no empty-table frames; guessing the background colour instead.")
    und = {n: undistort(f, cams[n]) for n, f in raw.items()}
    und_empty = {n: undistort(f, cams[n]) for n, f in empty.items()}

    # stages 3-5 for the two views that lie in the table plane
    close_px = CLOSE_MM * ppm
    plane = {}
    for view, names in PLANE_VIEWS.items():
        names = [n for n in names if n in und and cams[n].get("H") is not None]
        if not names:
            continue
        img, valid = mosaic([rectify(und[n], cams[n], rig) for n in names])
        ref = None
        if all(n in und_empty for n in names):
            ref, _ = mosaic([rectify(und_empty[n], cams[n], rig) for n in names])
        mask = segment(img, ref, valid, close_px, MIN_SHOE_AREA_MM2 * ppm * ppm)
        plane[view] = (img, mask)
    if not plane:
        raise ShoeError("Neither the top nor the bottom cameras are usable "
                 "(need their frames and a registered H in the calibration).")

    # stage 6: the bottom view defines the slots (soles never overlap there)
    primary = "bottom" if "bottom" in plane else "top"
    slots = order_slots(components(plane[primary][1]), ppm)
    if not slots:
        raise ShoeError("No shoes found on the table.")
    lab = label_image(slots, plane[primary][1].shape)
    found = {primary: dict(enumerate(slots))}   # view -> {slot index: blob}
    source = {primary: plane[primary][0]}
    for view, (img, mask) in plane.items():
        if view != primary:
            found[view] = match_to_slots(components(mask), lab, len(slots))
            source[view] = img
    for name in ANGLED:
        if name not in und:
            continue
        if cams[name].get("H") is None:
            print(f"Warning: {name} is not registered; its shoes cannot be matched to slots.")
            continue
        img = und[name]
        mask = segment(img, und_empty.get(name), None, max(3, img.shape[1] / 300),
                       MIN_ANGLED_AREA_FRAC * img.shape[0] * img.shape[1])
        comps = components(mask)
        # project the slot footprints into this camera and match by overlap
        lab_cam = cv2.warpPerspective(lab, plane_matrix(cams[name], rig),
                                      (img.shape[1], img.shape[0]),
                                      flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        found[name] = match_to_slots(comps, lab_cam, len(slots))
        source[name] = img

    # stages 7-8
    out_dir.mkdir(parents=True, exist_ok=True)
    centres = []
    for i, c in enumerate(slots):
        d = out_dir / f"slot_{i + 1:02d}"
        d.mkdir()
        views = []
        for view in ["top"] + ANGLED + ["bottom"]:
            blob = found.get(view, {}).get(i)
            if blob is None:
                continue
            flip = view == "bottom" and BOTTOM_AS_SEEN_FROM_BELOW
            imwrite(d / f"{view}.png", cutout(source[view], blob, flip))
            views.append(view)
        centre = [round(c["cx"] / ppm, 1), round(c["cy"] / ppm, 1)]
        centres.append(centre)
        H, W = plane[primary][1].shape
        meta = {**measure(c, ppm), "centre_mm": centre, "measured_from": primary,
                "views": views,
                "touches_table_edge": bool(c["x"] <= 0 or c["y"] <= 0 or
                                           c["x"] + c["w"] >= W or c["y"] + c["h"] >= H)}
        (d / "meta.json").write_text(json.dumps(meta, indent=1))
    for view, (img, _) in plane.items():
        overview(img, slots, out_dir / f"overview_{view}.jpg")

    # demo captures carry the answers by table position; pass them on per slot
    tp = Path(raw_dir) / "truth_positions.json"
    if tp.exists():
        truth, cen = {}, np.array(centres)
        for t in json.loads(tp.read_text()):
            k = int(np.argmin(np.linalg.norm(cen - np.array(t["centre_mm"]), axis=1)))
            truth[f"slot_{k + 1:02d}"] = {x: t[x] for x in ("label", "pair", "side", "length_mm")}
        (out_dir / "truth.json").write_text(json.dumps(truth, indent=1))

    counts = ", ".join(f"{v} {len(found[v])}" for v in ["top"] + ANGLED + ["bottom"] if v in found)
    print(f"{len(slots)} shoes -> {out_dir}/   (cut-outs per view: {counts})")
    return len(slots)


def export_catalogue(scan_dir, out_dir, labels_path=None):
    """Copy the cut-outs of a scan of KNOWN shoes into catalogue folders
    (out/Brand/Model/...). labels: {"slot_01": "Nike/Pegasus 40", ...}; values
    may also be {"label": ...}, so a demo scan's truth.json works as it is."""
    scan_dir, out_dir = Path(scan_dir), Path(out_dir)
    labels = json.loads(Path(labels_path or scan_dir / "truth.json").read_text())
    n = 0
    for slot, lab in sorted(labels.items()):
        lab = lab["label"] if isinstance(lab, dict) else lab
        (out_dir / lab).mkdir(parents=True, exist_ok=True)
        for p in sorted((scan_dir / slot).glob("*.png")):
            (out_dir / lab / f"{scan_dir.name}_{slot}_{p.name}").write_bytes(p.read_bytes())
            n += 1
    print(f"{n} cut-outs from {len(labels)} shoes -> {out_dir}/")


# ============================== calibration ==================================
def calibrate_lens(cal_dir, camera, images_dir, board, square_mm):
    """Lens model from photos of a checkerboard. board = inner corners, e.g. 9x6."""
    cols, rows = board
    objp = np.zeros((cols * rows, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    paths = sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in EXTS)
    obj, img_pts, size = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.001)
    for p in paths:
        gray = cv2.cvtColor(imread(p), cv2.COLOR_BGR2GRAY)
        size = gray.shape[::-1]
        f = min(1.0, 1600 / max(size))          # detect on a smaller copy, refine at full size
        small = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else gray
        ok, corners = cv2.findChessboardCorners(
            small, (cols, rows), cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            print(f"  board not found in {p.name}")
            continue
        corners = cv2.cornerSubPix(gray, (corners / f).astype(np.float32), (11, 11), (-1, -1), crit)
        obj.append(objp)
        img_pts.append(corners)
    if len(obj) < 5:
        raise ShoeError(f"Board found in only {len(obj)} of {len(paths)} images; need at least 5.")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img_pts, size, None, None)
    cam = load_cam(cal_dir, camera)
    cam.update(size=list(size), K=K, dist=dist.ravel())
    save_cam(cal_dir, camera, cam)
    print(f"{camera}: lens calibrated from {len(obj)} images, error {rms:.2f} px "
          f"(under 1 px is good) -> {Path(cal_dir) / (camera + '.json')}")
    return K, dist.ravel()


def register(cal_dir, camera, points, table_mm=None, px_per_mm=None):
    """Find H (undistorted pixel -> table mm) from points with known table positions."""
    pts = np.array(points, np.float64).reshape(-1, 4)
    if len(pts) < 4:
        raise ShoeError("Need at least 4 points: [u, v, X_mm, Y_mm].")
    cam = load_cam(cal_dir, camera)
    px = pts[:, :2].copy()
    if cam.get("K") is not None:
        px = cv2.undistortPoints(px.reshape(-1, 1, 2), cam["K"], cam["dist"],
                                 P=cam["K"]).reshape(-1, 2)
    else:
        print(f"Note: {camera} has no lens calibration yet; registering without it.")
    H, _ = cv2.findHomography(px, pts[:, 2:], 0)
    back = cv2.perspectiveTransform(px.reshape(-1, 1, 2), H).reshape(-1, 2)
    err = float(np.linalg.norm(back - pts[:, 2:], axis=1).max())
    cam["H"] = H
    save_cam(cal_dir, camera, cam)
    rig_path = Path(cal_dir) / "rig.json"
    if table_mm or px_per_mm or not rig_path.exists():
        rig = json.loads(rig_path.read_text()) if rig_path.exists() else {}
        if table_mm:
            rig["table_mm"] = list(table_mm)
        if px_per_mm:
            rig["px_per_mm"] = px_per_mm
        if "table_mm" not in rig or "px_per_mm" not in rig:
            raise ShoeError("First registration needs --table-mm W H and --px-per-mm P.")
        rig_path.write_text(json.dumps(rig, indent=1))
    print(f"{camera}: registered to the table from {len(pts)} points, worst error {err:.2f} mm")
    return H


# ========================= synthetic rig for testing =========================
DEMO_TABLE_MM = (1200, 900)
DEMO_CANVAS_PPM = 2.0


def render_view(canvas, canvas_ppm, cam, rng, outside=(70, 65, 60), gain=1.0, noise=3.0):
    """What a camera would see of a flat canvas lying on the table: perspective,
    lens distortion, sensor noise."""
    w, h = cam["size"]
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    pts = np.stack([u.ravel(), v.ravel()], 1).reshape(-1, 1, 2)
    if cam.get("K") is not None:
        pts = cv2.undistortPoints(pts, cam["K"], cam["dist"], P=cam["K"])
    mm = cv2.perspectiveTransform(pts, cam["H"]).reshape(h, w, 2)
    img = cv2.remap(canvas, (mm[..., 0] * canvas_ppm).astype(np.float32),
                    (mm[..., 1] * canvas_ppm).astype(np.float32), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=outside)
    img = img.astype(np.float32) * gain + rng.normal(0, noise, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def demo_rig():
    """Five made-up cameras roughly like the real layout. H is stored as
    undistorted pixel -> table mm, the same as real calibration files."""
    def cam(size, f, k1, k2, mm_to_px):
        K = np.array([[f, 0, size[0] / 2], [0, f, size[1] / 2], [0, 0, 1]], np.float64)
        return {"size": list(size), "K": K, "dist": np.array([k1, k2, 0, 0, 0], np.float64),
                "H": np.linalg.inv(np.array(mm_to_px, np.float64))}

    def quad(corners_px):  # where the four table corners appear in the image
        W, H = DEMO_TABLE_MM
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        return cv2.getPerspectiveTransform(src, np.float32(corners_px))

    s, th = 1.2, np.radians(1.0)
    c, n = s * np.cos(th), s * np.sin(th)
    top = [[c, -n, 800 - c * 600 + n * 450], [n, c, 600 - n * 600 - c * 450], [0, 0, 1]]
    b = 1.3  # bottom cameras look up, so the table appears mirrored
    bottom_1 = [[0, b, 640 - b * 450], [b, 0, 480 - b * 330], [0, 0, 1]]
    bottom_2 = [[0, -b, 640 + b * 450], [-b, 0, 480 + b * 870], [0, 0, 1]]
    return {
        "top": cam((1600, 1200), 1400, -0.15, 0.03, top),
        "angled_a": cam((1600, 1200), 1300, -0.12, 0.02,
                        quad([[380, 300], [1220, 300], [1500, 1050], [100, 1050]])),
        "angled_b": cam((1600, 1200), 1300, -0.12, 0.02,
                        quad([[1500, 1050], [100, 1050], [380, 300], [1220, 300]])),
        "bottom_1": cam((1280, 960), 900, -0.20, 0.04, bottom_1),
        "bottom_2": cam((1280, 960), 900, -0.20, 0.04, bottom_2),
    }


def make_demo_rig(root, seed=0):
    """Write calibration/, empty/ and raw_0001/ for a fake table with 12 shoes
    (6 pairs, shuffled, placed diagonally)."""
    rng = np.random.default_rng(seed)
    root = Path(root)
    cams, ppm = demo_rig(), DEMO_CANVAS_PPM
    W, H = DEMO_TABLE_MM
    for name, cam in cams.items():
        save_cam(root / "calibration", name, cam)
    (root / "calibration" / "rig.json").write_text(
        json.dumps({"table_mm": [W, H], "px_per_mm": 2.0}, indent=1))

    table = np.empty((int(H * ppm), int(W * ppm), 3), np.uint8)
    table[:] = (35, 32, 30)                                   # dark glass
    cv2.rectangle(table, (0, 0), (table.shape[1] - 1, table.shape[0] - 1), (125, 120, 120), 48)
    cv2.line(table, (int(600 * ppm), 0), (int(600 * ppm), table.shape[0]), (90, 90, 95), 12)
    (root / "empty").mkdir(parents=True, exist_ok=True)
    for name, cam in cams.items():
        imwrite(root / "empty" / f"{name}.png", render_view(table, ppm, cam, rng))
    # raw_0001 = the capture to scan; raw_reference = another capture of the
    # same shoe models, to build the catalogue from (see export-catalogue)
    for folder in ("raw_reference", "raw_0001"):
        truth = _demo_capture(root / folder, table, cams, rng)
    return truth


def _demo_capture(folder, table, cams, rng):
    import shoe_ai
    ppm = DEMO_CANVAS_PPM
    scenes = {"top": table.copy(), "bottom": table.copy()}  # what is seen from above / below
    order = [(m, side) for m in range(len(shoe_ai.DEMO_MODELS)) for side in "LR"]
    rng.shuffle(order)
    spots = [(170 + 287 * col, 170 + 280 * row) for row in range(3) for col in range(4)]
    truth = []
    for (m, side), (x, y) in zip(order, spots):
        length = 270 + 8 * m + rng.normal(0, 0.8)
        x, y = x + rng.uniform(-5, 5), y + rng.uniform(-5, 5)
        ang = 45 + rng.uniform(-6, 6)
        bgr = lambda im: cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
        sprites = {
            # the sole as seen from below; in table coordinates it is mirrored
            "bottom": cv2.flip(bgr(shoe_ai._draw_shoe(m, side, rng, angle=ang)), 1),
            # the shoe from above: same outline, its own readable print
            "top": bgr(shoe_ai._draw_shoe(m, side, rng, angle=-ang, view="top")),
        }
        f = length / shoe_ai.DEMO_SHOE_H * ppm
        for view, spr in sprites.items():
            spr = cv2.resize(spr, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
            h, w = spr.shape[:2]
            x0, y0 = int(x * ppm - w / 2), int(y * ppm - h / 2)
            region = scenes[view][y0:y0 + h, x0:x0 + w]
            m_spr = spr.max(axis=2) > 12
            region[m_spr] = spr[m_spr]
        truth.append({"centre_mm": [round(x, 1), round(y, 1)], "side": side, "pair": m,
                      "label": "/".join(shoe_ai.DEMO_MODELS[m]), "length_mm": round(length, 1)})

    folder.mkdir(parents=True, exist_ok=True)
    for name, cam in cams.items():
        scene = scenes["bottom" if name.startswith("bottom") else "top"]
        imwrite(folder / f"{name}.png", render_view(scene, ppm, cam, rng, gain=1.02))
    (folder / "truth_positions.json").write_text(json.dumps(truth, indent=1))
    return truth


def make_demo(root="rig_demo"):
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ShoeError(f"{root}/ already contains files; delete it or pick another folder.")
    truth = make_demo_rig(root)
    print(f"Demo rig: 5 cameras, {len(truth)} shoes -> {root}/ "
          "(calibration, empty, raw_reference, raw_0001)")
    common = f"--empty {root}/empty --calibration {root}/calibration"
    print("Next:")
    print(f"  python shoe_preprocess.py run --raw {root}/raw_0001 {common} --out scan_0002")
    print("  python shoe_ai.py run --scan scan_0002/ --out results_0002.json")


# ================================ self-test ==================================
def _test_lens(tmp, rng):
    """Render a checkerboard from several poses, then recover the lens model."""
    sq, cols, rows, ppm, margin = 25.0, 9, 6, 4.0, 40.0
    bw, bh = (cols + 1) * sq + 2 * margin, (rows + 1) * sq + 2 * margin
    board = np.full((int(bh * ppm), int(bw * ppm), 3), 255, np.uint8)
    for r in range(rows + 1):
        for c in range(cols + 1):
            if (r + c) % 2 == 0:
                p0 = (int((margin + c * sq) * ppm), int((margin + r * sq) * ppm))
                p1 = (int((margin + (c + 1) * sq) * ppm) - 1, int((margin + (r + 1) * sq) * ppm) - 1)
                cv2.rectangle(board, p0, p1, (0, 0, 0), cv2.FILLED)
    size, f = (960, 720), 800.0
    K = np.array([[f, 0, 480], [0, f, 360], [0, 0, 1]])
    dist = np.array([-0.18, 0.05, 0, 0, 0])
    centre = np.array([bw / 2, bh / 2, 0])
    d = tmp / "chess"
    d.mkdir()
    poses = [(0, 0, 0, 0), (0.45, 0, 60, 0), (-0.45, 0, -60, 20), (0, 0.45, 0, 50),
             (0, -0.45, 30, -50), (0.3, 0.3, -70, -40), (-0.3, 0.3, 80, 40),
             (0.3, -0.3, -50, 50), (-0.25, -0.35, 60, -30), (0.15, 0.1, 100, 0)]
    for i, (rx, ry, tx, ty) in enumerate(poses):
        R, _ = cv2.Rodrigues(np.array([rx, ry, 0.05 * i]))
        t = np.array([tx, ty, 430.0]) - R @ centre
        mm_to_px = K @ np.column_stack([R[:, 0], R[:, 1], t])
        cam = {"size": list(size), "K": K, "dist": dist, "H": np.linalg.inv(mm_to_px)}
        imwrite(d / f"{i:02d}.png", render_view(board, ppm, cam, rng, outside=(255, 255, 255), noise=2))
    K2, dist2 = calibrate_lens(tmp / "cal", "lens_test", d, (cols, rows), sq)
    f_err = abs(K2[0, 0] - f) / f
    print(f"  focal length recovered within {f_err:.1%}, k1 {dist2[0]:+.3f} (true {dist[0]:+.3f})")
    return f_err < 0.03 and abs(dist2[0] - dist[0]) < 0.05


def _test_register(tmp):
    """Recover a camera's table registration from a few known points."""
    cam = demo_rig()["angled_a"]
    save_cam(tmp / "cal2", "angled_a", {k: cam[k] for k in ("size", "K", "dist")})
    mm = np.float64([[0, 0], [1200, 0], [1200, 900], [0, 900], [600, 450], [300, 700]])
    und = cv2.perspectiveTransform(mm.reshape(-1, 1, 2), np.linalg.inv(cam["H"])).reshape(-1, 2)
    # undistorted pixel -> raw pixel, the way the lens would bend it
    norm = (np.column_stack([und, np.ones(len(und))]) @ np.linalg.inv(cam["K"]).T)
    raw, _ = cv2.projectPoints(norm, np.zeros(3), np.zeros(3), cam["K"], cam["dist"])
    H = register(tmp / "cal2", "angled_a", np.column_stack([raw.reshape(-1, 2), mm]),
                 table_mm=DEMO_TABLE_MM, px_per_mm=2.0)
    probe = np.float64([[[800, 700]], [[400, 500]]])
    err = np.abs(cv2.perspectiveTransform(probe, H) - cv2.perspectiveTransform(probe, cam["H"])).max()
    return err < 0.5


def selftest():
    import shoe_ai
    rng = np.random.default_rng(1)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        print("1. Lens calibration")
        lens_ok = _test_lens(tmp, rng)
        print("2. Table registration")
        reg_ok = _test_register(tmp)
        print("3. Full pipeline on a synthetic table")
        truth = make_demo_rig(tmp / "rig")
        n = process(tmp / "rig" / "raw_0001", tmp / "rig" / "empty",
                    tmp / "rig" / "calibration", tmp / "scan")
        slot_truth = json.loads((tmp / "scan" / "truth.json").read_text())
        full = len_ok = 0
        for slot, t in slot_truth.items():
            meta = json.loads((tmp / "scan" / slot / "meta.json").read_text())
            full += len(meta["views"]) == 4
            len_ok += abs(meta["length_mm"] - t["length_mm"]) <= 0.03 * t["length_mm"]
        print(f"  Shoes found:          {n}/{len(truth)}")
        print(f"  All four views:       {full}/{len(truth)}")
        print(f"  Length within 3%:     {len_ok}/{len(truth)}")
        print("4. AI step on the preprocessed scan (stand-in embedder)")
        emb = shoe_ai.Embedder("pixels")
        rig = tmp / "rig"
        process(rig / "raw_reference", rig / "empty", rig / "calibration", tmp / "scan_ref")
        export_catalogue(tmp / "scan_ref", tmp / "catalogue")
        shoe_ai.build_catalogue(tmp / "catalogue", tmp / "cat.npz", emb)
        results = shoe_ai.run_scan(tmp / "scan", tmp / "cat.npz", emb, max_cost=0.6)
        shoe_ai.score(results, slot_truth)
        # Pairing and left/right depend on the geometry produced here, so they
        # must be perfect. Brand matching on fake colour-block shoes is only
        # reported: it tests the embedder, not the preprocessing.
        by_pair = {}
        for r in results:
            by_pair.setdefault(r["pair_id"], set()).add(slot_truth[r["slot"]]["pair"])
        ai_ok = (None not in by_pair and all(len(v) == 1 for v in by_pair.values())
                 and all(r["side"] == slot_truth[r["slot"]]["side"] for r in results))
    ok = (lens_ok and reg_ok and n == len(truth) and len(slot_truth) == len(truth)
          and full == len(truth) and len_ok == len(truth) and ai_ok)
    print("SELF-TEST PASSED" if ok else "SELF-TEST FAILED")
    return 0 if ok else 1


# ================= detection without calibration (for testing) ===============
DETECTOR = "google/owlv2-base-patch16-ensemble"   # finds objects from a text description
DETECT_QUERIES = ["a shoe", "a sneaker", "the sole of a shoe"]
DETECT_THRESHOLD = 0.3      # lower finds more shoes but also more non-shoes
DETECT_MIN_AREA = 0.0015    # boxes smaller than this fraction of the photo are ignored
DETECT_MERGE = 0.5          # boxes sharing more than this of the smaller one become one shoe
                            # (bottom and straight-down cameras only; in angled views
                            # neighbouring shoes really do overlap)
CLICK_OUTLIER = 0.4         # clicks this far (shoe lengths) from what the others predict are ignored


def _detect_boxes(img, model, proc, merge=True):
    """Shoe boxes in one photo (PIL, about 2000 px wide). The detector shrinks
    every input to 960 px, so the photo is also searched in four overlapping
    quarters to keep small shoes visible; duplicates are merged afterwards."""
    import torch
    import torchvision
    W, H = img.size
    tw, th = int(W * 0.6), int(H * 0.6)
    tiles = [(0, 0, W, H)] + [(x, y, x + tw, y + th) for x in (0, W - tw) for y in (0, H - th)]
    boxes, scores = [], []
    for x0, y0, x1, y1 in tiles:
        crop = img.crop((x0, y0, x1, y1))
        inp = proc(text=[DETECT_QUERIES], images=crop, return_tensors="pt")
        with torch.no_grad():
            out = model(**inp)
        s = max(crop.size)  # the processor pads to a square
        res = proc.image_processor.post_process_object_detection(
            out, threshold=DETECT_THRESHOLD, target_sizes=torch.tensor([[s, s]]))[0]
        for b, sc in zip(res["boxes"].numpy(), res["scores"].numpy()):
            b = np.clip(b + [x0, y0, x0, y0], 0, [W, H, W, H])
            area = (b[2] - b[0]) * (b[3] - b[1]) / (W * H)
            if DETECT_MIN_AREA <= area <= 0.2:  # skip specks and whole-table boxes
                boxes.append(b)
                scores.append(float(sc))
    if not boxes:
        return []
    boxes, scores = np.array(boxes), np.array(scores)
    keep = torchvision.ops.nms(torch.tensor(boxes, dtype=torch.float32),
                               torch.tensor(scores, dtype=torch.float32), 0.4).numpy()
    # A shoe is sometimes found twice, or as two halves. Boxes that share more
    # than DETECT_MERGE of the smaller box are merged into one covering both.
    kept = [boxes[i].copy() for i in keep]
    if not merge:  # angled view: only drop boxes lying almost entirely inside another
        out = []
        for b in kept:
            if not any(max(0, min(b[2], k[2]) - max(b[0], k[0])) *
                       max(0, min(b[3], k[3]) - max(b[1], k[1])) > 0.85 * (b[2] - b[0]) * (b[3] - b[1])
                       for k in out):
                out.append(b)
        return sorted(out, key=lambda b: (b[1] + b[3], b[0]))
    merged = True
    while merged:
        merged = False
        for a in range(len(kept)):
            for b in range(a + 1, len(kept)):
                A, B = kept[a], kept[b]
                ix = max(0, min(A[2], B[2]) - max(A[0], B[0]))
                iy = max(0, min(A[3], B[3]) - max(A[1], B[1]))
                small = min((A[2] - A[0]) * (A[3] - A[1]), (B[2] - B[0]) * (B[3] - B[1]))
                if ix * iy > DETECT_MERGE * small:
                    kept[a] = np.array([min(A[0], B[0]), min(A[1], B[1]),
                                        max(A[2], B[2]), max(A[3], B[3])])
                    del kept[b]
                    merged = True
                    break
            if merged:
                break
    return sorted(kept, key=lambda b: (b[1] + b[3], b[0]))


def detect_shoes(images, out_dir):
    """Find shoes in ordinary photos (no calibration, no empty table) and save
    each as a crop, to test brand and condition recognition on real rig photos
    before the rig is calibrated. Not a replacement for 'run': crops are
    rectangles with background, not cut-outs, and nothing is measured."""
    from PIL import Image, ImageDraw, ImageFont
    from transformers import Owlv2ForObjectDetection, Owlv2Processor
    proc = Owlv2Processor.from_pretrained(DETECTOR)
    model = Owlv2ForObjectDetection.from_pretrained(DETECTOR).eval()
    out_dir = Path(out_dir)
    (out_dir / "unsorted").mkdir(parents=True, exist_ok=True)
    paths = []
    for p in images:
        p = Path(p)
        paths += sorted(q for q in p.iterdir() if q.suffix.lower() in EXTS) if p.is_dir() else [p]
    total = 0
    font = ImageFont.load_default(size=36)
    detections = {}   # photo name -> boxes in full-resolution pixels, for grouping
    for p in paths:
        full = Image.open(p).convert("RGB")
        f = min(1.0, 2000 / full.width)
        small = full.resize((int(full.width * f), int(full.height * f)), Image.LANCZOS)
        role = CAMERA_ROLES.get(camera_of(p.name))
        boxes = _detect_boxes(small, model, proc, merge=role in ("top", "bottom"))
        vis = small.copy()
        draw = ImageDraw.Draw(vis)
        entries = []
        for k, b in enumerate(boxes, 1):
            fb = tuple(int(v / f) for v in b)
            pad = int(0.04 * max(fb[2] - fb[0], fb[3] - fb[1]))  # keep the shoe's edges
            fb = (max(0, fb[0] - pad), max(0, fb[1] - pad),
                  min(full.width, fb[2] + pad), min(full.height, fb[3] + pad))
            name = f"{p.stem}_{k:02d}.jpg"
            full.crop(fb).save(out_dir / "unsorted" / name, quality=92)
            entries.append({"crop": name, "box": [int(v) for v in fb]})
            draw.rectangle(tuple(b), outline=(0, 255, 0), width=4)
            draw.text((b[0] + 6, b[1] + 4), str(k), fill=(255, 0, 0), font=font,
                      stroke_width=3, stroke_fill=(255, 255, 255))
        vis.save(out_dir / f"overview_{p.stem}.jpg", quality=85)
        detections[p.name] = {"path": str(p.resolve()), "size": list(full.size), "shoes": entries}
        total += len(boxes)
        print(f"{p.name}: {len(boxes)} shoes")
    (out_dir / "detections.json").write_text(json.dumps(detections, indent=1))
    print(f"{total} crops -> {out_dir / 'unsorted'}/   (numbered boxes in {out_dir}/overview_*.jpg)")
    return total


# ============ grouping: which crops from different cameras are one shoe =========
# camera name (start of the photo's file name) -> the view it provides
CAMERA_ROLES = {"gige2": "top", "gige1": "angled_a", "gige3": "angled_b",
                "cam0": "bottom", "cam1": "bottom",
                # names used by the fake rig
                "top": "top", "angled_a": "angled_a", "angled_b": "angled_b",
                "bottom_1": "bottom", "bottom_2": "bottom"}
MATCH_MAX_DIST = 0.9     # farthest (in shoe lengths) a mapped shoe may land from its match
TPS_MIN_POINTS = 10      # with this many clicked points, a bendable map absorbs lens distortion


def camera_of(file_name):
    stem = Path(file_name).stem
    for k in sorted(CAMERA_ROLES, key=len, reverse=True):
        if stem.startswith(k):
            return k
    return None


def _point_map(points, outlier_px=None):
    """Map from one camera's pixels to the reference camera's pixels, from
    clicked pairs [[u, v, U, V], ...]. Two kinds of map are tried: a
    perspective map (exact for a flat table and a lens without distortion)
    and, with TPS_MIN_POINTS or more clicks, a thin-plate spline that can also
    bend with fisheye distortion. Each is scored by leaving every click out in
    turn and predicting it from the others; the better one is used. Returns
    the map, its name and the left-out error at every click."""
    from scipy.interpolate import RBFInterpolator
    pts = np.asarray(points, np.float64).reshape(-1, 4)
    src, dst = pts[:, :2], pts[:, 2:]

    def perspective(s, d):
        H, _ = cv2.findHomography(s, d, 0)
        return lambda xy: cv2.perspectiveTransform(
            np.asarray(xy, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)

    def spline(s, d):
        f = RBFInterpolator(s, d, kernel="thin_plate_spline", smoothing=1.0)
        return lambda xy: f(np.asarray(xy, np.float64).reshape(-1, 2))

    def left_out(fit):
        return [float(np.linalg.norm(fit(src[np.arange(len(src)) != i], dst[np.arange(len(src)) != i])
                                     (src[i:i + 1])[0] - dst[i])) for i in range(len(src))]

    if len(src) <= 4:
        return perspective(src, dst), "perspective", [], []
    options = [("perspective", perspective)] + ([("bendable", spline)]
                                                if len(src) >= TPS_MIN_POINTS else [])
    def best():
        scored = [(np.median(e), name, fit, e) for name, fit in options for e in [left_out(fit)]]
        return min(scored, key=lambda t: t[0])[1:]

    name, fit, loo = best()
    ignored, idx = [], np.arange(len(src))
    # a mis-click pulls the map off for every shoe; drop the worst one at a time
    while outlier_px and max(loo) > outlier_px and len(src) > 8:
        k = int(np.argmax(loo))
        ignored.append(int(idx[k]))
        keep = np.arange(len(src)) != k
        src, dst, idx = src[keep], dst[keep], idx[keep]
        options = [o for o in options if o[0] == "perspective" or len(src) >= TPS_MIN_POINTS]
        name, fit, loo = best()
    return fit(src, dst), name, loo, ignored


def _box_iou(A, B):
    """Overlap (intersection over union) of every box in A with every box in B."""
    ix = np.clip(np.minimum(A[:, None, 2], B[None, :, 2]) - np.maximum(A[:, None, 0], B[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(A[:, None, 3], B[None, :, 3]) - np.maximum(A[:, None, 1], B[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda X: (X[:, 2] - X[:, 0]) * (X[:, 3] - X[:, 1])
    return inter / (area(A)[:, None] + area(B)[None, :] - inter + 1e-9)


def _map_boxes(fmap, boxes):
    """Boxes carried through a map (corners and edge midpoints, then their bounds)."""
    out = []
    for x0, y0, x1, y1 in boxes:
        xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
        q = fmap([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [xm, y0], [x1, ym], [xm, y1], [x0, ym]])
        out.append([q[:, 0].min(), q[:, 1].min(), q[:, 0].max(), q[:, 1].max()])
    return np.array(out)


def _assign(proj, ref_c, scale, sim=None, iou=None):
    """One-to-one matching of mapped shoe positions to reference shoes. sim =
    how alike they look (top cameras); iou = how well the mapped outline
    covers the reference outline (bottom cameras, whose soles look different)."""
    from scipy.optimize import linear_sum_assignment
    D = np.linalg.norm(proj[:, None] - ref_c[None], axis=2) / scale
    cost = D.copy() if sim is None else (1 - sim) + D
    if iou is not None:
        cost = cost + (1 - iou)
    cost[D > MATCH_MAX_DIST] = 1e6
    r, c = linear_sum_assignment(cost)
    return [(i, j) for i, j in zip(r, c) if cost[i, j] < 1e6]


def _auto_map(sim, cam_c, ref_c, scale):
    """Perspective map between two top cameras found without any clicking:
    shoes that are each other's closest look-alike give a first guess, RANSAC
    keeps the geometrically consistent ones, then the fit is refined on all
    shoes that the guess matched. None if too few shoes agree."""
    a2b, b2a = sim.argmax(1), sim.argmax(0)
    mutual = [(i, int(a2b[i])) for i in range(len(cam_c)) if b2a[a2b[i]] == i]
    if len(mutual) < 4:
        return None, 0
    H, inl = cv2.findHomography(np.float32([cam_c[i] for i, _ in mutual]),
                                np.float32([ref_c[j] for _, j in mutual]),
                                cv2.RANSAC, 0.6 * scale)
    if H is None or inl.sum() < 4:
        return None, 0
    n = int(inl.sum())
    for _ in range(3):
        proj = cv2.perspectiveTransform(cam_c.reshape(-1, 1, 2), H).reshape(-1, 2)
        pairs = _assign(proj, ref_c, scale, sim)
        if len(pairs) < 4:
            break
        H2, inl = cv2.findHomography(np.float32([cam_c[i] for i, _ in pairs]),
                                     np.float32([ref_c[j] for _, j in pairs]),
                                     cv2.RANSAC, 0.4 * scale)
        if H2 is None:
            break
        H, n = H2, int(inl.sum())
    return (lambda xy: cv2.perspectiveTransform(
        np.asarray(xy, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)), n


def group_shoes(crops_dir):
    """Turn the per-camera crops of detect-shoes into one folder per physical
    shoe holding every view of it (shoes/shoe_XX/top.jpg, angled_a.jpg, ...),
    which shoe_ai.py reads like a rig scan.

    The straight-down camera is the reference: every shoe it sees becomes a
    group. Angled top cameras are matched to it automatically (look + position).
    Bottom cameras see soles, which look nothing like the tops, so they are
    matched by position only, through points clicked once with pick-points."""
    from PIL import Image, ImageDraw, ImageFont
    import shoe_ai
    crops_dir = Path(crops_dir)
    out = crops_dir / "shoes"
    if out.exists() and any(out.iterdir()):
        raise ShoeError(f"{out}/ already exists; delete it to group again.")
    det = json.loads((crops_dir / "detections.json").read_text())
    cams = {}
    for name, d in det.items():
        cam = camera_of(name)
        if cam is None:
            print(f"Skipping {name}: its name does not start with a camera in CAMERA_ROLES.")
            continue
        b = np.array([s["box"] for s in d["shoes"]], np.float64).reshape(-1, 4)
        cams[cam] = {**d, "role": CAMERA_ROLES[cam], "boxes": b,
                     "centres": np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)}
    refs = [c for c in cams if cams[c]["role"] == "top"]
    if len(refs) != 1:
        raise ShoeError(f"Need exactly one straight-down ('top') camera, found: {refs or 'none'}")
    ref = refs[0]
    R = cams[ref]
    if not len(R["shoes"]):
        raise ShoeError(f"No shoes were detected in the straight-down camera ({ref}).")
    scale = float(np.median(np.maximum(R["boxes"][:, 2] - R["boxes"][:, 0],
                                       R["boxes"][:, 3] - R["boxes"][:, 1])))

    emb = None  # loaded only if an angled camera needs automatic matching
    def looks(cam):
        nonlocal emb
        emb = emb or shoe_ai.Embedder("dinov2")
        ims = [Image.open(crops_dir / "unsorted" / s["crop"]).convert("RGB")
               for s in cams[cam]["shoes"]]
        E = np.stack([emb([im.rotate(90 * k, expand=True) for k in range(4)]).mean(0) for im in ims])
        return E / np.linalg.norm(E, axis=1, keepdims=True)

    groups = {j: {"top": (ref, j)} for j in range(len(R["shoes"]))}
    used = {ref: set(range(len(R["shoes"])))}
    for cam, C in cams.items():
        if cam == ref or not len(C["shoes"]):
            continue
        pts_file = crops_dir / f"points_{cam}.json"
        sim = None
        iou = None
        if pts_file.exists():
            clicks = json.loads(pts_file.read_text())
            fmap, kind, loo, ignored = _point_map(clicks, CLICK_OUTLIER * scale)
            how = f"{len(clicks) - len(ignored)} clicked points, {kind} map"
            if loo:
                how += f", typical error {np.median(loo) / scale:.2f} shoe lengths"
            if ignored:
                print(f"{cam}: ignored click pair(s) {sorted(k + 1 for k in ignored)}, which disagree "
                      f"with the others; redo them in pick-points if you want them counted.")
            iou = _box_iou(_map_boxes(fmap, C["boxes"]), R["boxes"])
        elif C["role"] in ("angled_a", "angled_b"):
            ref_looks = looks(ref) if "looks" not in R else R["looks"]
            R["looks"] = ref_looks
            sim = looks(cam) @ ref_looks.T
            fmap, n = _auto_map(sim, C["centres"], R["centres"], scale)
            # trust the automatic map only if most of this camera's shoes agree with it
            if fmap is None or n < max(6, 0.5 * len(C["shoes"])):
                print(f"{cam}: automatic matching not reliable ({n} shoes agree); click points:\n"
                      f"  python shoe_preprocess.py pick-points --crops {crops_dir} --camera {cam}")
                continue
            how = f"automatic, {n} shoes agree"
        else:
            print(f"{cam}: no points_{cam}.json, so its shoes are not grouped. Run:\n"
                  f"  python shoe_preprocess.py pick-points --crops {crops_dir} --camera {cam}")
            continue
        pairs = _assign(fmap(C["centres"]), R["centres"], scale, sim, iou)
        role = C["role"]
        for i, j in pairs:
            area = np.prod(C["boxes"][i, 2:] - C["boxes"][i, :2])
            old = groups[j].get(role)
            # two bottom cameras overlap: keep the bigger (less distorted) view
            if old is None or area > np.prod(cams[old[0]]["boxes"][old[1], 2:] - cams[old[0]]["boxes"][old[1], :2]):
                if old is not None:
                    used[old[0]].discard(old[1])
                groups[j][role] = (cam, i)
                used.setdefault(cam, set()).add(i)
        print(f"{cam} ({role}): {len(pairs)}/{len(C['shoes'])} shoes matched ({how})")

    # write one folder per shoe, numbered like the reference camera
    out.mkdir(parents=True, exist_ok=True)
    for j, views in groups.items():
        d = out / f"shoe_{j + 1:02d}"
        d.mkdir()
        sources = {}
        for role, (cam, i) in views.items():
            crop = cams[cam]["shoes"][i]["crop"]
            (d / f"{role}.jpg").write_bytes((crops_dir / "unsorted" / crop).read_bytes())
            sources[role] = crop
        (d / "meta.json").write_text(json.dumps(
            {"cutout": False, "sources": sources,
             "note": "crops with background from detect-shoes; no size measurement"}, indent=1))
    lost = out / "_unmatched"
    for cam, C in cams.items():
        for i, s in enumerate(C["shoes"]):
            if i not in used.get(cam, set()):
                lost.mkdir(exist_ok=True)
                (lost / s["crop"]).write_bytes((crops_dir / "unsorted" / s["crop"]).read_bytes())

    # overviews: the same shoe number in every camera, to check the grouping by eye
    font = ImageFont.load_default(size=40)
    owner = {(cam, i): j for j, views in groups.items() for cam, i in views.values()}
    rng = np.random.default_rng(1)
    colours = [tuple(int(v) for v in rng.integers(80, 256, 3)) for _ in groups]
    for cam, C in cams.items():
        im = Image.open(C["path"]).convert("RGB")
        f = 2000 / im.width
        im = im.resize((2000, int(im.height * f)))
        dr = ImageDraw.Draw(im)
        for i, b in enumerate(C["boxes"] * f):
            j = owner.get((cam, i))
            col = colours[j] if j is not None else (255, 0, 0)
            dr.rectangle(tuple(b), outline=col, width=5 if j is not None else 2)
            dr.text((b[0] + 6, b[1] + 4), f"{j + 1}" if j is not None else "?", fill=col,
                    font=font, stroke_width=4, stroke_fill=(0, 0, 0))
        im.save(out / f"overview_{cam}.jpg", quality=85)

    # contact sheet: one row per shoe, its views side by side, quickest way to check
    order = ["top", "angled_a", "angled_b", "bottom"]
    cell, label_w = 220, 110
    rows = list(groups.items())
    for start in range(0, len(rows), 20):
        part = rows[start:start + 20]
        sheet = Image.new("RGB", (label_w + cell * len(order), 30 + cell * len(part)), (30, 30, 30))
        dr = ImageDraw.Draw(sheet)
        small = ImageFont.load_default(size=20)
        for c, role in enumerate(order):
            dr.text((label_w + c * cell + 8, 5), role, fill=(220, 220, 220), font=small)
        for r, (j, views) in enumerate(part):
            y = 30 + r * cell
            dr.text((8, y + cell // 2 - 12), f"shoe {j + 1}", fill=(255, 255, 255), font=small)
            for c, role in enumerate(order):
                if role in views:
                    cam, i = views[role]
                    im = Image.open(crops_dir / "unsorted" / cams[cam]["shoes"][i]["crop"]).convert("RGB")
                    im.thumbnail((cell - 8, cell - 8))
                    sheet.paste(im, (label_w + c * cell + (cell - im.width) // 2, y + (cell - im.height) // 2))
        sheet.save(out / f"contact_sheet_{start // 20 + 1}.jpg", quality=85)

    counts = np.bincount([len(v) for v in groups.values()], minlength=5)
    print(f"{len(groups)} shoes -> {out}/   views per shoe: " +
          ", ".join(f"{n} views: {counts[n]}" for n in range(1, len(counts)) if counts[n]))
    print(f"Check: {out}/contact_sheet_*.jpg (one row per shoe), and overview_<camera>.jpg "
          f"(same number on the same shoe in every camera; '?' = not grouped, crop in {lost.name}/).")
    return groups


def pick_points(crops_dir, camera, ref=None):
    """Window for clicking the same spots in a camera and the straight-down
    camera, once per rig set-up. Click a spot on the LEFT photo, then the same
    spot on the RIGHT photo; repeat. Best spots touch the glass: the tip of a
    toe or the back of a heel, which both cameras see. u = undo, s = save,
    q = quit without saving."""
    crops_dir = Path(crops_dir)
    det = json.loads((crops_dir / "detections.json").read_text())
    paths = {camera_of(n): d["path"] for n, d in det.items()}
    ref = ref or next(c for c in paths if CAMERA_ROLES.get(c) == "top")
    if camera not in paths:
        raise ShoeError(f"No photo from camera '{camera}' in {crops_dir}/detections.json")
    A, B = imread(paths[camera]), imread(paths[ref])
    fa, fb = 950 / A.shape[1], 950 / B.shape[1]
    a = cv2.resize(A, None, fx=fa, fy=fa, interpolation=cv2.INTER_AREA)
    b = cv2.resize(B, None, fx=fb, fy=fb, interpolation=cv2.INTER_AREA)
    h = max(a.shape[0], b.shape[0])
    base = np.zeros((h + 40, 1900, 3), np.uint8)
    base[:a.shape[0], :950], base[:b.shape[0], 950:] = a, b
    pts_file = crops_dir / f"points_{camera}.json"
    pts = json.loads(pts_file.read_text()) if pts_file.exists() else []
    pending = []

    def draw():
        img = base.copy()
        for k, (u, v, U, V) in enumerate(pts, 1):
            for x, y in ((u * fa, v * fa), (U * fb + 950, V * fb)):
                cv2.circle(img, (int(x), int(y)), 6, (0, 0, 255), -1)
                cv2.putText(img, str(k), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 255, 255), 2)
        if pending:
            cv2.circle(img, (int(pending[0] * fa), int(pending[1] * fa)), 8, (0, 255, 0), 2)
        msg = (f"{len(pts)} pairs. " + ("Now click the SAME spot on the right photo."
               if pending else "Click a spot on the left photo.") +
               f"  u=undo  s=save  q=quit   (aim for {TPS_MIN_POINTS}+ spread out)")
        cv2.putText(img, msg, (10, h + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imshow(win, img)

    def click(event, x, y, *_):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if not pending and x < 950 and y < a.shape[0]:
            pending[:] = [x / fa, y / fa]
        elif pending and x >= 950 and y < b.shape[0]:
            pts.append([round(pending[0], 1), round(pending[1], 1),
                        round((x - 950) / fb, 1), round(y / fb, 1)])
            pending.clear()
        draw()

    win = f"pick-points: {camera} (left) -> {ref} (right)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, click)
    draw()
    while True:
        k = cv2.waitKey(50) & 0xFF
        if k == ord("u"):
            if pending:
                pending.clear()
            elif pts:
                pts.pop()
            draw()
        elif k == ord("s"):
            pts_file.write_text(json.dumps(pts, indent=1))
            print(f"Saved {len(pts)} point pairs -> {pts_file}")
            break
        elif k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            print("Closed without saving.")
            break
    cv2.destroyAllWindows()


# ================================= CLI =======================================
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="raw frames -> per-shoe cut-outs")
    p.add_argument("--raw", required=True)
    p.add_argument("--empty", help="frames of the empty table (strongly recommended)")
    p.add_argument("--calibration", required=True)
    p.add_argument("--out", required=True)

    p = sub.add_parser("calibrate-lens", help="lens model from checkerboard photos")
    p.add_argument("--camera", required=True, choices=CAMERAS)
    p.add_argument("--images", required=True)
    p.add_argument("--board", default="9x6", help="inner corners, columns x rows")
    p.add_argument("--square-mm", type=float, default=25.0)
    p.add_argument("--calibration", required=True)

    p = sub.add_parser("register", help="tie a camera to table millimetres")
    p.add_argument("--camera", required=True, choices=CAMERAS)
    p.add_argument("--points", required=True, help="JSON file: [[u, v, X_mm, Y_mm], ...]")
    p.add_argument("--calibration", required=True)
    p.add_argument("--table-mm", type=float, nargs=2, metavar=("W", "H"))
    p.add_argument("--px-per-mm", type=float)

    p = sub.add_parser("export-catalogue", help="scan of known shoes -> catalogue folders")
    p.add_argument("--scan", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--labels", help='JSON {"slot_01": "Brand/Model", ...} (default: scan/truth.json)')

    p = sub.add_parser("detect-shoes",
                       help="crop shoes out of ordinary photos (no calibration needed)")
    p.add_argument("--images", required=True, nargs="+", help="photo files or folders")
    p.add_argument("--out", required=True)

    p = sub.add_parser("group-shoes",
                       help="put the crops of each physical shoe from all cameras together")
    p.add_argument("--crops", required=True, help="output folder of detect-shoes")

    p = sub.add_parser("pick-points",
                       help="click matching spots once so a bottom camera can be grouped")
    p.add_argument("--crops", required=True, help="output folder of detect-shoes")
    p.add_argument("--camera", required=True, help="e.g. cam0")
    p.add_argument("--ref", help="straight-down camera (default: the 'top' one)")

    p = sub.add_parser("make-demo", help="write a fake rig and frames")
    p.add_argument("--out", default="rig_demo")
    sub.add_parser("selftest")
    a = ap.parse_args()

    if a.cmd == "selftest":
        sys.exit(selftest())
    if a.cmd == "detect-shoes":
        detect_shoes(a.images, a.out)
    elif a.cmd == "group-shoes":
        group_shoes(a.crops)
    elif a.cmd == "pick-points":
        pick_points(a.crops, a.camera, a.ref)
    elif a.cmd == "make-demo":
        make_demo(a.out)
    elif a.cmd == "export-catalogue":
        export_catalogue(a.scan, a.out, a.labels)
    elif a.cmd == "run":
        process(a.raw, a.empty, a.calibration, a.out)
    elif a.cmd == "calibrate-lens":
        cols, rows = (int(x) for x in a.board.lower().split("x"))
        calibrate_lens(a.calibration, a.camera, a.images, (cols, rows), a.square_mm)
    else:
        register(a.calibration, a.camera, json.loads(Path(a.points).read_text()),
                 a.table_mm, a.px_per_mm)


if __name__ == "__main__":
    try:
        main()
    except ShoeError as e:   # a problem you can fix: say what, without a traceback
        sys.exit(str(e))
