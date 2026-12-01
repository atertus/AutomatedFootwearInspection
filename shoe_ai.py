#!/usr/bin/env python3
"""
shoe_ai.py - AI step for the footwear scanning table.

One pretrained image+text model (CLIP) looks at every shoe cut-out produced by
preprocessing, and small parts read its output:
  1. Brand           compares the shoe with text labels ("a photo of a Nike
                     shoe"); needs only a list of brand names, no photos
  2. Size            estimate from measured sole length (mm)
  3. Condition       small classifier on embeddings (only once you have labels)
  4. Pairing + L/R   mirror-similarity matching across the whole table

Expected input (one folder per scan, one sub-folder per shoe; written by
shoe_preprocess.py):
  scan_0001/
    slot_01/
      top.png  angled_a.png  angled_b.png  bottom.png   (cut-outs, background
                                                          black or transparent)
      meta.json        {"length_mm": 291.5, "width_mm": 104.0}   (optional)
    slot_02/ ...

Brand list (optional): a text file with one brand per line. Without it the
built-in DEFAULT_BRANDS list is used.

Usage:
  python shoe_ai.py scan --images capture_0002/ --out scan_0002/
        (everything in one go: find shoes, group views, guess brand and
         condition; writes report.csv and report_*.jpg)
  python shoe_ai.py run --scan scan_0001/ --out results.json
  python shoe_ai.py run --scan scan_0001/ --brands brands.txt --out results.json
  python shoe_ai.py train-condition --images condition_photos/ --out condition.npz
                                      (condition_photos/1_like_new/*.jpg ...)
  python shoe_ai.py run ... --condition condition.npz
  python shoe_ai.py test-condition --images rig_graded/ --condition condition.npz
                                      (score it on scanned shoes you graded)
  python shoe_ai.py train-brand --images rig_crops/ --out brand.npz
                                      (learn brand from crops sorted by brand)
  python shoe_ai.py run ... --brand-model brand.npz
  python shoe_ai.py test-brand --images photos/     (photos/Nike/*.jpg ...;
                                      scores brand recognition on plain photos)
  python shoe_ai.py import-corrections scan_0002/report.csv
                                      (keep the correct_brand / correct_condition
                                       you typed as training data)
  python shoe_ai.py train-condition --labels rig_condition.csv --out condition_try.npz
  python shoe_ai.py import-zappos --zip ut-zap50k-images.zip
                                      (optional extra brand photos; non-commercial)
  python shoe_ai.py make-demo         (fake shoes with printed brand names)
  python shoe_ai.py selftest          (synthetic data, no GPU or downloads)

Optional exact-model matching against reference images (the older approach):
  python shoe_ai.py build-catalogue --images catalogue/ --out catalogue.npz
  python shoe_ai.py run --scan scan_0001/ --catalogue catalogue.npz

Requires: numpy, pillow. For real use also: torch + transformers (CLIP weights
download on first run). Optional: networkx (optimal pairing), scikit-learn
(train-condition).
"""
import argparse
import csv
import json
import math
import sys
import tempfile
from pathlib import Path

from shoe_errors import ShoeError

import numpy as np
from PIL import Image, ImageDraw, ImageFont

VIEWS = ["top", "angled_a", "angled_b", "bottom"]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".jfif", ".bmp", ".webp"}

# ---- settings to calibrate on real shoes -----------------------------------
SOLE_OFFSET_MM = 30.0     # outsole length minus foot length; varies by shoe type
MAX_PAIR_LEN_DIFF_MM = 6  # two shoes of one pair should measure within this
PAIR_MAX_COST = 0.35      # reject pairings worse than this (0 = identical mirror)
REVIEW_CONFIDENCE = 0.5   # below this, brand/model is flagged for a human
BOTTOM_VIEW_MIRRORED = True  # True if the sole image is as seen from below

# ViT-B/16 sees finer detail than ViT-B/32 (same size on disk, about 4x the
# compute): B/32 missed white-on-white logos on worn shoes, B/16 reads them.
CLIP_NAME = "openai/clip-vit-base-patch16"
BRAND_ROTATIONS = 4       # each view is tried at 0/90/180/270 degrees for brand
# With both a trained brand model and text labels available, each view's brand
# probabilities are this much the trained model and the rest text labels.
# On 26 labelled rig shoes (held out by shoe): 0.5 -> 54% of shoes right,
# trained only 35%, text labels only 23%. Re-check as labelled scans grow.
BRAND_MIX = 0.5
# How views of one shoe are combined. Each view's probabilities are multiplied
# in with this weight, so views that agree push the confidence up and views
# that disagree pull it down. 1 = treat views as fully independent evidence
# (overconfident: views of one shoe share lighting, dirt and angle); lower
# values grow confidence more slowly. 0.6 is a cautious middle; tune it once
# there are labelled rig scans to check against.
VIEW_WEIGHT = 0.6

# What the inspector looks for. Each check compares a photo with two
# descriptions, the problem and its absence; edit or add freely.
DEFECT_CHECKS = {
    "dirt":      ("a photo of a dirty, stained, grimy shoe", "a photo of a clean shoe"),
    "creasing":  ("a photo of a heavily creased, wrinkled shoe", "a photo of a smooth, uncreased shoe"),
    "scuffs":    ("a photo of a scuffed, scratched shoe", "a photo of an unmarked shoe"),
    "sole wear": ("a photo of a worn-down shoe sole with smooth, flattened tread",
                  "a photo of a shoe sole with deep, sharp tread"),
    "yellowing": ("a photo of a yellowed, discoloured shoe", "a photo of a shoe with bright, even colour"),
    "possible tears": ("a photo of a torn shoe with holes or ripped fabric", "a photo of an intact shoe"),
}
# checks limited to some views; others use all. Tears: mesh and soles seen
# through the glass look like holes, so only the top and side views count.
DEFECT_VIEWS = {"sole wear": ["bottom"], "possible tears": ["top", "angled_a", "angled_b"]}
# how much each finding counts towards the judgement
DEFECT_WEIGHT = {"dirt": 1.0, "creasing": 1.0, "scuffs": 0.5, "sole wear": 1.0,
                 "yellowing": 0.5, "possible tears": 0.5}   # tears: unreliable, reported only
# A finding is judged against the typical rig shoe (rig lighting makes every
# shoe look a bit yellow and dirty): how many spreads above average it is.
DEFECT_SOME, DEFECT_HEAVY = 0.5, 1.2
DEFAULT_BRANDS = ["Nike", "Adidas", "Puma", "New Balance", "Asics", "Reebok",
                  "Converse", "Vans", "Under Armour", "Skechers", "Hoka",
                  "Brooks", "Saucony", "Salomon", "Timberland", "Dr. Martens",
                  "Fila", "Jordan", "On Running", "Crocs"]
# every brand is described with each of these; the results are averaged
BRAND_PROMPTS = ["a photo of a {} shoe", "a {} sneaker", "a pair of {} sneakers",
                 "the sole of a {} shoe", "a shoe with the {} logo",
                 "a shoe with the word {} on it",
                 # the shoes arriving for recycling are used, so say so
                 "a worn {} shoe", "a dirty used {} sneaker", "old {} shoes"]
# -----------------------------------------------------------------------------


# ============================ image helpers ==================================
def rgb_on_black(img):
    """Return an RGB image; transparent pixels become black."""
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
        return Image.alpha_composite(bg, img).convert("RGB")
    return img.convert("RGB")


def shoe_mask(rgb):
    """Boolean mask of non-background pixels (background is near black)."""
    return np.asarray(rgb).max(axis=-1) > 12


def pad_square(rgb):
    w, h = rgb.size
    s = max(w, h)
    out = Image.new("RGB", (s, s))
    out.paste(rgb, ((s - w) // 2, (s - h) // 2))
    return out


def canonicalise(rgb):
    """Rotate a top or bottom cut-out so the shoe is vertical with the toe up,
    then crop to the shoe. Makes left/right mirroring a plain horizontal flip."""
    m = shoe_mask(rgb)
    ys, xs = np.nonzero(m)
    if len(xs) < 50:
        return rgb
    pts = np.stack([xs - xs.mean(), ys - ys.mean()])
    vals, vecs = np.linalg.eigh(np.cov(pts))
    vx, vy = vecs[:, np.argmax(vals)]
    deg = math.degrees(math.atan2(vx, vy))
    best, best_ratio = None, -1
    for d in (deg, -deg):  # try both signs, keep the more upright result
        r = rgb.rotate(d, expand=True, resample=Image.BILINEAR)
        ys2, xs2 = np.nonzero(shoe_mask(r))
        if len(xs2) == 0:
            continue
        box = (xs2.min(), ys2.min(), xs2.max() + 1, ys2.max() + 1)
        ratio = (box[3] - box[1]) / max(1, box[2] - box[0])
        if ratio > best_ratio:
            best, best_ratio = r.crop(box), ratio
    if best is None:
        return rgb
    m = shoe_mask(best)
    third = max(1, m.shape[0] // 3)
    if m[-third:].sum() > m[:third].sum():  # forefoot is wider than the heel
        best = best.rotate(180)
    return best


def midfoot_asymmetry(canon_bottom):
    """(right area - left area) / total in the midfoot band of a canonical
    sole image. The arch side has less sole, so the sign hints at left/right."""
    m = shoe_mask(canon_bottom)
    h, w = m.shape
    cols = np.arange(w)

    def centre(r0, r1):  # mean x of the sole between two relative heights
        rows = m[int(r0 * h):max(int(r0 * h) + 1, int(r1 * h))]
        return float((rows * cols).sum()) / max(1, rows.sum())

    toe_x, heel_x = centre(0.05, 0.20), centre(0.80, 0.95)
    left = right = 0
    for y in range(int(0.35 * h), int(0.70 * h)):
        t = (y / h - 0.125) / 0.75          # 0 at the toe band, 1 at the heel band
        cx = toe_x + (heel_x - toe_x) * t    # heel-to-toe centre line at this row
        left += int(m[y, cols < cx].sum())
        right += int(m[y, cols > cx].sum())
    return float(right - left) / max(1, left + right)


# ============================== embedders ====================================
class Embedder:
    """Turns PIL images into L2-normalised vectors.
    backbone 'clip'   = pretrained CLIP ViT-B/16; also embeds text, which is
                        what makes brand-from-text-labels possible.
    backbone 'dinov2' = pretrained DINOv2 ViT-S/14 (images only).
    backbone 'pixels' = tiny pixel grid, only for the self-test."""

    NORM = {"clip": ([0.4815, 0.4578, 0.4082], [0.2686, 0.2613, 0.2758]),
            "dinov2": ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])}

    def __init__(self, backbone="clip", device=None):
        self.backbone = backbone
        if backbone in ("clip", "dinov2"):
            import torch
            self.torch = torch
            self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
            if backbone == "clip":
                from transformers import CLIPModel, CLIPTokenizer
                self.model = CLIPModel.from_pretrained(CLIP_NAME)
                self.tokenizer = CLIPTokenizer.from_pretrained(CLIP_NAME)
            else:
                self.model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")
            self.model.eval().to(self.device)
        elif backbone != "pixels":
            raise ValueError(f"unknown backbone {backbone}")

    @property
    def has_text(self):
        return self.backbone == "clip"

    def _features(self, out):
        """Some transformers versions wrap the features in an output object."""
        return out if self.torch.is_tensor(out) else out.pooler_output

    def text(self, phrases):
        """L2-normalised vectors for text, in the same space as the images."""
        tok = self.tokenizer(phrases, padding=True, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            x = self._features(self.model.get_text_features(**tok)).cpu().numpy()
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)

    def __call__(self, images, batch=16):
        if not images:
            return np.zeros((0, 1), np.float32)
        if self.backbone == "pixels":
            out = []
            for im in images:
                a = np.asarray(pad_square(im).resize((16, 16)), np.float32)
                out.append(a.ravel())
            x = np.stack(out)
            x = x - x.mean(axis=1, keepdims=True)
        else:
            torch = self.torch
            mean, std = (np.array(v, np.float32) for v in self.NORM[self.backbone])
            feats = []
            for i in range(0, len(images), batch):
                arr = np.stack([
                    (np.asarray(pad_square(im).resize((224, 224), Image.BICUBIC),
                                np.float32) / 255.0 - mean) / std
                    for im in images[i:i + batch]])
                t = torch.from_numpy(arr).permute(0, 3, 1, 2).to(self.device)
                with torch.no_grad():
                    if self.backbone == "clip":
                        f = self._features(self.model.get_image_features(pixel_values=t))
                    else:
                        f = self.model(t)
                    feats.append(f.cpu().numpy())
            x = np.concatenate(feats)
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


_EMBEDDERS = {}


def get_embedder(backbone="clip"):
    """The Embedder for a backbone, loaded once and then reused: loading CLIP
    takes a while, so a notebook should call this rather than Embedder()."""
    if backbone not in _EMBEDDERS:
        _EMBEDDERS[backbone] = Embedder(backbone)
    return _EMBEDDERS[backbone]


# ============================== data loading =================================
def load_record(slot_dir):
    """Load one shoe record: its view images and measurements."""
    slot_dir = Path(slot_dir)
    views = {}
    for v in VIEWS:
        for ext in IMAGE_EXTS:
            p = slot_dir / f"{v}{ext}"
            if p.exists():
                views[v] = rgb_on_black(Image.open(p))
                break
    meta = {}
    if (slot_dir / "meta.json").exists():
        meta = json.loads((slot_dir / "meta.json").read_text())
    return {"slot": slot_dir.name, "views": views, "meta": meta}


def load_scan(scan_dir):
    records = [load_record(d) for d in sorted(Path(scan_dir).iterdir()) if d.is_dir()]
    return [r for r in records if r["views"]]


# ================================ tasks ======================================
def build_catalogue(images_dir, out_path, embedder):
    """Embed every reference image. Label = folder path, e.g. 'Nike/Pegasus 40'."""
    images_dir = Path(images_dir)
    paths = sorted(p for p in images_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not paths:
        raise ShoeError(f"No images found under {images_dir}")
    labels = [str(p.parent.relative_to(images_dir)).replace("\\", "/") for p in paths]
    emb = embedder([rgb_on_black(Image.open(p)) for p in paths])
    np.savez(out_path, emb=emb, labels=np.array(labels), backbone=embedder.backbone)
    print(f"Catalogue: {len(paths)} images, {len(set(labels))} models -> {out_path}")


def identify(view_emb, cat_emb, cat_labels, k=5):
    """Each view votes with its k most similar catalogue images."""
    scores = {}
    for q in view_emb:
        sims = cat_emb @ q
        for i in np.argsort(-sims)[:k]:
            scores[cat_labels[i]] = scores.get(cat_labels[i], 0.0) + max(0.0, float(sims[i]))
    total = sum(scores.values()) or 1.0
    ranked = sorted(((s / total, lab) for lab, s in scores.items()), reverse=True)
    conf, label = ranked[0]
    brand, _, model = label.partition("/")
    return {"brand": brand, "model": model or None, "confidence": round(conf, 3),
            "needs_review": conf < REVIEW_CONFIDENCE,
            "top3": [{"label": l, "score": round(s, 3)} for s, l in ranked[:3]]}


def load_brands(path=None):
    if not path:
        return list(DEFAULT_BRANDS)
    lines = [ln.strip() for ln in Path(path).read_text(encoding="utf-8").splitlines()]
    brands = [ln for ln in lines if ln and not ln.startswith("#")]
    if len(brands) < 2:
        raise ShoeError(f"{path} needs at least two brand names, one per line.")
    return brands


def brand_text_embeddings(embedder, brands):
    """One vector per brand: the average of its prompts."""
    rows = []
    for b in brands:
        v = embedder.text([t.format(b) for t in BRAND_PROMPTS]).mean(axis=0)
        rows.append(v / np.linalg.norm(v))
    return np.stack(rows)


def brand_orientations(img):
    """The shoe straightened along its long axis, at all four right angles.
    CLIP learned from upright photos: it reads a logo or printed name on a
    straight shoe but not on one lying diagonally or upside down, and we do
    not know which way up the print is, so all four are tried."""
    # an ordinary photo (background everywhere) has no outline to straighten by
    c = img if shoe_mask(img).mean() > 0.9 else canonicalise(img)
    return [c.rotate(90 * k, expand=True) for k in range(BRAND_ROTATIONS)]


def combine_views(view_probs, labels, view_names=None):
    """One answer from several views of the same shoe. The views' probabilities
    are multiplied (with VIEW_WEIGHT as the power), so three views saying
    'Nike, 0.5' end up surer than any one of them, and a view that disagrees
    lowers the confidence. Also lists what each view said on its own."""
    P = np.clip(np.atleast_2d(view_probs), 1e-6, 1.0)
    log = (VIEW_WEIGHT * np.log(P)).sum(axis=0)
    probs = np.exp(log - log.max())
    probs /= probs.sum()
    order = np.argsort(-probs)
    conf = float(probs[order[0]])
    names = view_names or [f"view_{k + 1}" for k in range(len(P))]
    return {"brand": labels[order[0]], "model": None, "confidence": round(conf, 3),
            "needs_review": conf < REVIEW_CONFIDENCE,
            "top3": [{"label": labels[i], "score": round(float(probs[i]), 3)}
                     for i in order[:3]],
            "views": {n: {"brand": labels[int(p.argmax())], "confidence": round(float(p.max()), 3)}
                      for n, p in zip(names, P)},
            "views_agreeing": int(sum(int(p.argmax()) == order[0] for p in P))}


def identify_brand(emb, text_emb, brands, view_names=None):
    """emb holds BRAND_ROTATIONS vectors per view. Every rotation scores every
    brand label; each view keeps its most decisive rotation; then the views
    are combined."""
    logits = 100.0 * emb @ text_emb.T               # 100 = CLIP's own scaling
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = (probs / probs.sum(axis=1, keepdims=True)).reshape(-1, BRAND_ROTATIONS, len(brands))
    best = probs.max(axis=2).argmax(axis=1)         # per view: the surest rotation
    return combine_views(probs[np.arange(len(probs)), best], brands, view_names)


def labelled_folders(images_dir):
    """Sub-folders of images_dir, one per label. Folders named 'unsorted' or
    starting with '_' (e.g. _skip, _not_a_shoe) are left out."""
    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        raise ShoeError(f"Folder not found: {images_dir}")
    folders = sorted(d for d in images_dir.iterdir() if d.is_dir()
                     and d.name.lower() != "unsorted" and not d.name.startswith("_"))
    if not folders:
        raise ShoeError(f"No label folders found in {images_dir} (expected e.g. {images_dir}/Nike/photo.jpg)")
    # images may sit directly in the label folder, or one level down in a folder
    # per shoe (e.g. Nike/shoe_07/top.jpg, as written by group-shoes)
    return [(d, sorted(q for q in d.rglob("*") if q.suffix.lower() in IMAGE_EXTS
                       and not any(part.startswith("_") for part in q.relative_to(d).parts)))
            for d in folders]


def head_probs(X, head):
    """Class probabilities from a trained head (brand or condition), one row per input."""
    scores = np.atleast_2d(X) @ head["coef"].T + head["intercept"]
    if scores.shape[1] == 1:  # a two-class model stores a single row
        scores = np.hstack([np.zeros_like(scores), scores])
    p = np.exp(scores - scores.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


def load_head(path, embedder):
    if not Path(path).is_file():
        raise ShoeError(f"Model file not found: {path} (create it with train-brand or train-condition first)")
    head = np.load(path, allow_pickle=False)
    if "backbone" in head and str(head["backbone"]) != embedder.backbone:
        raise ShoeError(f"{path} was trained with backbone '{head['backbone']}'; "
                 f"run with --backbone {head['backbone']} or retrain it.")
    return head


def brand_feature(rot_emb):
    """One rotation-independent vector per view: the mean of its four rotations."""
    v = rot_emb.reshape(-1, BRAND_ROTATIONS, rot_emb.shape[-1]).mean(axis=1)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def identify_brand_trained(rot_emb, head, view_names=None):
    """Brand from a trained model; each view is scored, then views are combined."""
    return combine_views(head_probs(brand_feature(rot_emb), head),
                         [str(c) for c in head["classes"]], view_names)


def identify_brand_mixed(rot_emb, text_emb, labels, head, mix=None, view_names=None):
    """Both opinions per view: the trained model (knows only brands it was
    taught) and text labels (know any brand in the list, but guess more).
    labels = the text-label brands, which must include the trained brands."""
    mix = BRAND_MIX if mix is None else mix
    logits = 100.0 * rot_emb @ text_emb.T
    pt = np.exp(logits - logits.max(axis=1, keepdims=True))
    pt = (pt / pt.sum(axis=1, keepdims=True)).reshape(-1, BRAND_ROTATIONS, len(labels))
    pt = pt[np.arange(len(pt)), pt.max(axis=2).argmax(axis=1)]          # surest rotation
    pm = np.zeros_like(pt)
    for k, c in enumerate(head["classes"]):
        pm[:, labels.index(str(c))] = head_probs(brand_feature(rot_emb), head)[:, k]
    return combine_views(mix * pm + (1 - mix) * pt, labels, view_names)


# words Zappos puts after a brand name for its sub-lines ("Nike Kids", "PUMA Sport Fashion")
ZAPPOS_SUBLINES = {"kids", "originals", "running", "golf", "outdoor", "classics", "sport",
                   "action", "work", "one", "by", "y-3"}


def zappos_brand(folder_name, brands):
    """The brands.txt name for a Zappos brand folder, or None.
    'Nike Kids' and 'adidas Originals' count as Nike and Adidas, 'Hoka One One'
    as Hoka. A different brand that only mentions ours ('Onitsuka Tiger by
    Asics', 'Newton Running') does not count."""
    z = folder_name.lower().split()
    for b in brands:
        w = b.lower().split()
        if z[:len(w)] == w and all(t in ZAPPOS_SUBLINES for t in z[len(w):len(w) + 1]):
            return b
    return None


def import_zappos(zip_path, out_dir, brands, per_brand=150, seed=0, types=("Sneakers and Athletic Shoes",)):
    """Copy UT Zappos50K photos of the brands in brands.txt into
    out_dir/<Brand>/, at most per_brand per brand, picked at random across
    the shoe types in types (Zappos's own type names; None = all). Zappos keeps the brand only in its folder names
    (ut-zap50k-images/<Category>/<Type>/<Brand>/<id>.jpg), so it is read from
    there. Also writes out_dir/_zappos_brands.txt, every brand in the set, for
    widening the text-label list.

    The dataset is for academic, non-commercial use only. Its photos are of
    new shoes from one side angle, about 136 x 102 pixels: they add examples
    of a brand's overall look, not of worn shoes or small logos."""
    import io, random, zipfile
    out_dir = Path(out_dir)
    z = zipfile.ZipFile(zip_path)
    by_brand, all_names = {}, set()
    for name in z.namelist():
        parts = name.split("/")
        if len(parts) < 5 or Path(name).suffix.lower() not in IMAGE_EXTS:
            continue
        all_names.add(parts[3])
        if types and parts[2] not in types:
            continue
        b = zappos_brand(parts[3], brands)
        if b:
            by_brand.setdefault(b, []).append(name)
    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*/zappos__*.jpg"):   # an earlier import's photos
        old.unlink()
    for b in brands:
        names = sorted(by_brand.get(b, []))
        if not names:
            print(f"  {b:16s} none in Zappos50K" + (" of these types" if types else ""))
            continue
        pick = rng.sample(names, min(per_brand, len(names)))
        d = out_dir / b
        d.mkdir(exist_ok=True)
        for name in pick:
            # our own file name (category, type, id), never a path from the archive
            parts = name.split("/")
            stem = "_".join(x.replace(" ", "-") for x in (parts[1], parts[2], Path(parts[-1]).stem))
            stem = "".join(ch for ch in stem if ch.isalnum() or ch in "-_.")
            Image.open(io.BytesIO(z.read(name))).convert("RGB").save(
                d / f"zappos__{stem}.jpg", quality=95)
        print(f"  {b:16s} {len(pick):4d} of {len(names)} photos")
    names = sorted({n for n in all_names if not n.lower().endswith(" kids")}, key=str.lower)
    (out_dir / "_zappos_brands.txt").write_text(
        "# Every brand folder in UT Zappos50K (kids' lines left out)\n" + "\n".join(names) + "\n",
        encoding="utf-8")
    print(f"-> {out_dir} (all {len(names)} brand names: {out_dir / '_zappos_brands.txt'})")


def brand_features_cached(paths, embedder, cache_path):
    """brand_feature for each photo, remembered in cache_path so a large extra
    set (thousands of catalogue photos) only goes through the model once."""
    cache_path = Path(cache_path)
    known = {}
    if cache_path.is_file():
        c = np.load(cache_path, allow_pickle=False)
        if str(c["backbone"]) == embedder.backbone:
            known = dict(zip([str(k) for k in c["paths"]], c["feats"]))
    keys = [str(Path(q).resolve()) for q in paths]
    todo = [(q, k) for q, k in zip(paths, keys) if k not in known]
    for i, (q, k) in enumerate(todo):
        rot = embedder(brand_orientations(rgb_on_black(Image.open(q))))
        known[k] = brand_feature(rot)[0]
        if (i + 1) % 200 == 0 or i + 1 == len(todo):
            print(f"  embedded {i + 1}/{len(todo)} new photos")
            np.savez(cache_path, paths=np.array(list(known)), feats=np.stack(list(known.values())),
                     backbone=embedder.backbone)
    return np.stack([known[k] for k in keys])


def load_extra(extra_dir, embedder):
    """Features and labels for an extra training folder (one sub-folder per brand)."""
    paths, y = [], []
    for d, ps in labelled_folders(extra_dir):
        paths += ps
        y += [d.name] * len(ps)
    X = brand_features_cached(paths, embedder, Path(extra_dir) / f"_features_{embedder.backbone}.npz")
    return X, np.array(y)


def extra_weights(n_main, n_extra, extra_weight):
    """Per-photo weights: all extra photos together count extra_weight times
    as much as all main (rig) photos, however many there are."""
    return np.concatenate([np.ones(n_main), np.full(n_extra, extra_weight * n_main / max(1, n_extra))])


def train_brand(images_dir, out_path, embedder, brands=None, extra=None, extra_weight=1.0):
    """Learn brand from photos sorted into one folder per brand (rig crops work
    best). Prints accuracy on photos held out of training, next to the
    text-label approach on the same photos, then trains on everything.

    Crops of the same physical shoe from different cameras look alike, so if
    one lands in training and another in testing the score comes out too
    high. Keep a shoe's views together, either as a folder per shoe
    (Nike/shoe_07/*.jpg, which group-shoes writes) or by naming files
    <shoe id>__<anything>.jpg; all views of a shoe then stay on one side.

    extra: another folder of brand-sorted photos (e.g. Zappos50K from
    import-zappos), used for training only and never for the held-out score,
    so the score still says how well rig shoes are recognised. All extra
    photos together weigh extra_weight times the rig photos."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    X, y, groups, zero_shot = [], [], [], []
    text_emb = brand_text_embeddings(embedder, brands) if embedder.has_text and brands else None
    known = {b.lower() for b in brands or []}
    for d, paths in labelled_folders(images_dir):
        for q in paths:
            rot = embedder(brand_orientations(rgb_on_black(Image.open(q))))
            X.append(brand_feature(rot)[0])
            y.append(d.name)
            if q.parent != d:            # Brand/shoe_07/top.jpg: the shoe folder is the id
                groups.append(str(q.parent))
            elif "__" in q.stem:         # Brand/shoe07__gige1.jpg
                groups.append(q.stem.split("__")[0])
            else:
                groups.append(str(q))
            if text_emb is not None:
                zero_shot.append(identify_brand(rot, text_emb, brands)["brand"])
    X, y, groups = np.stack(X), np.array(y), np.array(groups)
    names, counts = np.unique(y, return_counts=True)
    if len(names) < 2:
        raise ShoeError("Need photos for at least two brands.")
    Xe = ye = None
    if extra:
        print(f"Extra training photos from {extra} ...")
        Xe, ye = load_extra(extra, embedder)
        en, ec = np.unique(ye, return_counts=True)
        print(f"  {len(ye)} extra photos, {len(en)} brands, together weighing {extra_weight:g}x the rig photos: "
              + ", ".join(f"{n} {c}" for n, c in zip(en, ec)))
    print(f"{len(y)} photos, {len(names)} brands: " +
          ", ".join(f"{n} {c}" for n, c in zip(names, counts)))
    clf = LogisticRegression(max_iter=5000, C=10.0, class_weight="balanced")

    # held-out test: only brands with enough photos to split
    held_out = None
    n_shoes = {n: len(set(groups[y == n])) for n in names}
    ok = np.array([n_shoes[v] >= 2 for v in y])
    thin = [n for n in names if n_shoes[n] < 2]
    if thin:
        print("Too few shoes to test (still trained): " + ", ".join(thin))
    folds = min(5, min(n_shoes[n] for n in names if n_shoes[n] >= 2)) if ok.any() else 0
    if folds >= 2 and len(set(y[ok])) >= 2:
        cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=0)
        Xo, yo, go = X[ok], y[ok], groups[ok]
        pred = np.empty(len(yo), dtype=object)
        for tr, te in cv.split(Xo, yo, go):
            Xt, ytr, sw = Xo[tr], yo[tr], None
            if Xe is not None:
                sw = extra_weights(len(tr), len(Xe), extra_weight)
                Xt, ytr = np.vstack([Xt, Xe]), np.concatenate([ytr, ye])
            pred[te] = clf.fit(Xt, ytr, sample_weight=sw).predict(Xo[te])
        yt = yo
        zs = np.array(zero_shot)[ok] if zero_shot else None
        print(f"\nAccuracy on photos held out of training ({folds} folds):")
        print(f"  {'brand':16s} {'trained':>9s}" + (f" {'text labels':>12s}" if zs is not None else ""))
        for n in sorted(set(yt)):
            m = yt == n
            line = f"  {n:16s} {(pred[m] == n).sum():>4d}/{m.sum():<4d}"
            if zs is not None:
                line += f" {(zs[m] == n).sum():>6d}/{m.sum():<4d}" + \
                        ("" if n.lower() in known else " (not in brand list)")
            print(line)
        held_out = {"trained": round(float((pred == yt).mean()), 3), "photos": int(len(yt)),
                    "text_labels": round(float((zs == yt).mean()), 3) if zs is not None else None}
        line = f"  {'ALL':16s} {(pred == yt).mean():>8.0%} "
        if zs is not None:
            line += f" {(zs == yt).mean():>10.0%}"
        print(line)
        if len(set(groups)) == len(groups):
            print("  (No shoe ids in file names, so crops of one shoe from several cameras may"
                  " sit on both sides; the trained score can be optimistic.)")
    else:
        print("Not enough photos per brand to measure accuracy (need 2+ shoes in at least two brands).")
    if Xe is not None:
        clf.fit(np.vstack([X, Xe]), np.concatenate([y, ye]),
                sample_weight=extra_weights(len(y), len(ye), extra_weight))
    else:
        clf.fit(X, y)
    np.savez(out_path, coef=clf.coef_, intercept=clf.intercept_,
             classes=clf.classes_.astype(str), backbone=embedder.backbone)
    print(f"Brand model trained on {len(y)} rig photos"
          + (f" + {len(ye)} extra" if Xe is not None else "") + f" -> {out_path}")
    return {"model": str(out_path), "photos": int(len(y)), "extra_photos": int(len(ye)) if Xe is not None else 0,
            "brands": {str(n): int(c) for n, c in zip(names, counts)}, "held_out": held_out}


def test_brand(images_dir, embedder, brands, head=None):
    """Score brand recognition on photos sorted by their true brand:
    images_dir/Nike/*.jpg, images_dir/Adidas/*.jpg ... The folder name is only
    used to mark the answers; the model never sees it. With head (a trained
    brand model) that model is scored instead of the text labels; only test
    it on photos it was NOT trained on."""
    folders = labelled_folders(images_dir)
    if head is not None:
        brands = [str(c) for c in head["classes"]]
        print("Scoring the trained brand model.")
    known = {b.lower(): b for b in brands}
    for d, _ in folders:
        if d.name.lower() not in known:
            print(f"Note: '{d.name}' is not a brand the model knows, so its photos cannot be right.")
    text_emb = brand_text_embeddings(embedder, brands) if head is None else None
    total = right = 0
    for d, paths in folders:
        ok = 0
        for q in paths:
            rot = embedder(brand_orientations(rgb_on_black(Image.open(q))))
            res = (identify_brand(rot, text_emb, brands) if head is None
                   else identify_brand_trained(rot, head))
            hit = res["brand"].lower() == d.name.lower()
            ok += hit
            print(f"  {'ok   ' if hit else 'WRONG'} {d.name}/{q.name}: {res['brand']} "
                  f"({res['confidence']:.2f})" + ("" if hit else
                  "  next: " + ", ".join(t["label"] for t in res["top3"][1:])))
        print(f"{d.name}: {ok}/{len(paths)}")
        total, right = total + len(paths), right + ok
    print(f"Brand correct: {right}/{total}" + (f" ({right / total:.0%})" if total else ""))
    return right, total


def estimate_size(length_mm):
    """Rough size from sole length. Calibrate SOLE_OFFSET_MM on real shoes."""
    if not length_mm:
        return None
    foot_mm = length_mm - SOLE_OFFSET_MM
    half = lambda x: round(x * 2) / 2
    return {"foot_length_mm": round(foot_mm, 1),
            "us_men": half(3 * foot_mm / 25.4 - 22),
            "us_women": half(3 * foot_mm / 25.4 - 21),
            "eu": half(1.5 * (foot_mm / 10 + 1.5)),
            "note": "estimate from sole length"}


def defect_text(embedder):
    return {k: embedder.text(list(v)) for k, v in DEFECT_CHECKS.items()}


def defect_scores(view_names, view_embs, texts):
    """{defect: (score 0-1, view where it shows most)} for one shoe."""
    out = {}
    for k, T in texts.items():
        allowed = DEFECT_VIEWS.get(k)
        best = (None, None)
        for name, e in zip(view_names, view_embs):
            if allowed and name not in allowed:
                continue
            lg = 100.0 * e @ T.T
            p = float(np.exp(lg[0] - np.logaddexp(lg[0], lg[1])))
            if best[0] is None or p > best[0]:
                best = (p, name)
        if best[0] is not None:
            out[k] = best
    return out


def inspect_shoe(scores, stats, grade_res):
    """Turn defect scores into findings, a judgement on the grade, and a reason.
    stats: {defect: (mean, spread)} of rig shoes, so 'heavy dirt' means dirtier
    than a typical rig shoe, not dirtier than a studio photo."""
    findings = []
    for k, (p, view) in scores.items():
        mean, sd = stats.get(k, (p, 1.0))
        z = (p - mean) / max(sd, 0.03)
        level = "heavy" if z >= DEFECT_HEAVY else "noticeable" if z >= DEFECT_SOME else None
        if level:
            findings.append({"defect": k, "level": level, "view": view, "score": round(p, 3),
                             "above_typical": round(z, 2)})
    findings.sort(key=lambda f: -DEFECT_WEIGHT.get(f["defect"], 1.0) * f["above_typical"])
    out = {"findings": findings, "model_grade": None, "grade": None, "reason": ""}
    if not grade_res:
        out["reason"] = describe_findings(findings)
        return out
    classes = grade_res["classes"]
    i = classes.index(grade_res["grade"])
    heavy = [f for f in findings if f["level"] == "heavy" and DEFECT_WEIGHT.get(f["defect"], 1) >= 1]
    note = ""
    # judgement: several clear marks pull the grade down, no marks pull it up
    if len(heavy) >= 2 and i < len(classes) - 1:
        i += 1
        note = "lowered one grade: several heavy marks"
    elif not findings and i >= 2:
        i -= 1
        note = "raised one grade: no marks stand out"
    out.update(model_grade=grade_res["grade"], grade=classes[i],
               reason=describe_findings(findings) + (f" ({note})" if note else ""))
    return out


def describe_findings(findings):
    if not findings:
        return "no marks stand out compared with typical scanned shoes"
    view = {"top": "from above", "angled_a": "side", "angled_b": "side", "bottom": "sole"}
    parts = [f"{f['level']} {f['defect']} ({view.get(f['view'], f['view'])})" for f in findings[:3]]
    return ", ".join(parts)


def predict_condition(mean_emb, head, domain_mean=None):
    """Grade from a shoe's embedding. Models trained with centring (they store
    'center') compare shoes after removing the average look of their photo
    source: the training photos' average for training, and domain_mean (the
    average of rig shoes) here. Without that, the rig's dim, glassy, cluttered
    look by itself reads as 'worn' and nearly every shoe gets that grade."""
    x = np.asarray(mean_emb, np.float64)
    if "center" in head:
        x = x - (head["center"] if domain_mean is None else domain_mean)
    p = head_probs(x, head)[0]
    i = int(np.argmax(p))
    return {"grade": str(head["classes"][i]), "confidence": round(float(p[i]), 3),
            "classes": [str(c) for c in head["classes"]]}


def pair_shoes(desc, desc_flip, lengths, max_cost=None):
    """Match shoes into pairs. A left shoe looks like the mirror image of its
    right shoe, so cost = 1 - similarity(shoe i, mirrored shoe j)."""
    max_cost = PAIR_MAX_COST if max_cost is None else max_cost
    n = len(desc)
    mirrored = desc @ desc_flip.T
    direct = desc @ desc.T
    edges = []
    for i in range(n):
        for j in range(i + 1, n):
            if lengths[i] and lengths[j] and abs(lengths[i] - lengths[j]) > MAX_PAIR_LEN_DIFF_MM:
                continue
            sim = 0.5 * (mirrored[i, j] + mirrored[j, i])
            cost = 1.0 - sim
            if direct[i, j] > sim:  # looks like two same-foot shoes, not a pair
                cost += 0.1
            if cost <= max_cost:
                edges.append((float(cost), i, j))
    try:  # optimal matching if networkx is installed
        import networkx as nx
        g = nx.Graph()
        g.add_weighted_edges_from((i, j, max_cost + 1e-6 - c) for c, i, j in edges)
        match = nx.max_weight_matching(g)
        costs = {(min(i, j), max(i, j)): c for c, i, j in edges}
        return sorted((min(i, j), max(i, j), costs[(min(i, j), max(i, j))]) for i, j in match)
    except ImportError:  # otherwise greedy: cheapest pair first
        used, pairs = set(), []
        for c, i, j in sorted(edges):
            if i not in used and j not in used:
                used.update((i, j))
                pairs.append((i, j, c))
        return sorted(pairs)


def run_scan(scan_dir, catalogue_path, embedder, condition_path=None, max_cost=None,
             brands=None, brand_model=None, domain_mean=None, embeddings_out=None,
             defect_stats=None, defect_scores_out=None):
    """Brand comes from, in order of preference: a catalogue (brand + exact
    model), a trained brand model, or text labels (needs the clip backbone)."""
    records = load_scan(scan_dir)
    if not records:
        raise ShoeError(f"No shoe records found in {scan_dir}")
    if catalogue_path:
        cat = np.load(catalogue_path, allow_pickle=False)
        if str(cat["backbone"]) != embedder.backbone:
            raise ShoeError(f"Catalogue was built with backbone '{cat['backbone']}'; rebuild it "
                     f"or run with --backbone {cat['backbone']}.")
    elif brand_model:
        brand_head = load_head(brand_model, embedder)
        if embedder.has_text:   # use text labels too, for the brands it was not taught
            brands = list(dict.fromkeys(list(brands or DEFAULT_BRANDS) +
                                        [str(c) for c in brand_head["classes"]]))
            text_emb = brand_text_embeddings(embedder, brands)
    elif embedder.has_text:
        brands = brands or list(DEFAULT_BRANDS)
        text_emb = brand_text_embeddings(embedder, brands)
    else:
        raise ShoeError(f"Backbone '{embedder.backbone}' cannot read text labels; "
                 "use --backbone clip or give a --catalogue.")
    head = load_head(condition_path, embedder) if condition_path else None

    # crops from detect-shoes / group-shoes still have background around the
    # shoe, so outlines (pairing, left/right) cannot be measured from them
    cutouts = all(r["meta"].get("cutout", True) for r in records)
    if not cutouts:
        print("Note: these are crops with background, not cut-outs: brand and condition only, "
              "no pairing, left/right or size.")
    results, desc, desc_flip, lengths, asym, cond_embs, view_embs = [], [], [], [], [], [], []
    for r in records:
        names = list(r["views"])
        emb = embedder([r["views"][v] for v in names])
        if catalogue_path:
            res = {"slot": r["slot"], **identify(emb, cat["emb"], cat["labels"])}
        else:
            rot = embedder([o for v in names for o in brand_orientations(r["views"][v])])
            if brand_model and embedder.has_text:
                b = identify_brand_mixed(rot, text_emb, brands, brand_head, view_names=names)
            elif brand_model:
                b = identify_brand_trained(rot, brand_head, names)
            else:
                b = identify_brand(rot, text_emb, brands, names)
            res = {"slot": r["slot"], **b}
        length = r["meta"].get("length_mm")
        res["length_mm"], res["width_mm"] = length, r["meta"].get("width_mm")
        res["size"] = estimate_size(length)
        res["condition"] = None                 # graded below, once every shoe is embedded
        cond_embs.append(emb.mean(axis=0))
        view_embs.append((names, emb))
        res["pair_id"], res["side"] = None, None
        if not cutouts:
            results.append(res)
            continue

        # pairing descriptor: canonical top + bottom views, and their mirrors
        canon = [canonicalise(r["views"][v]) for v in ("top", "bottom") if v in r["views"]]
        canon = canon or [canonicalise(r["views"][names[0]])]
        d = embedder(canon).ravel()
        f = embedder([c.transpose(Image.FLIP_LEFT_RIGHT) for c in canon]).ravel()
        desc.append(d / np.linalg.norm(d))
        desc_flip.append(f / np.linalg.norm(f))
        lengths.append(length)
        asym.append(midfoot_asymmetry(canonicalise(r["views"]["bottom"]))
                    if "bottom" in r["views"] else None)
        results.append(res)

    if head is not None:
        # average look of rig shoes: from earlier scans if given, else this scan
        dm = np.mean(cond_embs, axis=0) if domain_mean is None else domain_mean
        for res, e in zip(results, cond_embs):
            res["condition"] = predict_condition(e, head, dm)
    if embedder.has_text and view_embs:
        # inspection: look for marks, compare with the typical rig shoe, judge
        texts = defect_text(embedder)
        scores = [defect_scores(n, e, texts) for n, e in view_embs]
        stats = defect_stats or {
            k: (float(np.mean(v)), float(np.std(v))) for k in DEFECT_CHECKS
            for v in [[sc[k][0] for sc in scores if k in sc]] if v}
        for res, sc in zip(results, scores):
            res["inspection"] = insp = inspect_shoe(sc, stats, res["condition"])
            if insp["grade"]:
                res["condition"] = {**res["condition"], "grade": insp["grade"]}
        if defect_scores_out is not None:
            defect_scores_out.extend(scores)
    if embeddings_out is not None:
        embeddings_out.extend(cond_embs)
    if not cutouts:
        return results
    width = max(len(d) for d in desc)  # shoes missing a view get zero-padded
    pad = lambda rows: np.stack([np.pad(x, (0, width - len(x))) for x in rows])
    for pid, (i, j, cost) in enumerate(pair_shoes(pad(desc), pad(desc_flip), lengths, max_cost), 1):
        for k in (i, j):
            results[k]["pair_id"] = pid
            results[k]["pair_cost"] = round(cost, 3)
        if asym[i] is not None and asym[j] is not None and asym[i] != asym[j]:
            # seen from below, a left shoe has its arch on the image's left
            left_first = (asym[i] > asym[j]) == BOTTOM_VIEW_MIRRORED
            results[i]["side"], results[j]["side"] = ("L", "R") if left_first else ("R", "L")
            margin = round(abs(asym[i] - asym[j]), 3)
            results[i]["side_margin"] = results[j]["side_margin"] = margin
    return results


def test_condition(images_dir, embedder, head, domain_mean=None):
    """Score a condition model on shoes YOU graded, sorted into one folder per
    grade (same names as the training grades). A grade folder may hold single
    photos or whole shoe folders (e.g. 3_worn/scan1_shoe_07/ from group-shoes);
    a shoe folder's views are combined into one grade, as in 'run'.
    domain_mean: average look of rig shoes (see predict_condition); by default
    the average of the shoes being tested."""
    grades = [str(c) for c in head["classes"]]
    total = right = 0
    confusion = {}
    groups = []
    for d, paths in labelled_folders(images_dir):
        if d.name not in grades:
            print(f"Note: '{d.name}' is not a grade the model knows ({', '.join(grades)}).")
        items = {}
        for q in paths:                       # group a shoe folder's views together
            items.setdefault(q.parent if q.parent != d else q, []).append(q)
        embs = {k: embedder([rgb_on_black(Image.open(q)) for q in qs]).mean(axis=0)
                for k, qs in sorted(items.items())}
        groups.append((d, items, embs))
    if domain_mean is None:
        domain_mean = np.mean([e for _, _, embs in groups for e in embs.values()], axis=0)
    for d, items, embs in groups:
        ok = 0
        for key, qs in sorted(items.items()):
            res = predict_condition(embs[key], head, domain_mean)
            hit = res["grade"] == d.name
            ok += hit
            confusion[(d.name, res["grade"])] = confusion.get((d.name, res["grade"]), 0) + 1
            print(f"  {'ok   ' if hit else 'WRONG'} {d.name}/{key.name}: {res['grade']} "
                  f"({res['confidence']:.2f}, {len(qs)} view{'s' if len(qs) > 1 else ''})")
        print(f"{d.name}: {ok}/{len(items)}")
        total, right = total + len(items), right + ok
    print(f"Condition correct: {right}/{total}" + (f" ({right / total:.0%})" if total else ""))
    near = sum(n for (t, g), n in confusion.items()
               if t in grades and g in grades and abs(grades.index(t) - grades.index(g)) <= 1)
    if total:
        print(f"Within one grade:  {near}/{total} ({near / total:.0%})")
    return right, total


def write_report(results, shoes_dir, out_dir):
    """report.csv (one line per shoe) and report_N.jpg (each shoe's photos
    with its guesses written next to them)."""
    from PIL import ImageDraw, ImageFont
    out_dir = Path(out_dir)
    rows = []
    for r in results:
        c = r.get("condition") or {}
        t = r.get("top3", [])
        unsure = (["brand"] if r["needs_review"] else []) +                  (["condition"] if c and c.get("confidence", 1) < REVIEW_CONFIDENCE else [])
        rows.append({"shoe": r["slot"], "brand": r["brand"], "brand_confidence": r["confidence"],
                     "brand_2nd": t[1]["label"] if len(t) > 1 else "",
                     "brand_3rd": t[2]["label"] if len(t) > 2 else "",
                     "condition": c.get("grade", ""), "condition_confidence": c.get("confidence", ""),
                     "condition_reason": (r.get("inspection") or {}).get("reason", ""),
                     "views": len(r.get("views", {})), "check_by_hand": " + ".join(unsure),
                     "correct_brand": "", "correct_condition": ""})   # for you to fill in
    with open(out_dir / "report.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    order, cell, text_w = ["top", "angled_a", "angled_b", "bottom"], 200, 330
    font = ImageFont.load_default(size=22)
    small = ImageFont.load_default(size=17)
    for start in range(0, len(rows), 15):
        part = rows[start:start + 15]
        sheet = Image.new("RGB", (text_w + cell * 4, cell * len(part)), (28, 28, 28))
        dr = ImageDraw.Draw(sheet)
        for k, row in enumerate(part):
            y = k * cell
            d = Path(shoes_dir) / row["shoe"]
            dr.text((10, y + 12), row["shoe"], fill=(255, 255, 255), font=font)
            dr.text((10, y + 48), f"{row['brand']}  {row['brand_confidence']:.2f}", fill=(130, 210, 255), font=font)
            dr.text((10, y + 78), f"  or {row['brand_2nd']}, {row['brand_3rd']}", fill=(170, 170, 170), font=small)
            if row["condition"]:
                dr.text((10, y + 104), f"{row['condition']}  {row['condition_confidence']:.2f}",
                        fill=(255, 200, 120), font=font)
            if row["condition_reason"]:
                words, line, ly = row["condition_reason"].split(), "", y + 132
                for w_ in words:                       # wrap to the text column
                    if dr.textlength(line + " " + w_, font=small) > text_w - 20 and line:
                        dr.text((10, ly), line, fill=(230, 230, 200), font=small)
                        line, ly = w_, ly + 18
                    else:
                        line = (line + " " + w_).strip()
                dr.text((10, ly), line, fill=(230, 230, 200), font=small)
            if row["check_by_hand"]:
                dr.text((10, y + cell - 24), f"unsure: {row['check_by_hand']}", fill=(255, 110, 110), font=small)
            for c, v in enumerate(order):
                f = next((d / f"{v}{e}" for e in (".jpg", ".png") if (d / f"{v}{e}").exists()), None)
                if f:
                    im = Image.open(f).convert("RGB")
                    im.thumbnail((cell - 8, cell - 8))
                    sheet.paste(im, (text_w + c * cell + (cell - im.width) // 2, y + (cell - im.height) // 2))
            dr.line([(0, y + cell - 1), (sheet.width, y + cell - 1)], fill=(70, 70, 70))
        sheet.save(out_dir / f"report_{start // 15 + 1}.jpg", quality=88)
    return rows


def scan(images, out_dir, embedder, setup_dir="rig_setup", brands=None,
         brand_model="brand.npz", condition="condition.npz"):
    """Whole chain for one capture of the five cameras: find the shoes, group
    each shoe's views, then guess brand and condition for every shoe. Every
    shoe gets a guess; low-confidence ones are marked for checking by hand."""
    import shutil
    import shoe_preprocess as sp
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ShoeError(f"{out_dir}/ already contains files; pick a new folder for each scan.")
    print("1/3 finding shoes in the photos")
    sp.detect_shoes([images], out_dir)
    for f in Path(setup_dir).glob("points_*.json"):      # bottom-camera clicks, made once
        shutil.copy(f, out_dir / f.name)
    print("2/3 grouping each shoe's views")
    sp.group_shoes(out_dir)
    print("3/3 guessing brand and condition")
    bm = brand_model if brand_model and Path(brand_model).is_file() else None
    cm = condition if condition and Path(condition).is_file() else None
    if not bm:
        print(f"  (no trained brand model {brand_model}; using text labels only)")
    if not cm:
        print(f"  (no condition model {condition}; condition skipped)")
    results = run_scan(out_dir / "shoes", None, embedder, cm, None, brands, bm)
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))
    rows = write_report(results, out_dir / "shoes", out_dir)
    nb = sum("brand" in r["check_by_hand"] for r in rows)
    nc = sum("condition" in r["check_by_hand"] for r in rows)
    print(f"{len(rows)} shoes guessed; unsure brand {nb}, unsure condition {nc} -> "
          f"{out_dir / 'report.csv'} and {out_dir}/report_*.jpg")
    return results


GRADES = ["1_like_new", "2_good", "3_worn", "4_damaged"]


def _canon_grade(text):
    """'2_good', '2', 'good', 'Good ' -> '2_good'; None if unrecognised."""
    t = text.strip().lower().replace(" ", "_").replace("-", "_")
    for g in GRADES:
        if t in (g, g[0], g[2:]):
            return g
    return None


def _canon_brand(text, known):
    """Match a typed brand to a known one, forgiving case and small typos."""
    import difflib
    t = text.strip()
    by_lower = {k.lower(): k for k in known}
    if t.lower() in by_lower:
        return by_lower[t.lower()], None
    close = difflib.get_close_matches(t.lower(), list(by_lower), n=1, cutoff=0.75)
    if close:
        return by_lower[close[0]], f"'{t}' read as '{by_lower[close[0]]}'"
    return t, f"'{t}' is a new brand (not in brands.txt or {LABELLED_DIR}/)"


LABELLED_DIR = "rig_labelled"


def _slot_key(slot):
    """How a shoe folder is written in rig_condition.csv: relative to the
    current folder when it is inside it, so the file works on another computer."""
    slot = Path(slot).resolve()
    try:
        return slot.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return slot.as_posix()


def _shoe_hash(slot):
    """One fingerprint for a shoe folder's photos: the same shoe from the same
    capture, grouped again into another scan folder, gets the same one."""
    import hashlib
    h = hashlib.md5()
    for q in sorted(Path(slot).iterdir()):
        if q.suffix.lower() in IMAGE_EXTS:
            h.update(hashlib.md5(q.read_bytes()).digest())
    return h.hexdigest()


def import_corrections(report_csv, brands, labelled_dir=LABELLED_DIR, condition_csv="rig_condition.csv"):
    """Take the correct_brand / correct_condition columns you filled in a
    scan's report.csv and keep them as training data:
      brand     -> the shoe's folder is copied to labelled_dir/<Brand>/<scan>_<shoe>
                   (skipped if the same photos are already labelled)
      condition -> one line in condition_csv (slot_dir,grade), for
                   train-condition --labels
    Also says how the scanner did on the shoes you corrected. Safe to run
    again after more edits: nothing is copied twice and grades are updated."""
    import hashlib, shutil
    report_csv = Path(report_csv)
    scan_dir = report_csv.parent
    shoes_dir = scan_dir / "shoes" if (scan_dir / "shoes").is_dir() else scan_dir
    labelled_dir = Path(labelled_dir)
    known = list(brands) + ([d.name for d in labelled_dir.iterdir() if d.is_dir()]
                            if labelled_dir.is_dir() else [])
    md5 = lambda q: hashlib.md5(q.read_bytes()).hexdigest()
    have = {}                                   # photo hash -> brand folder it is labelled under
    if labelled_dir.is_dir():
        for q in labelled_dir.rglob("*"):
            if q.suffix.lower() in IMAGE_EXTS:
                have[md5(q)] = q.relative_to(labelled_dir).parts[0]
    grades = {}
    if Path(condition_csv).is_file():
        with open(condition_csv, newline="", encoding="utf-8") as fh:
            grades = {r["slot_dir"]: r["grade"] for r in csv.DictReader(fh)}
    graded_hash = {_shoe_hash(Path(k)): k for k in grades if Path(k).is_dir()}
    with open(report_csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    notes, copied, already, b_right, b_n, c_right, c_near, c_n = set(), 0, 0, 0, 0, 0, 0, 0
    for r in rows:
        slot = shoes_dir / r["shoe"]
        if not slot.is_dir():
            print(f"  {r['shoe']}: folder not found in {shoes_dir}, skipped")
            continue
        typed = (r.get("correct_brand") or "").strip()
        if typed:
            brand, note = _canon_brand(typed, known)
            if note:
                notes.add(note)
            b_n += 1
            b_right += r["brand"].strip().lower() == brand.lower()
            hashes = {md5(q) for q in slot.iterdir() if q.suffix.lower() in IMAGE_EXTS}
            prev = {have[h] for h in hashes if h in have}
            if prev:
                already += 1
                if brand not in prev:
                    print(f"  {r['shoe']}: already labelled as {', '.join(sorted(prev))}, "
                          f"you now say {brand}; fix it by moving its folder in {labelled_dir}/")
            else:
                dest = labelled_dir / brand / f"{scan_dir.name}_{r['shoe']}"
                shutil.copytree(slot, dest, dirs_exist_ok=True)
                copied += 1
                have.update({h: brand for h in hashes})
        typed = (r.get("correct_condition") or "").strip()
        if typed:
            g = _canon_grade(typed)
            if not g:
                notes.add(f"'{typed}' is not a grade ({', '.join(GRADES)}); skipped")
                continue
            key = _slot_key(slot)
            # the same shoe scanned again (same photos) keeps one grade, not two
            same = graded_hash.get(_shoe_hash(slot))
            if same and same != key:
                grades.pop(same, None)
            grades[key] = g
            graded_hash[_shoe_hash(slot)] = key
            c_n += 1
            guess = r["condition"].strip()
            c_right += guess == g
            c_near += guess in GRADES and abs(GRADES.index(guess) - GRADES.index(g)) <= 1
    with open(condition_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["slot_dir", "grade"])
        w.writerows(sorted(grades.items()))
    for n in sorted(notes):
        print(f"  note: {n}")
    print(f"Brand: {copied} shoes added to {labelled_dir}/, {already} were already there.")
    print(f"Condition: {c_n} grades saved; {condition_csv} now holds {len(grades)} graded shoes "
          f"({', '.join(f'{g} {list(grades.values()).count(g)}' for g in GRADES)}).")
    if b_n:
        print(f"Scanner's brand guess was right for {b_right}/{b_n} corrected shoes"
              " (optimistic if the brand model was trained on these shoes).")
    if c_n:
        top = max(GRADES, key=lambda g: [r.get("correct_condition", "").strip() for r in rows].count(g))
        base = sum((r.get("correct_condition") or "").strip() == top for r in rows)
        print(f"Scanner's condition grade was right for {c_right}/{c_n} ({c_right / c_n:.0%}), "
              f"within one grade {c_near}/{c_n}; always answering '{top}' would get {base}/{c_n}.")
    return {"brand_added": copied, "brand_already": already, "brand_right": b_right, "brand_checked": b_n,
            "condition_saved": c_n, "condition_right": c_right, "condition_within_one": c_near,
            "graded_total": len(grades), "notes": sorted(notes)}


def train_condition(out_path, embedder, labels_csv=None, images_dir=None):
    """Fits a small classifier that maps a shoe's embedding to a grade.
    Training data is either
      images_dir: photos sorted into one folder per grade
                  (condition_photos/1_like_new/*.jpg, .../2_good/*.jpg ...), or
      labels_csv: rig scans, CSV columns slot_dir,grade."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict
    X, y = [], []
    if images_dir:
        for d in sorted(q for q in Path(images_dir).iterdir() if q.is_dir()):
            for q in sorted(d.iterdir()):
                if q.suffix.lower() in IMAGE_EXTS:
                    X.append(embedder([rgb_on_black(Image.open(q))])[0])
                    y.append(d.name)
    else:
        with open(labels_csv, newline="") as fh:
            for row in csv.DictReader(fh):
                r = load_record(row["slot_dir"])
                if r["views"]:
                    X.append(embedder(list(r["views"].values())).mean(axis=0))
                    y.append(row["grade"])
    if len(set(y)) < 2:
        raise ShoeError("Need photos for at least two grades.")
    X, y = np.stack(X), np.array(y)
    center = X.mean(axis=0)          # see predict_condition: average look of these photos
    X = X - center
    grades, counts = np.unique(y, return_counts=True)
    print("Training photos per grade: " + ", ".join(f"{g} {c}" for g, c in zip(grades, counts)))
    clf = LogisticRegression(max_iter=2000, C=10.0)
    folds = min(5, counts.min())
    held_out = None
    if folds >= 2:
        # every shoe is graded by a model that never saw it during training
        pred = cross_val_predict(clf, X, y, cv=folds)
        held_out = round(float((pred == y).mean()), 3)
        print(f"Accuracy on shoes held out of training ({folds} folds): {(pred == y).mean():.0%}")
        for g in grades:
            got = pred[y == g]
            wrong = ", ".join(f"{o} x{(got == o).sum()}" for o in grades if o != g and (got == o).any())
            print(f"  {g}: {(got == g).sum()}/{len(got)} right" + (f"  (mistaken for: {wrong})" if wrong else ""))
    else:
        print("Too few photos in the smallest grade to measure accuracy (need at least 2).")
    clf.fit(X, y)
    np.savez(out_path, coef=clf.coef_, intercept=clf.intercept_, classes=clf.classes_.astype(str),
             backbone=embedder.backbone, center=center)
    print(f"Condition head trained on {len(y)} shoes -> {out_path}")
    return {"model": str(out_path), "shoes": int(len(y)),
            "grades": {str(g): int(c) for g, c in zip(grades, counts)}, "held_out": held_out}


# =============================== self-test ===================================
DEMO_SHOE_H, DEMO_SHOE_W = 600, 270   # size of a fake shoe drawing, pixels


def _draw_shoe(model_seed, side, rng, angle=45, view="bottom"):
    """Synthetic shoe: model-specific tread, wider forefoot, arch cut-in on one
    side, brand name printed on a plate. A right shoe is the mirror of the
    left, and seen from the top the outline is the mirror of the sole seen
    from below; the printed name stays readable in every case."""
    H, W, k = DEMO_SHOE_H, DEMO_SHOE_W, DEMO_SHOE_H / 200
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    t = (yy + 0.5) / H
    half = 30 * k * np.sqrt(np.sin(np.pi * t)) * (1 - 0.3 * t)
    bulge = 8 * k * np.exp(-((t - 0.55) / 0.12) ** 2)       # extra sole on the right
    left, right = np.floor(W / 2 - half), np.floor(W / 2 + half + bulge)
    inside = (xx >= left) & (xx < right)

    # each model gets its own colours and tread pattern, like real outsoles
    m = np.random.default_rng(1000 + model_seed)
    base = m.integers(50, 256, 3).astype(np.float32)
    accent = np.clip(np.where(base > 150, base - 110, base + 100), 45, 255)
    heel = m.integers(50, 256, 3).astype(np.float32)
    p = (30 + 8 * (model_seed // 6 % 3)) * k / 3             # tread period in pixels
    cx = W / 2
    tread = [
        (yy % p) < p / 2,                                             # bars
        ((xx + yy) % p) < p / 2,                                      # diagonal ribs
        (xx % p - p / 2) ** 2 + (yy % p - p / 2) ** 2 < (0.3 * p) ** 2,  # studs
        ((yy + np.abs(xx - cx)) % p) < p / 2,                         # chevrons
        (np.hypot(xx - cx, yy - 0.3 * H) % p) < p / 2,                # rings
        ((xx % p) < 0.25 * p) | ((yy % p) < 0.25 * p),                # grid
    ][model_seed % 6]
    img = np.where(tread[..., None], accent, base)
    img[t > 0.8] = heel                                               # heel pad
    rim = (xx - left < 3 * k) | (right - xx <= 3 * k)
    img[rim] = 0.5 * base + 30                                        # midsole edge

    img = img * rng.uniform(0.9, 1.1) + rng.normal(0, 6, img.shape)
    img = np.clip(img, 40, 255) * inside[..., None]
    if (side == "R") != (view == "top"):
        img = img[:, ::-1]
    im = Image.fromarray(img.astype(np.uint8))

    brand = DEMO_MODELS[model_seed % len(DEMO_MODELS)][0].upper()
    plate = Image.new("RGB", (int(0.5 * H), int(0.22 * W)), (245, 245, 245))
    font = ImageFont.load_default(size=int(0.17 * W))
    ImageDraw.Draw(plate).text((plate.width // 2, plate.height // 2), brand,
                               fill=(40, 40, 40), font=font, anchor="mm")
    plate = plate.rotate(90, expand=True)
    im.paste(plate, ((W - plate.width) // 2, int(0.27 * H)))
    return im.rotate(angle, expand=True, resample=Image.BILINEAR)


DEMO_MODELS = [("Nike", "One"), ("Nike", "Two"), ("Adidas", "Runner"),
               ("Puma", "Trail"), ("Puma", "Road"), ("Asics", "Lite")]


def make_demo_data(cat_dir, scan_dir, seed=0):
    """Write a fake catalogue (4 images per model) and a shuffled scan of
    6 pairs, plus scan_dir/truth.json with the correct answers."""
    rng = np.random.default_rng(seed)
    cat_dir, scan_dir = Path(cat_dir), Path(scan_dir)
    for s, (b, m) in enumerate(DEMO_MODELS):
        d = cat_dir / b / m
        d.mkdir(parents=True, exist_ok=True)
        for k in range(4):
            _draw_shoe(s, "LR"[k % 2], rng).save(d / f"{k}.png")
    truth = {}
    order = [(s, side) for s in range(len(DEMO_MODELS)) for side in "LR"]
    rng.shuffle(order)
    for slot, (s, side) in enumerate(order, 1):
        d = scan_dir / f"slot_{slot:02d}"
        d.mkdir(parents=True, exist_ok=True)
        for v in VIEWS:
            view = "bottom" if v == "bottom" else "top"
            _draw_shoe(s, side, rng, view=view).save(d / f"{v}.png")
        length = 270 + 8 * s + rng.normal(0, 0.8)
        (d / "meta.json").write_text(json.dumps({"length_mm": round(length, 1)}))
        truth[d.name] = {"label": "/".join(DEMO_MODELS[s]), "pair": s, "side": side}
    (scan_dir / "truth.json").write_text(json.dumps(truth, indent=2))
    return truth


def score(results, truth):
    """Compare results with a truth dict; print the scores, return True if perfect."""
    n = len(results)
    exact = any(r["model"] for r in results)   # catalogue mode also names the model
    brand_ok = sum((f"{r['brand']}/{r['model']}" if exact else r["brand"]) ==
                   (truth[r["slot"]]["label"] if exact
                    else truth[r["slot"]]["label"].split("/")[0])
                   for r in results if r["slot"] in truth)
    pairs = {}
    for r in results:
        if r["pair_id"]:
            pairs.setdefault(r["pair_id"], []).append(r["slot"])
    n_pairs = len({t["pair"] for t in truth.values()})
    pair_ok = sum(len(s) == 2 and all(x in truth for x in s)
                  and truth[s[0]]["pair"] == truth[s[1]]["pair"] for s in pairs.values())
    side_ok = sum(r["slot"] in truth and r["side"] == truth[r["slot"]]["side"]
                  for r in results)
    print(f"{'Brand/model' if exact else 'Brand'} correct: ".ljust(21) + f"{brand_ok}/{n}")
    print(f"Pairs correct:       {pair_ok}/{n_pairs}")
    print(f"Left/right correct:  {side_ok}/{n}")
    return brand_ok == n and pair_ok == n_pairs and side_ok == n


def make_demo(cat_dir="catalogue", scan_dir="scan_0001"):
    for d in (Path(cat_dir), Path(scan_dir)):
        if d.exists() and any(d.iterdir()):
            raise ShoeError(f"{d}/ already contains files; delete it or pick another folder.")
    truth = make_demo_data(cat_dir, scan_dir)
    print(f"Demo data: {len(DEMO_MODELS)} models in {cat_dir}/, "
          f"{len(truth)} shoes in {scan_dir}/ (answers in {scan_dir}/truth.json)")
    print("Next:")
    print(f"  python shoe_ai.py run --scan {scan_dir}/ --out results.json")


def selftest():
    emb = Embedder("pixels")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        truth = make_demo_data(tmp / "catalogue", tmp / "scan")
        build_catalogue(tmp / "catalogue", tmp / "cat.npz", emb)
        results = run_scan(tmp / "scan", tmp / "cat.npz", emb, max_cost=0.6)
    ok = score(results, truth)
    print("Example result:", json.dumps(results[0], indent=2))
    print("SELF-TEST PASSED" if ok else "SELF-TEST FAILED")
    return 0 if ok else 1


# ================================= CLI =======================================
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--backbone", default="clip", choices=["clip", "dinov2", "pixels"])

    p = sub.add_parser("build-catalogue", parents=[common])
    p.add_argument("--images", required=True)
    p.add_argument("--out", default="catalogue.npz")

    p = sub.add_parser("scan", parents=[common],
                       help="five camera photos -> brand and condition guess for every shoe")
    p.add_argument("--images", required=True, help="folder with this capture's five photos")
    p.add_argument("--out", required=True, help="new folder for this scan's results")
    p.add_argument("--setup", default="rig_setup", help="folder with the bottom cameras' points_*.json")
    p.add_argument("--brands", default="brands.txt" if Path("brands.txt").exists() else None)
    p.add_argument("--brand-model", default="brand.npz")
    p.add_argument("--condition", default="condition.npz")

    p = sub.add_parser("run", parents=[common])
    p.add_argument("--scan", required=True)
    p.add_argument("--brands", help="text file, one brand per line (default: built-in list)")
    p.add_argument("--catalogue", help="match against reference images instead of text labels")
    p.add_argument("--brand-model", help="trained brand model (from train-brand) instead of text labels")
    p.add_argument("--condition")
    p.add_argument("--out", default="results.json")
    p.add_argument("--max-cost", type=float,
                   help=f"pairing threshold (default {PAIR_MAX_COST}); raise to pair more loosely")

    p = sub.add_parser("train-condition", parents=[common])
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--images", help="photos sorted into one folder per grade")
    g.add_argument("--labels", help="CSV of rig scans: slot_dir,grade")
    p.add_argument("--out", default="condition.npz")

    p = sub.add_parser("test-condition", parents=[common],
                       help="score a condition model on shoes you graded yourself")
    p.add_argument("--images", required=True, help="folder with one sub-folder per grade")
    p.add_argument("--condition", required=True, help="model from train-condition")

    p = sub.add_parser("test-brand", parents=[common],
                       help="score brand recognition on photos sorted into brand folders")
    p.add_argument("--images", required=True, help="folder with one sub-folder per brand")
    p.add_argument("--brands", help="text file, one brand per line (default: built-in list)")
    p.add_argument("--brand-model", help="score this trained model instead of the text labels")

    p = sub.add_parser("train-brand", parents=[common],
                       help="learn brand from photos sorted into brand folders")
    p.add_argument("--images", required=True, help="folder with one sub-folder per brand")
    p.add_argument("--brands", help="brand list, used only to compare with the text-label approach")
    p.add_argument("--out", default="brand.npz")
    p.add_argument("--extra", help="extra brand-sorted photos, for training only (e.g. zappos_labelled)")
    p.add_argument("--extra-weight", type=float, default=1.0,
                   help="how much all extra photos together count, relative to the rig photos")

    p = sub.add_parser("import-zappos",
                       help="copy UT Zappos50K photos of the brands in brands.txt into brand folders")
    p.add_argument("--zip", required=True, help="ut-zap50k-images.zip")
    p.add_argument("--out", default="zappos_labelled")
    p.add_argument("--brands", default="brands.txt")
    p.add_argument("--per-brand", type=int, default=150)
    p.add_argument("--types", default="Sneakers and Athletic Shoes",
                   help="Zappos shoe types to take, comma-separated, or 'all'")
    p.add_argument("--labelled", default="rig_labelled",
                   help="also import the brands of these labelled rig folders")

    p = sub.add_parser("import-corrections",
                       help="keep the correct_brand / correct_condition you typed into a report.csv")
    p.add_argument("report", help="the scan's report.csv")
    p.add_argument("--brands", default="brands.txt")
    p.add_argument("--labelled", default=LABELLED_DIR, help="brand folders to add shoes to")
    p.add_argument("--condition-labels", default="rig_condition.csv")

    p = sub.add_parser("make-demo", help="write fake catalogue/ and scan_0001/ folders")
    p.add_argument("--catalogue-dir", default="catalogue")
    p.add_argument("--scan-dir", default="scan_0001")

    sub.add_parser("selftest")
    a = ap.parse_args()

    if a.cmd == "selftest":
        sys.exit(selftest())
    if a.cmd == "make-demo":
        return make_demo(a.catalogue_dir, a.scan_dir)
    if a.cmd == "import-corrections":
        return import_corrections(a.report, load_brands(a.brands), a.labelled, a.condition_labels)
    if a.cmd == "import-zappos":
        brands = load_brands(a.brands)
        if a.labelled and Path(a.labelled).is_dir():          # brands already labelled on the rig
            brands += [d.name for d, _ in labelled_folders(a.labelled)]
        brands = list(dict.fromkeys(brands))                   # drop repeats, keep order
        types = None if a.types.lower() == "all" else [t.strip() for t in a.types.split(",")]
        return import_zappos(a.zip, a.out, brands, a.per_brand, types=types)
    emb = get_embedder(a.backbone)
    if a.cmd == "scan":
        scan(a.images, a.out, emb, a.setup, load_brands(a.brands), a.brand_model, a.condition)
    elif a.cmd == "test-brand":
        head = load_head(a.brand_model, emb) if a.brand_model else None
        if head is None and not emb.has_text:
            raise ShoeError("test-brand needs --backbone clip or a --brand-model.")
        test_brand(a.images, emb, load_brands(a.brands), head)
    elif a.cmd == "test-condition":
        test_condition(a.images, emb, load_head(a.condition, emb))
    elif a.cmd == "train-brand":
        train_brand(a.images, a.out, emb, load_brands(a.brands), a.extra, a.extra_weight)
    elif a.cmd == "build-catalogue":
        build_catalogue(a.images, a.out, emb)
    elif a.cmd == "train-condition":
        train_condition(a.out, emb, a.labels, a.images)
    else:
        results = run_scan(a.scan, a.catalogue, emb, a.condition, a.max_cost,
                           None if a.catalogue else load_brands(a.brands), a.brand_model)
        Path(a.out).write_text(json.dumps(results, indent=2))
        paired = sum(r["pair_id"] is not None for r in results)
        review = sum(r["needs_review"] for r in results)
        print(f"{len(results)} shoes, {paired} paired, {review} flagged for review -> {a.out}")
        truth_file = Path(a.scan) / "truth.json"
        if truth_file.exists():  # demo scans carry their answers
            score(results, json.loads(truth_file.read_text()))


if __name__ == "__main__":
    try:
        main()
    except ShoeError as e:   # a problem you can fix: say what, without a traceback
        sys.exit(str(e))
