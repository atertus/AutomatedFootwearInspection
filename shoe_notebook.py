"""Notebook front end for the shoe scanner.

    from shoe_notebook import Scanner
    sc = Scanner()                       # finds brands.txt, brand.npz, condition.npz
    scan = sc.scan("capture_0003")       # five camera photos -> every shoe guessed
    scan.table()                         # one row per shoe
    scan.show("shoe_07")                 # its photos, guesses and the marks found
    scan.correct("shoe_07", brand="Nike", condition="2_good")
    sc.import_corrections(scan)          # keep the corrections as training data
    sc.train_brand(); sc.train_condition()

Everything here calls the same functions as the command line (shoe_ai.py,
shoe_preprocess.py), so results match. Models load once per notebook and are
reused. Problems you can fix (missing folder, model not trained) raise
ShoeError with a plain message instead of stopping the notebook.
"""
import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd
from PIL import Image

import shoe_ai as sa
from shoe_errors import ShoeError

__all__ = ["Scanner", "Scan", "ShoeError"]

VIEW_ORDER = ["top", "angled_a", "angled_b", "bottom"]
VIEW_TITLE = {"top": "from above", "angled_a": "side (gige1)", "angled_b": "side (gige3)",
              "bottom": "sole (through glass)"}


def _show(img):
    """Display a PIL image inline (falls back to returning it outside Jupyter)."""
    try:
        from IPython.display import display
        display(img)
    except ImportError:
        return img


class Scanner:
    """The scanner's settings and models, kept loaded for a notebook session.
    root: the project folder; every relative path below is taken from it."""

    def __init__(self, root=None, backbone="clip", brands="brands.txt", brand_model="brand.npz",
                 condition="condition.npz", setup="rig_setup", labelled=sa.LABELLED_DIR,
                 condition_labels="rig_condition.csv"):
        self.root = Path(root) if root else Path(sa.__file__).resolve().parent
        p = lambda x: (self.root / x) if x and not Path(x).is_absolute() else (Path(x) if x else None)
        self.backbone = backbone
        self.brands_file, self.brand_model, self.condition = p(brands), p(brand_model), p(condition)
        self.setup, self.labelled, self.condition_labels = p(setup), p(labelled), p(condition_labels)

    def __repr__(self):
        have = lambda f: "ok" if f and Path(f).is_file() else "missing"
        return (f"Scanner(root={self.root}\n  brands={self.brands_file.name} ({len(self.brands)} brands)"
                f"\n  brand model={self.brand_model.name} [{have(self.brand_model)}]"
                f"\n  condition model={self.condition.name} [{have(self.condition)}]"
                f"\n  labelled shoes={self.labelled} | graded shoes={self.condition_labels.name})")

    # ---- models -----------------------------------------------------------
    @property
    def embedder(self):
        """CLIP (or the chosen backbone), loaded on first use and then reused."""
        return sa.get_embedder(self.backbone)

    @property
    def brands(self):
        return list(dict.fromkeys(sa.load_brands(self.brands_file)))   # repeats removed

    # ---- scanning ---------------------------------------------------------
    def scan(self, images, out=None):
        """Run the whole chain on one capture (a folder with the five camera
        photos). out: a new folder for the results; by default
        scan_<capture folder>_<date-time>. Returns a Scan."""
        images = Path(images)
        if not images.is_absolute():
            images = self.root / images
        if not images.is_dir():
            raise ShoeError(f"Capture folder not found: {images}")
        out = Path(out) if out else self.root / f"scan_{images.name}_{datetime.now():%Y%m%d_%H%M%S}"
        if not out.is_absolute():
            out = self.root / out
        sa.scan(images, out, self.embedder, self.setup, self.brands, self.brand_model, self.condition)
        return Scan(out)

    def open(self, scan_dir):
        """A scan made earlier (its folder), to look at or correct."""
        d = Path(scan_dir)
        return Scan(d if d.is_absolute() else self.root / d)

    def scans(self):
        """Scan folders in the project, newest first."""
        found = [d for d in self.root.iterdir() if d.is_dir() and (d / "report.csv").is_file()]
        return sorted(found, key=lambda d: (d / "report.csv").stat().st_mtime, reverse=True)

    def rerun(self, scan):
        """Guess brand and condition again for a scan's shoes, e.g. after
        retraining, without finding and grouping the shoes again. Corrections
        already typed into report.csv are kept."""
        scan = scan if isinstance(scan, Scan) else self.open(scan)
        old = scan.report.set_index("shoe")[["correct_brand", "correct_condition"]]
        results = sa.run_scan(scan.dir / "shoes", None, self.embedder,
                              str(self.condition) if self.condition.is_file() else None, None,
                              self.brands, str(self.brand_model) if self.brand_model.is_file() else None)
        (scan.dir / "results.json").write_text(json.dumps(results, indent=2))
        sa.write_report(results, scan.dir / "shoes", scan.dir)
        fresh = Scan(scan.dir)
        for shoe, row in old.iterrows():
            if shoe in fresh._rep.index:
                fresh._rep.loc[shoe, ["correct_brand", "correct_condition"]] = row.values
        fresh.save()
        return fresh

    # ---- bottom-camera set-up ------------------------------------------------
    def pick_points(self, scan, camera):
        """Open the click window for matching a bottom camera (cam0 / cam1) to
        the straight-down camera, using a scan's photos, then keep the points
        in the set-up folder for future scans. Opens a separate window."""
        import shoe_preprocess as sp
        scan = scan if isinstance(scan, Scan) else self.open(scan)
        sp.pick_points(scan.dir, camera)
        f = scan.dir / f"points_{camera}.json"
        if f.is_file():
            self.setup.mkdir(exist_ok=True)
            shutil.copy(f, self.setup / f.name)
            print(f"saved -> {self.setup / f.name}")

    # ---- learning from corrections ------------------------------------------
    def import_corrections(self, scan):
        """Keep the correct_brand / correct_condition of a scan as training data."""
        scan = scan if isinstance(scan, Scan) else self.open(scan)
        return sa.import_corrections(scan.dir / "report.csv", self.brands, self.labelled,
                                     self.condition_labels)

    def train_brand(self, images=None, extra=None, extra_weight=1.0, out=None):
        """Retrain the brand model from the brand folders (rig_labelled/). Prints
        and returns accuracy on shoes held out of training. out: write the model
        somewhere else (e.g. "brand_try.npz") to try it without replacing brand.npz."""
        images = Path(images) if images else self.labelled
        return sa.train_brand(images, out or self.brand_model, self.embedder, self.brands, extra, extra_weight)

    def train_condition(self, labels=None, images=None, out=None):
        """Retrain the condition model, from graded rig shoes (rig_condition.csv,
        the default) or from photos sorted into grade folders (images=).
        out: write it somewhere else (e.g. "condition_try.npz") to compare first;
        with few graded rig shoes the current web-photo model is still better."""
        out = out or self.condition
        if images:
            return sa.train_condition(out, self.embedder, images_dir=images)
        return sa.train_condition(out, self.embedder, labels_csv=labels or self.condition_labels)

    def test_brand(self, images, trained=True):
        """Score brand on photos sorted by brand that the model was NOT trained on."""
        head = sa.load_head(self.brand_model, self.embedder) if trained else None
        return sa.test_brand(images, self.embedder, self.brands, head)

    def test_condition(self, images):
        """Score condition on photos sorted into grade folders (not trained on)."""
        return sa.test_condition(images, self.embedder, sa.load_head(self.condition, self.embedder))


class Scan:
    """One scan's results: report.csv, results.json and the shoe photos."""

    def __init__(self, scan_dir):
        self.dir = Path(scan_dir)
        if not (self.dir / "report.csv").is_file():
            raise ShoeError(f"No report.csv in {self.dir}; is this a scan folder?")
        rep = pd.read_csv(self.dir / "report.csv", dtype={"correct_brand": str, "correct_condition": str},
                          keep_default_na=False)
        self._rep = rep.set_index("shoe")
        f = self.dir / "results.json"
        self.results = {r["slot"]: r for r in json.loads(f.read_text())} if f.is_file() else {}
        self.shoes_dir = self.dir / "shoes" if (self.dir / "shoes").is_dir() else self.dir

    def __repr__(self):
        r = self._rep
        unsure = (r["check_by_hand"] != "").sum()
        done = ((r["correct_brand"] != "") | (r["correct_condition"] != "")).sum()
        return f"Scan({self.dir.name}: {len(r)} shoes, {unsure} unsure, {done} corrected)"

    def __len__(self):
        return len(self._rep)

    @property
    def report(self):
        """report.csv as a table (a copy; change it with correct())."""
        return self._rep.reset_index()

    def table(self, unsure_only=False):
        """One row per shoe: the guesses, how sure, why, and your corrections."""
        t = self.report[["shoe", "brand", "brand_confidence", "brand_2nd", "condition",
                         "condition_confidence", "condition_reason", "views", "check_by_hand",
                         "correct_brand", "correct_condition"]]
        return t[t["check_by_hand"] != ""] if unsure_only else t

    def unsure(self):
        """Shoes the scanner flagged for checking by hand."""
        return self.table(unsure_only=True)

    def counts(self):
        """How many shoes got each brand and each grade."""
        r = self.report
        return {"brand": r["brand"].value_counts().to_dict(), "condition": r["condition"].value_counts().to_dict()}

    def shoe(self, shoe):
        """Everything the scanner worked out for one shoe (results.json entry)."""
        shoe = self._name(shoe)
        return self.results.get(shoe, self._rep.loc[shoe].to_dict())

    def photos(self, shoe):
        """{view: PIL image} for one shoe."""
        d = self.shoes_dir / self._name(shoe)
        out = {}
        for v in VIEW_ORDER:
            f = next((d / f"{v}{e}" for e in (".jpg", ".png", ".jpeg") if (d / f"{v}{e}").exists()), None)
            if f:
                out[v] = Image.open(f).convert("RGB")
        return out

    def show(self, shoe, size=3.2):
        """One shoe's photos with its brand and condition guesses and the marks
        the inspector found."""
        import matplotlib.pyplot as plt
        shoe = self._name(shoe)
        row, res, ph = self._rep.loc[shoe], self.results.get(shoe, {}), self.photos(shoe)
        fig, axes = plt.subplots(1, max(1, len(ph)), figsize=(size * max(1, len(ph)), size + 0.6))
        axes = [axes] if len(ph) <= 1 else list(axes)
        for ax, (v, im) in zip(axes, ph.items()):
            ax.imshow(im)
            ax.set_title(VIEW_TITLE.get(v, v), fontsize=10)
            ax.axis("off")
        top3 = ", ".join(f"{t['label']} {t['score']:.2f}" for t in res.get("top3", [])) or row["brand"]
        title = (f"{shoe}   brand: {top3}\ncondition: {row['condition']} ({row['condition_confidence']})"
                 f" - {row['condition_reason']}")
        if row["correct_brand"] or row["correct_condition"]:
            title += f"\nyour correction: {row['correct_brand'] or '-'} / {row['correct_condition'] or '-'}"
        fig.suptitle(title, fontsize=10, ha="left", x=0.01)
        fig.tight_layout()
        plt.show()

    def show_report(self, page=None):
        """The report sheets (report_N.jpg): every shoe with its guesses."""
        pages = sorted(self.dir.glob("report_*.jpg"), key=lambda f: int(f.stem.split("_")[1]))
        for f in (pages if page is None else [pages[page - 1]]):
            _show(Image.open(f))

    def show_overview(self, camera=None, width=1400):
        """The cameras' overview photos with every detected shoe boxed."""
        files = sorted(self.dir.glob("overview_*.jpg"))
        files = [f for f in files if camera is None or f.stem.split("_")[1] == camera]
        for f in files:
            im = Image.open(f)
            im.thumbnail((width, width))
            print(f.name)
            _show(im)

    def correct(self, shoe, brand=None, condition=None, save=True):
        """Type a correction for one shoe (same as filling report.csv by hand).
        condition: '1_like_new', '2_good', '3_worn', '4_damaged' (or 'good', 2 ...)."""
        shoe = self._name(shoe)
        if brand is not None:
            self._rep.loc[shoe, "correct_brand"] = str(brand)
        if condition is not None:
            g = sa._canon_grade(str(condition))
            if not g:
                raise ShoeError(f"'{condition}' is not a grade ({', '.join(sa.GRADES)})")
            self._rep.loc[shoe, "correct_condition"] = g
        if save:
            self.save()
        return self._rep.loc[shoe, ["brand", "correct_brand", "condition", "correct_condition"]]

    def accept(self, shoes=None, save=True):
        """Mark the scanner's own guesses as correct, for shoes you checked and
        agree with (default: every shoe not flagged as unsure and not corrected)."""
        r = self._rep
        if shoes is None:
            shoes = r.index[(r["check_by_hand"] == "") & (r["correct_brand"] == "") & (r["correct_condition"] == "")]
        for s in [self._name(x) for x in shoes]:
            if not r.loc[s, "correct_brand"]:
                r.loc[s, "correct_brand"] = r.loc[s, "brand"]
            if not r.loc[s, "correct_condition"]:
                r.loc[s, "correct_condition"] = r.loc[s, "condition"]
        if save:
            self.save()
        return len(shoes)

    def save(self):
        """Write corrections back to report.csv."""
        self._rep.reset_index().to_csv(self.dir / "report.csv", index=False, encoding="utf-8")

    def accuracy(self):
        """How the scanner did on the shoes you corrected."""
        r = self._rep
        b = r[r["correct_brand"] != ""]
        c = r[r["correct_condition"] != ""]
        G = sa.GRADES
        near = [abs(G.index(a) - G.index(t)) <= 1 for a, t in zip(c["condition"], c["correct_condition"])
                if a in G and t in G]
        return {"brand_right": f"{(b['brand'].str.lower() == b['correct_brand'].str.lower()).sum()}/{len(b)}",
                "condition_right": f"{(c['condition'] == c['correct_condition']).sum()}/{len(c)}",
                "condition_within_one": f"{sum(near)}/{len(near)}"}

    def _name(self, shoe):
        """Accept 'shoe_07', 7 or '07'."""
        if isinstance(shoe, int) or str(shoe).isdigit():
            shoe = f"shoe_{int(shoe):02d}"
        if shoe not in self._rep.index:
            raise ShoeError(f"No {shoe} in this scan ({self._rep.index[0]} .. {self._rep.index[-1]})")
        return shoe
