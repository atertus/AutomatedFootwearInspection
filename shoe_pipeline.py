#!/usr/bin/env python3
"""
shoe_pipeline.py - receives captures from the rig, stores them, runs the
models and sends the results on to the dashboard.

    capture software ──saves──▶ inbox/ ──▶ watch ──▶ store/ ──▶ dashboard
                                            │
                                 find shoes, group views,
                                 guess brand + condition

  inbox/                 where the capture software saves (5 photos + .json each,
                         named <camera>_<YYYYMMDD>_<HHMMSS>.jpg). A folder holding
                         one capture can also be dropped in.
  store/
    shoes.db             database: captures, shoes, guesses, corrections, uploads
    captures/<id>/       one folder per capture
      raw/               the photos as received (moved out of the inbox)
      shoes/shoe_XX/     each shoe's views
      report.csv         guesses, plus empty columns for your corrections
      report_N.jpg       photos with guesses written next to them
      upload.json        exactly what is (or will be) sent to the dashboard
  pipeline_config.json   folders, models, dashboard address

Commands:
  python shoe_pipeline.py init                 create config, inbox/ and store/
  python shoe_pipeline.py watch                run continuously: process every capture
                                               that lands in the inbox, retry uploads
  python shoe_pipeline.py process capture_0002/   one capture now (photos are copied)
  python shoe_pipeline.py retry <capture_id>   process a stored capture again
  python shoe_pipeline.py status               list captures and their state
  python shoe_pipeline.py upload               send pending results to the dashboard now
  python shoe_pipeline.py corrections <capture_id>
                                               read the correct_brand / correct_condition
                                               columns you filled in report.csv
  python shoe_pipeline.py export-labels        copy corrected shoes into training folders
                                               (then run shoe_ai.py train-brand / train-condition)

Dashboard hand-off: when "dashboard_url" is set in pipeline_config.json, each
capture is sent as one HTTP POST (multipart/form-data) to <dashboard_url>/captures:
  field "data"   = upload.json (capture_id, captured_at, shoes[...] with brand,
                   brand_confidence, brand_alternatives, condition,
                   condition_confidence, unsure, images{view: path})
  files "images" = every shoe view, filename "<shoe_id>/<view>.jpg" (matching
                   the paths in data)
  header Authorization: Bearer <token>, if the environment variable named in
                   "dashboard_token_env" is set.
Any 2xx answer counts as delivered. Until then the capture stays "pending"
and is retried, so nothing is lost while the dashboard does not exist yet.
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import time
import traceback
from pathlib import Path

from shoe_errors import ShoeError

import numpy as np

HERE = Path(__file__).resolve().parent
# another config file can be used by setting SHOE_PIPELINE_CONFIG (e.g. for testing)
CONFIG_PATH = Path(os.environ.get("SHOE_PIPELINE_CONFIG", HERE / "pipeline_config.json"))
DEFAULTS = {
    "inbox": "inbox",
    "store": "store",
    "setup": "rig_setup",                      # bottom-camera clicks (points_*.json)
    "cameras": ["cam0", "cam1", "gige1", "gige2", "gige3"],
    "settle_seconds": 10,                      # files unchanged this long = fully written
    "incomplete_after_seconds": 300,           # then process even if a camera is missing
    "poll_seconds": 5,
    "brands": "brands.txt",
    "brand_model": "brand.npz",
    "condition_model": "condition.npz",
    "rig_average_min_shoes": 30,               # shoes needed before the stored rig average is used
    "dashboard_url": None,
    "dashboard_token_env": "SHOE_DASHBOARD_TOKEN",
    "upload_timeout_seconds": 60,
}
NAME = re.compile(r"^(?P<cam>[A-Za-z]+\d+)_(?P<stamp>\d{8}_\d{6})\.(?P<ext>jpe?g|png|json)$", re.I)


# ================================== setup ====================================
def load_config():
    cfg = dict(DEFAULTS)
    if CONFIG_PATH.exists():
        cfg.update(json.loads(CONFIG_PATH.read_text()))
    for k in ("inbox", "store", "setup", "brands", "brand_model", "condition_model"):
        if cfg.get(k):
            cfg[k] = str((HERE / cfg[k]).resolve()) if not Path(cfg[k]).is_absolute() else cfg[k]
    return cfg


def log(cfg, msg):
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    with open(Path(cfg["store"]) / "pipeline.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def db(cfg):
    Path(cfg["store"]).mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(Path(cfg["store"]) / "shoes.db")
    con.row_factory = sqlite3.Row
    con.executescript("""
    CREATE TABLE IF NOT EXISTS captures (
        id TEXT PRIMARY KEY, captured_at TEXT, received_at TEXT, processed_at TEXT,
        status TEXT,                 -- received / processing / done / failed
        cameras TEXT, missing_cameras TEXT, n_shoes INTEGER, error TEXT,
        upload_status TEXT,          -- pending / sent / not_configured
        upload_attempts INTEGER DEFAULT 0, uploaded_at TEXT, upload_error TEXT, last_attempt_at TEXT);
    CREATE TABLE IF NOT EXISTS shoes (
        capture_id TEXT, shoe_id TEXT,
        brand TEXT, brand_confidence REAL, brand_alternatives TEXT,
        condition TEXT, condition_confidence REAL,
        unsure TEXT, views TEXT, images TEXT,
        PRIMARY KEY (capture_id, shoe_id));
    CREATE TABLE IF NOT EXISTS corrections (
        capture_id TEXT, shoe_id TEXT, field TEXT, value TEXT, source TEXT, created_at TEXT,
        PRIMARY KEY (capture_id, shoe_id, field));
    """)
    return con


def init():
    if not CONFIG_PATH.exists():
        CONFIG_PATH.write_text(json.dumps(DEFAULTS, indent=2))
        print(f"wrote {CONFIG_PATH.name} (edit folders, models and dashboard_url there)")
    cfg = load_config()
    Path(cfg["inbox"]).mkdir(parents=True, exist_ok=True)
    db(cfg).close()
    print(f"inbox: {cfg['inbox']}\nstore: {cfg['store']}")
    if not list(Path(cfg["setup"]).glob("points_*.json")):
        print(f"Note: no bottom-camera points in {cfg['setup']}; bottom views will not be grouped.")


# ============================ finding captures ===============================
def now():
    return dt.datetime.now().isoformat(timespec="seconds")


def stamp_to_iso(stamp):
    try:
        return dt.datetime.strptime(stamp, "%Y%m%d_%H%M%S").isoformat()
    except ValueError:
        return None


def ready_captures(cfg):
    """Complete captures waiting in the inbox: (capture_id, [files], missing cameras)."""
    inbox = Path(cfg["inbox"])
    groups = {}
    for f in inbox.iterdir():
        if f.is_file():
            m = NAME.match(f.name)
            if m:
                groups.setdefault(m["stamp"], []).append(f)
        elif f.is_dir():                                   # a dropped-in capture folder
            files = [g for g in f.iterdir() if g.is_file() and NAME.match(g.name)]
            if files:
                stamps = {NAME.match(g.name)["stamp"] for g in files}
                key = stamps.pop() if len(stamps) == 1 else f.name
                groups.setdefault(key, []).extend(files)
    out = []
    t = time.time()
    for stamp, files in groups.items():
        cams = {NAME.match(f.name)["cam"].lower() for f in files if not f.name.lower().endswith(".json")}
        missing = [c for c in cfg["cameras"] if c not in cams]
        newest = max(f.stat().st_mtime for f in files)
        oldest = min(f.stat().st_mtime for f in files)
        settled = t - newest >= cfg["settle_seconds"]
        if settled and (not missing or t - oldest >= cfg["incomplete_after_seconds"]) and cams:
            out.append((stamp, files, missing))
    return sorted(out)


# ================================ processing =================================
class Models:
    """Loaded once and reused for every capture."""
    def __init__(self, cfg):
        import shoe_ai
        self.sa = shoe_ai
        self.emb = shoe_ai.Embedder("clip")
        self.cfg = cfg
        self.brands = shoe_ai.load_brands(cfg["brands"] if Path(cfg["brands"]).exists() else None)

    def versions(self):
        def v(p):
            p = Path(p)
            if not p.is_file():
                return None
            return {"file": p.name, "sha1": hashlib.sha1(p.read_bytes()).hexdigest()[:12],
                    "trained_at": dt.datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds")}
        return {"brand": v(self.cfg["brand_model"]), "condition": v(self.cfg["condition_model"])}


def rig_average(cfg, new=None):
    """Running average look of rig shoes (for condition grading). With new
    embeddings, adds them; returns the average once enough shoes are in."""
    path = Path(cfg["store"]) / "rig_average.npz"
    total, count = (None, 0)
    if path.exists():
        d = np.load(path)
        total, count = d["total"], int(d["count"])
    if new:
        new = np.asarray(new)
        total = new.sum(0) if total is None else total + new.sum(0)
        count += len(new)
        np.savez(path, total=total, count=count)
    return (total / count) if count >= cfg["rig_average_min_shoes"] else None


def process(cfg, con, models, capture_id, files, missing, move=True):
    root = Path(cfg["store"]) / "captures"
    cid, k = capture_id, 2
    while (root / cid).exists() and con.execute("SELECT 1 FROM captures WHERE id=?", (cid,)).fetchone():
        cid, k = f"{capture_id}_{k}", k + 1
    work = root / cid
    raw = work / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for f in files:
        (shutil.move if move else shutil.copy2)(str(f), raw / f.name)
    for f in files:                                       # tidy an emptied capture folder
        if move and f.parent != Path(cfg["inbox"]) and f.parent.exists() and not any(f.parent.iterdir()):
            f.parent.rmdir()
    cams = sorted({NAME.match(f.name)["cam"].lower() for f in files if not f.name.lower().endswith(".json")})
    con.execute("INSERT OR REPLACE INTO captures (id, captured_at, received_at, status, cameras, "
                "missing_cameras, upload_status) VALUES (?,?,?,?,?,?,?)",
                (cid, stamp_to_iso(capture_id), now(), "processing", json.dumps(cams),
                 json.dumps(missing), "pending" if cfg["dashboard_url"] else "not_configured"))
    con.commit()
    log(cfg, f"{cid}: received {len(files)} files" + (f", missing {', '.join(missing)}" if missing else ""))
    try:
        return run_models(cfg, con, models, cid, work)
    except Exception as e:                                 # keep going with the next capture
        con.execute("UPDATE captures SET status='failed', error=? WHERE id=?",
                    (f"{type(e).__name__}: {e}", cid))
        con.commit()
        log(cfg, f"{cid}: FAILED - {type(e).__name__}: {e}")
        (work / "error.txt").write_text(traceback.format_exc())
        return None


def run_models(cfg, con, models, cid, work):
    import shoe_preprocess as sp
    sa = models.sa
    for d in ("unsorted", "shoes"):
        if (work / d).exists():
            shutil.rmtree(work / d)
    sp.detect_shoes([work / "raw"], work)
    for f in Path(cfg["setup"]).glob("points_*.json"):
        shutil.copy(f, work / f.name)
    sp.group_shoes(work)
    bm = cfg["brand_model"] if Path(cfg["brand_model"]).is_file() else None
    cm = cfg["condition_model"] if Path(cfg["condition_model"]).is_file() else None
    embs = []
    results = sa.run_scan(work / "shoes", None, models.emb, cm, None, models.brands, bm,
                          domain_mean=rig_average(cfg), embeddings_out=embs)
    rig_average(cfg, embs)
    (work / "results.json").write_text(json.dumps(results, indent=2))
    rows = sa.write_report(results, work / "shoes", work)
    con.execute("DELETE FROM shoes WHERE capture_id=?", (cid,))
    for r, row in zip(results, rows):
        views = list(r.get("views", {}))
        imgs = {v: f"{r['slot']}/{v}.jpg" for v in views if (work / "shoes" / r["slot"] / f"{v}.jpg").exists()}
        c = r.get("condition") or {}
        con.execute("INSERT INTO shoes VALUES (?,?,?,?,?,?,?,?,?,?)",
                    (cid, r["slot"], r["brand"], r["confidence"], json.dumps(r.get("top3", [])[1:]),
                     c.get("grade"), c.get("confidence"), row["check_by_hand"], json.dumps(views),
                     json.dumps(imgs)))
    payload = build_payload(con, cid, models.versions())
    (work / "upload.json").write_text(json.dumps(payload, indent=2))
    con.execute("UPDATE captures SET status='done', processed_at=?, n_shoes=?, error=NULL, "
                "upload_status=? WHERE id=?",
                (now(), len(results), "pending" if cfg["dashboard_url"] else "not_configured", cid))
    con.commit()
    nb = sum("brand" in r["check_by_hand"] for r in rows)
    nc = sum("condition" in r["check_by_hand"] for r in rows)
    log(cfg, f"{cid}: {len(results)} shoes guessed (unsure: brand {nb}, condition {nc}) -> {work}")
    return results


def build_payload(con, cid, versions=None):
    cap = con.execute("SELECT * FROM captures WHERE id=?", (cid,)).fetchone()
    shoes = []
    for s in con.execute("SELECT * FROM shoes WHERE capture_id=? ORDER BY shoe_id", (cid,)):
        corr = {r["field"]: r["value"] for r in con.execute(
            "SELECT field, value FROM corrections WHERE capture_id=? AND shoe_id=?", (cid, s["shoe_id"]))}
        shoes.append({"shoe_id": s["shoe_id"], "brand": s["brand"],
                      "brand_confidence": s["brand_confidence"],
                      "brand_alternatives": json.loads(s["brand_alternatives"]),
                      "condition": s["condition"], "condition_confidence": s["condition_confidence"],
                      "unsure": [u for u in (s["unsure"] or "").split(" + ") if u],
                      "views": json.loads(s["views"]), "images": json.loads(s["images"]),
                      "corrections": corr})
    return {"capture_id": cid, "captured_at": cap["captured_at"], "processed_at": cap["processed_at"] or now(),
            "cameras": json.loads(cap["cameras"]), "missing_cameras": json.loads(cap["missing_cameras"]),
            "models": versions or {}, "shoes": shoes}


# ================================= upload ====================================
def upload_pending(cfg, con):
    """Send finished captures that the dashboard has not received yet."""
    if not cfg["dashboard_url"]:
        return 0
    import requests
    sent = 0
    for cap in con.execute("SELECT * FROM captures WHERE status='done' AND upload_status IN "
                           "('pending', 'not_configured') ORDER BY id").fetchall():
        # after a failure, wait longer before each new try (30 s per failed try, at most 10 min)
        if cap["upload_error"] and cap["last_attempt_at"]:
            wait = min(600, 30 * cap["upload_attempts"])
            if (dt.datetime.now() - dt.datetime.fromisoformat(cap["last_attempt_at"])).total_seconds() < wait:
                continue
        work = Path(cfg["store"]) / "captures" / cap["id"]
        payload = json.loads((work / "upload.json").read_text())
        payload["shoes"] = build_payload(con, cap["id"])["shoes"]      # include latest corrections
        files = []
        try:
            for s in payload["shoes"]:
                for v, rel in s["images"].items():
                    files.append(("images", (rel, open(work / "shoes" / rel, "rb"), "image/jpeg")))
            headers = {}
            tok = os.environ.get(cfg["dashboard_token_env"] or "")
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
            r = requests.post(cfg["dashboard_url"].rstrip("/") + "/captures",
                              data={"data": json.dumps(payload)}, files=files, headers=headers,
                              timeout=cfg["upload_timeout_seconds"])
            ok, err = 200 <= r.status_code < 300, f"HTTP {r.status_code}: {r.text[:200]}"
        except Exception as e:
            ok, err = False, f"{type(e).__name__}: {e}"
        finally:
            for _, (_, fh, _) in files:
                fh.close()
        if ok:
            con.execute("UPDATE captures SET upload_status='sent', uploaded_at=?, upload_error=NULL, "
                        "upload_attempts=upload_attempts+1, last_attempt_at=? WHERE id=?", (now(), now(), cap["id"]))
            log(cfg, f"{cap['id']}: sent to dashboard")
            sent += 1
        else:
            con.execute("UPDATE captures SET upload_status='pending', upload_error=?, "
                        "upload_attempts=upload_attempts+1, last_attempt_at=? WHERE id=?", (err, now(), cap["id"]))
            log(cfg, f"{cap['id']}: upload failed ({err}); will retry")
        con.commit()
    return sent


# ============================== corrections ==================================
def import_corrections(cfg, con, cid):
    """Read correct_brand / correct_condition from a capture's report.csv."""
    path = Path(cfg["store"]) / "captures" / cid / "report.csv"
    if not path.exists():
        raise ShoeError(f"No report for capture {cid}")
    n = 0
    with open(path, newline="", encoding="utf-8-sig") as fh:
        for row in csv.DictReader(fh):
            for field, col in (("brand", "correct_brand"), ("condition", "correct_condition")):
                val = (row.get(col) or "").strip()
                if val:
                    con.execute("INSERT OR REPLACE INTO corrections VALUES (?,?,?,?,?,?)",
                                (cid, row["shoe"], field, val, "report.csv", now()))
                    n += 1
    con.execute("UPDATE captures SET upload_status=CASE WHEN upload_status='sent' THEN 'pending' "
                "ELSE upload_status END WHERE id=?", (cid,))         # resend with corrections
    con.commit()
    print(f"{cid}: {n} corrections stored")


def export_labels(cfg, con, brand_dir, condition_dir):
    """Copy every corrected shoe into training folders:
    brand_dir/<Brand>/<capture>_<shoe>/ and condition_dir/<grade>/<capture>_<shoe>/."""
    n = {"brand": 0, "condition": 0}
    for r in con.execute("SELECT * FROM corrections ORDER BY capture_id, shoe_id"):
        base = Path(brand_dir if r["field"] == "brand" else condition_dir)
        src = Path(cfg["store"]) / "captures" / r["capture_id"] / "shoes" / r["shoe_id"]
        dst = base / r["value"] / f"{r['capture_id']}_{r['shoe_id']}"
        if src.exists() and not dst.exists():
            dst.mkdir(parents=True)
            for f in src.glob("*.jpg"):
                shutil.copy2(f, dst / f.name)
            n[r["field"]] += 1
    print(f"copied {n['brand']} shoes into {brand_dir}/ and {n['condition']} into {condition_dir}/.\n"
          f"Retrain: python shoe_ai.py train-brand --images {brand_dir}/ --brands brands.txt\n"
          f"         python shoe_ai.py train-condition --images {condition_dir}/")


# ================================= status ====================================
def status(cfg, con):
    rows = con.execute("SELECT * FROM captures ORDER BY id").fetchall()
    if not rows:
        print("No captures yet.")
        return
    print(f"{'capture':22s} {'status':10s} {'shoes':>5s}  {'upload':15s} note")
    for r in rows:
        note = r["error"] or r["upload_error"] or (
            f"missing {', '.join(json.loads(r['missing_cameras']))}" if json.loads(r["missing_cameras"] or "[]") else "")
        print(f"{r['id']:22s} {r['status']:10s} {r['n_shoes'] or 0:>5d}  {r['upload_status']:15s} {note[:60]}")
    waiting = ready_captures(cfg) if Path(cfg["inbox"]).exists() else []
    if waiting:
        print(f"{len(waiting)} capture(s) ready in the inbox.")


def watch(cfg):
    con = db(cfg)
    Path(cfg["inbox"]).mkdir(parents=True, exist_ok=True)
    log(cfg, f"watching {cfg['inbox']} (Ctrl+C to stop)")
    models = Models(cfg)
    while True:
        try:
            for stamp, files, missing in ready_captures(cfg):
                process(cfg, con, models, stamp, files, missing)
            upload_pending(cfg, con)
            time.sleep(cfg["poll_seconds"])
        except KeyboardInterrupt:
            log(cfg, "stopped")
            return


# =================================== CLI =====================================
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    sub.add_parser("watch")
    p = sub.add_parser("process")
    p.add_argument("folder", help="folder holding one capture's photos (copied, not moved)")
    p = sub.add_parser("retry")
    p.add_argument("capture_id")
    sub.add_parser("status")
    sub.add_parser("upload")
    p = sub.add_parser("corrections")
    p.add_argument("capture_id")
    p = sub.add_parser("export-labels")
    p.add_argument("--brand-dir", default="rig_labelled")
    p.add_argument("--condition-dir", default="condition_rig")
    a = ap.parse_args()
    if a.cmd == "init":
        return init()
    cfg = load_config()
    if a.cmd == "watch":
        return watch(cfg)
    con = db(cfg)
    if a.cmd == "process":
        files = [f for f in Path(a.folder).iterdir() if f.is_file() and NAME.match(f.name)]
        if not files:
            raise ShoeError(f"No camera photos (<camera>_<YYYYMMDD>_<HHMMSS>.jpg) in {a.folder}")
        stamps = {NAME.match(f.name)["stamp"] for f in files}
        cid = stamps.pop() if len(stamps) == 1 else Path(a.folder).name
        cams = {NAME.match(f.name)["cam"].lower() for f in files if not f.name.lower().endswith(".json")}
        process(cfg, con, Models(cfg), cid, files, [c for c in cfg["cameras"] if c not in cams], move=False)
        upload_pending(cfg, con)
    elif a.cmd == "retry":
        work = Path(cfg["store"]) / "captures" / a.capture_id
        if not (work / "raw").exists():
            raise ShoeError(f"No stored capture {a.capture_id}")
        con.execute("UPDATE captures SET status='processing' WHERE id=?", (a.capture_id,))
        try:
            run_models(cfg, con, Models(cfg), a.capture_id, work)
        except Exception as e:
            con.execute("UPDATE captures SET status='failed', error=? WHERE id=?",
                        (f"{type(e).__name__}: {e}", a.capture_id))
            con.commit()
            raise
        upload_pending(cfg, con)
    elif a.cmd == "status":
        status(cfg, con)
    elif a.cmd == "upload":
        n = upload_pending(cfg, con)
        print(f"{n} capture(s) sent" if cfg["dashboard_url"] else "No dashboard_url set in pipeline_config.json.")
    elif a.cmd == "corrections":
        import_corrections(cfg, con, a.capture_id)
    elif a.cmd == "export-labels":
        export_labels(cfg, con, a.brand_dir, a.condition_dir)


if __name__ == "__main__":
    try:
        main()
    except ShoeError as e:   # a problem you can fix: say what, without a traceback
        sys.exit(str(e))
