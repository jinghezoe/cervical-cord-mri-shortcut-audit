"""Amendment 6, step 2: spinal cord masks for the CSpineSeg review-set series.

Follows results/mri_dl_prereg_amendment6.json (step2_cord_masks): `sct_deepseg spinalcord`, Spinal Cord Toolbox 7.3,
CPU, default settings, no manual correction. Hardware labels are not used here.

Usage:
  python src/cspine_cord.py time3   # time 3 series chosen by seed 20261116 from the cohort identifiers
  python src/cspine_cord.py run     # segment all remaining series (resumable; existing masks are kept)
  python src/cspine_cord.py qc      # apply the preregistered failure rule -> results/mri_cspineseg/cord_masks.csv
Masks are regenerable and stay local in data/derived/cspineseg_cord/.
"""
import json, os, subprocess, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cspine_review import OUT, ROOT, SEED_REVIEW, cohort, img_path, load_canon, seg_path  # noqa: E402

MASK_DIR = ROOT / "data" / "derived" / "cspineseg_cord"
SCT_BIN = Path(os.environ.get("SCT_DIR", Path.home() / "sct_7.3")) / "bin"
ENV = {**os.environ, "SCT_DIR": str(SCT_BIN.parent), "PATH": f"{SCT_BIN}:{os.environ['PATH']}"}
TIMING = OUT / "cord_timing.json"


def review_series():
    k = pd.read_csv(OUT / "review_key.csv")
    return k.series_name.tolist()


def mask_path(sn):
    return MASK_DIR / f"{sn}_seg.nii.gz"


def seg_one(sn):
    MASK_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    p = subprocess.run(["sct_deepseg", "spinalcord", "-i", str(img_path(sn)), "-o", str(mask_path(sn))],
                       cwd=MASK_DIR, env=ENV, capture_output=True, text=True)
    return p.returncode, time.time() - t0, (p.stderr or "")[-400:]


def sct_version():
    return subprocess.run(["sct_version"], env=ENV, capture_output=True, text=True).stdout.strip()


def time3():
    ids = sorted(review_series())                      # cohort identifiers only; no labels joined
    rng = np.random.default_rng(SEED_REVIEW)
    pick = list(rng.choice(ids, 3, replace=False))
    rows = []
    for sn in pick:
        rc, sec, err = seg_one(sn)
        rows.append(dict(series_name=sn, returncode=rc, seconds=round(sec, 1), stderr_tail=err if rc else ""))
        print(sn, rc, round(sec, 1), flush=True)
    mean = float(np.mean([r["seconds"] for r in rows]))
    info = dict(sct_version=sct_version(), cases=rows, mean_seconds=round(mean, 1), n_total=len(ids),
                projected_hours=round(mean * len(ids) / 3600, 2), date=time.strftime("%Y-%m-%d %H:%M"))
    TIMING.write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "cases"}))


def run():
    ids = review_series()
    log = OUT / "cord_run_errors.csv"
    errs = []
    for i, sn in enumerate(ids):
        if mask_path(sn).exists():
            continue
        rc, sec, err = seg_one(sn)
        if rc:
            errs.append(dict(series_name=sn, returncode=rc, stderr_tail=err))
            pd.DataFrame(errs).to_csv(log, index=False)
        if i % 50 == 0:
            print("cord", i, time.strftime("%H:%M"), flush=True)
    print("run done; errors", len(errs), flush=True)


def qc_one(sn):
    if not mask_path(sn).exists():
        return dict(mask_exists=0, n_vox=0, frac_in_vb=np.nan, cc_ratio=np.nan, fail=1, reason="no_mask")
    m, zm = load_canon(mask_path(sn))
    lab, zl = load_canon(seg_path(sn))
    m = np.asarray(m) > 0.5
    lab = np.rint(np.asarray(lab)).astype(int)
    if m.shape != lab.shape:
        return dict(mask_exists=1, n_vox=int(m.sum()), frac_in_vb=np.nan, cc_ratio=np.nan, fail=1, reason="grid_mismatch")
    n = int(m.sum())
    if n == 0:
        return dict(mask_exists=1, n_vox=0, frac_in_vb=np.nan, cc_ratio=np.nan, fail=1, reason="empty")
    frac = float((m & (lab == 1)).sum() / n)
    def cc(a):                                         # craniocaudal extent in mm along the RAS z axis
        z = np.where(a.any(axis=(0, 1)))[0]
        return (z.max() - z.min() + 1) * zm[2] if len(z) else 0.0
    ratio = float(cc(m) / cc(lab > 0)) if cc(lab > 0) > 0 else np.nan
    reasons = [r for r, bad in (("vb_overlap", frac > 0.05), ("short_extent", ratio < 0.5)) if bad]
    return dict(mask_exists=1, n_vox=n, frac_in_vb=round(frac, 4), cc_ratio=round(ratio, 3),
                fail=int(bool(reasons)), reason=";".join(reasons))


def qc():
    ids = review_series()
    r = pd.DataFrame([{"series_name": sn, **qc_one(sn)} for sn in ids])
    r.to_csv(OUT / "cord_masks.csv", index=False)
    print("series", len(r), "failures", int(r.fail.sum()), f"({r.fail.mean():.1%})")
    print(r.reason.replace("", "ok").value_counts().to_string())


if __name__ == "__main__":
    {"time3": time3, "run": run, "qc": qc}[sys.argv[1]]()
