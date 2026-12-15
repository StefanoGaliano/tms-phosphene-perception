"""Exploratory (not pre-registered): frozen-detector AUC within pulse-response amplitude bins.

Rules: results/questions_to_solve/explore_amp_binned/RULES.md (written before the run).
Amplitude = Q37a estimator (start_vision.questions.q37a.tep_amplitude logic) on 0-0.6 s (full)
and 0.02-0.10 s (early). Quintile bins within recording, >= 5 trials per class per bin,
pair-weighted within-bin AUC. Subject = mean over recordings; group test as H1.

Run from Start_Vision/: ~/miniconda3/envs/eegunify/bin/python -I scripts/explore_amp_binned.py
Output: results/questions_to_solve/explore_amp_binned/{per_recording.tsv, group.tsv}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from start_vision.decoding.detector import Detector  # noqa: E402
from start_vision.phase3.analyses import group_one_sided, rec_auc, residualized, subject_values  # noqa: E402
from start_vision.phase3.score import detector_input  # noqa: E402
from start_vision.questions import io  # noqa: E402

OUT = ROOT / "results" / "questions_to_solve" / "explore_amp_binned"
SEED = 20261109
WINDOWS = {"full": (0.0, 0.6), "early": (0.02, 0.10)}
N_BINS, MIN_PER_CLASS = 5, 5


def amplitude(x: np.ndarray, times: np.ndarray, win: tuple[float, float]) -> np.ndarray:
    m = (times >= win[0] - 1e-9) & (times <= win[1] + 1e-9)
    xs = x[..., m].reshape(len(x), -1)
    tpl = xs.mean(0)
    return np.asarray(xs @ tpl / (tpl @ tpl))


def binned_auc(y: np.ndarray, s: np.ndarray, amp: np.ndarray) -> tuple[float, int]:
    bins = pd.qcut(amp, N_BINS, labels=False, duplicates="drop")
    num = den = 0.0
    used = 0
    for b in np.unique(bins):
        k = bins == b
        n1, n0 = int(y[k].sum()), int((1 - y[k]).sum())
        if n1 < MIN_PER_CLASS or n0 < MIN_PER_CLASS:
            continue
        w = n1 * n0
        num += w * roc_auc_score(y[k], s[k])
        den += w
        used += 1
    return (num / den if den else np.nan), used


def main() -> None:
    r4b = "--r4b" in sys.argv
    sfx = "_r4b" if r4b else ""
    OUT.mkdir(parents=True, exist_ok=True)
    det = Detector.load(ROOT / "detectors" / "sv-perception-tms-robust-v1.0.0")
    scores = io.gin_scores(ROOT)
    if r4b:  # P(seen) from the 150-300 ms detector (addendum in RULES.md)
        alt = pd.read_csv(ROOT / "results/phase3/s7_r4b/r4b_scores_primary.tsv", sep="\t",
                          dtype={"subject": str})
        parts = []
        for rid, g in scores.groupby("recording", sort=False):
            a = alt[alt["recording"] == rid]
            if len(a) != len(g) or not np.array_equal(a["seen"].to_numpy(), g["seen"].to_numpy()):
                raise ValueError(f"{rid}: R4b scores and primary scores disagree")
            parts.append(g.assign(p_seen=a["p_seen"].to_numpy()))
        scores = pd.concat(parts, ignore_index=True)
    rows = []
    for rid, ep in io.gin_epochs_iter(ROOT, sorted(scores["recording"].unique())):
        e = detector_input(ep, det)
        x = e.get_data() * 1e6
        g = scores[scores["recording"] == rid].reset_index(drop=True)
        if len(g) != len(x) or not np.array_equal(g["seen"].to_numpy(),
                                                  ep.metadata["seen"].to_numpy()):
            raise ValueError(f"{rid}: scores and epochs disagree (pulse order)")
        y, s = g["seen"].to_numpy().astype(int), g["p_seen"].to_numpy()
        r = {"recording": rid, "subject": g["subject"].iloc[0], "site": g["site"].iloc[0],
             "n": len(g), "auc_frozen": rec_auc(g, "p_seen")}
        for name, win in WINDOWS.items():
            a = amplitude(x, e.times, win)
            gg = g.assign(amp=a)
            r[f"auc_binned_{name}"], r[f"bins_used_{name}"] = binned_auc(y, s, a)
            r[f"auc_amp_{name}"] = rec_auc(gg, "amp")
            r[f"auc_res_{name}"] = rec_auc(gg.assign(p_res=residualized(gg, "p_seen", "amp")),
                                           "p_res")
            r[f"r_amp_pseen_{name}"] = float(np.corrcoef(a, s)[0, 1])
        rows.append(r)
        print(rid, {k: round(v, 3) for k, v in r.items() if k.startswith("auc")}, flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(OUT / f"per_recording{sfx}.tsv", sep="\t", index=False, float_format="%.5f")
    tests = {("R4b (check 0.536)" if r4b else "frozen (check 0.538)"): "auc_frozen"}
    for name in WINDOWS:
        tests |= {f"within {name}-amplitude bins": f"auc_binned_{name}",
                  f"residualized on {name} amplitude": f"auc_res_{name}",
                  f"{name} amplitude alone": f"auc_amp_{name}"}
    t = pd.DataFrame([{"test": k, **group_one_sided(subject_values(per, c).dropna(), seed=SEED)}
                      for k, c in tests.items()])
    t.to_csv(OUT / f"group{sfx}.tsv", sep="\t", index=False, float_format="%.5f")
    print(t.to_string(index=False))
    print(per[[c for c in per if c.startswith(("bins_used", "r_amp"))]].describe().round(3))


if __name__ == "__main__":
    main()
