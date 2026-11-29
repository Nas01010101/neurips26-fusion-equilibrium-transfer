"""Write compact Final summaries from bench and gate outputs and check published tables.

Run with FUSION_RUNS_DIR pointing at the directory that contains final/. The script reads
score summaries only; it does not open prediction or equilibrium files.
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "docs" / "results"
FINALS = {
    "1": ("closure, per-mode twin", "clo4_mpv", "s04_sub1_clomv"),
    "2": ("per-mode twin", "twin_mpv", "s04_sub2_twinmv"),
    "3": ("closure, blended twin", "clo4_b75pv", "s04_sub3_clob75v"),
}


def signed(value, precision):
    """Keep published positive and negative values visually distinct in Markdown tables."""
    return f"{value:+.{precision}f}" if value >= 0 else f"−{abs(value):.{precision}f}"


def load_bench(final_dir):
    variants = {}
    for path in sorted(final_dir.glob("bench300_finals_*.json")):
        payload = json.loads(path.read_text())
        scores, bootstrap = payload.get("S", {}), payload.get("boot_S", {})
        if "sym" not in scores or "sym" not in bootstrap:
            continue
        for key in FINALS.values():
            variant = key[1]
            if variant in scores and variant in bootstrap:
                variants[variant] = (float(scores[variant]), float(scores["sym"]),
                                     np.asarray(bootstrap[variant], dtype=float),
                                     np.asarray(bootstrap["sym"], dtype=float))
    missing = {key for _, key, _ in FINALS.values()}.difference(variants)
    if missing:
        raise ValueError(f"Bench summaries are missing: {', '.join(sorted(missing))}")
    return variants


def build_summary(runs_dir):
    final_dir = runs_dir / "final"
    variants = load_bench(final_dir)
    base = None
    rows = []
    for final, (pipeline, key, gate_dir) in FINALS.items():
        score, variant_base, variant_bootstrap, base_bootstrap = variants[key]
        if base is None:
            base = variant_base
        elif base != variant_base:
            raise ValueError("Final bench summaries use different physics-solve scores")
        diff = variant_bootstrap - base_bootstrap
        gate_path = final_dir / gate_dir / "gate.json"
        gate = json.loads(gate_path.read_text())
        te = gate.get("te")
        if not te or "d_err" not in te or "ci95" not in te:
            raise ValueError(f"Missing Te check in {gate_path}")
        rows.append(
            {
                "final": final,
                "pipeline": pipeline,
                "bench_s": score,
                "gain": float(score - base),
                "gain_ci95": [float(v) for v in np.percentile(diff, [2.5, 97.5])],
                "te_d_err": float(te["d_err"]),
                "te_ci95": [float(v) for v in te["ci95"]],
            }
        )
    return {"physics_solve_bench_s": float(base), "finals": rows}


def write_summary(summary):
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / "bench_finals.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Final", "pipeline", "bench S", "gain vs physics solve", "95% CI"])
        for row in summary["finals"]:
            lo, hi = row["gain_ci95"]
            writer.writerow([row["final"], row["pipeline"], f"{row['bench_s']:.4f}", signed(row["gain"], 4),
                             f"[{signed(lo, 3)}, {signed(hi, 3)}]"])
    with (RESULTS / "te_check.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Final", "Te check", "95% CI"])
        for row in summary["finals"]:
            lo, hi = row["te_ci95"]
            writer.writerow([row["final"], signed(row["te_d_err"], 4),
                             f"[{signed(lo, 4)}, {signed(hi, 4)}]"])
    (RESULTS / "bench_finals.json").write_text(json.dumps(summary, indent=2) + "\n")


def published_rows(root):
    bench = list(csv.DictReader((root / "docs/results/bench_finals.csv").open()))
    te = list(csv.DictReader((root / "docs/results/te_check.csv").open()))
    if len(bench) != 3 or len(te) != 3:
        raise ValueError("Expected three rows in each committed result CSV")
    return bench, {row["Final"]: row for row in te}


def check_documents(root=ROOT):
    """Return published rows after ensuring both narrative tables use their exact strings."""
    bench, te = published_rows(root)
    documents = [("README.md", (root / "README.md").read_text()),
                 ("docs/METHODS.md", (root / "docs/METHODS.md").read_text())]
    for row in bench:
        final = row["Final"]
        text = f"{row['bench S']} | {row['gain vs physics solve']} {row['95% CI']} | {te[final]['Te check']} {te[final]['95% CI']}"
        for name, document in documents:
            if text not in document:
                raise ValueError(f"{name} does not match committed results for Final {final}: {text}")
    return bench


def main():
    runs_dir = Path(os.environ.get("FUSION_RUNS_DIR", "runs"))
    try:
        summary = build_summary(runs_dir)
        write_summary(summary)
        check_documents()
    except (FileNotFoundError, ValueError) as error:
        print(f"results: {error}", file=sys.stderr)
        return 1
    print("wrote docs/results/bench_finals.csv, docs/results/te_check.csv and docs/results/bench_finals.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
