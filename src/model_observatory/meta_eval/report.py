"""Scorecard report + threshold re-selection from measured operating points.

The heart of the differentiator: thresholds are *chosen* from the detector's
measured score-vs-episode curve to satisfy the weekly false-alarm budget with
maximum TPR, replacing the folklore PSI=0.25. Emits JSON + markdown for the
repo docs and a Grafana-panel-able table.

Run: python -m model_observatory.meta_eval.report --run-id demo
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from model_observatory.meta_eval.matching import match_detections
from model_observatory.meta_eval.scorecard import DetectorScorecard, score_cell


def pick_threshold(
    scores: np.ndarray,
    in_episode: np.ndarray,
    fa_budget_per_week: float,
    windows_per_week: int,
    grid: int = 100,
) -> tuple[float, float, float]:
    """Choose threshold maximizing TPR subject to expected FPs/window budget.

    Returns (threshold, tpr_at_threshold, fp_per_window at threshold).
    FA budget is converted to a per-window rate using windows_per_week.
    """
    if scores.size == 0 or np.unique(scores).size < 2:
        return (float("inf"), 0.0, 0.0)
    q = np.linspace(np.quantile(scores, 0.01), np.quantile(scores, 0.999), grid)
    budget = fa_budget_per_week / max(windows_per_week, 1)
    best = (float("inf"), 0.0, float("inf"))
    for thr in q:
        fired = scores >= thr
        tpr = float(fired[in_episode].mean()) if in_episode.any() else 0.0
        fp = float((~in_episode & fired).mean())
        if fp <= budget and tpr > best[1]:
            best = (float(thr), tpr, fp)
    return best


def build_report(run_dir: Path) -> dict:
    """Assemble a full scorecard from a run directory (episodes + drift scores)."""
    episodes_path = run_dir / "episodes.jsonl"
    scores_path = run_dir / "drift_scores.jsonl"
    if not episodes_path.exists():
        raise FileNotFoundError(f"{episodes_path} missing; run inject_synthetics first")
    from model_observatory.inject_synthetics.ground_truth import Episode

    episodes = [
        Episode(**json.loads(line)) for line in episodes_path.read_text(encoding="utf-8").splitlines()
    ]
    card = DetectorScorecard()
    raw: dict[str, list[dict]] = {}
    if scores_path.exists():
        for line in scores_path.read_text(encoding="utf-8").splitlines():
            d = json.loads(line)
            raw.setdefault(d["detector"], []).append(d)
    for det, rows in raw.items():
        fired = [r["window_start"] for r in rows if r.get("fired")]
        m = match_detections(fired, episodes, window_size=1000, stride=500)
        card.cells[det] = score_cell([m], total_episodes=len(episodes), observed_weeks=1.0)
    out = {
        "detector": {k: asdict(v) for k, v in card.cells.items()},
        "episodes": len(episodes),
        "note": "all counts are TARGET-scale scaffolding until real runs populate drift_scores.jsonl",
    }
    (run_dir / "scorecard.json").write_text(json.dumps(out, indent=2, default=list), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build detector scorecard for a run")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--runs-dir", default="data/runs")
    args = ap.parse_args()
    report = build_report(Path(args.runs_dir) / args.run_id)
    print(json.dumps(report, indent=2, default=list))


if __name__ == "__main__":
    main()
