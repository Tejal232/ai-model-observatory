"""Stream replay: dataset -> event stream -> injected episodes -> (events, truth).

`build_stream` is the offline job entry (`python -m model_observatory.inject_synthetics.streams`).
Data loading per stream is pluggable: `load_local_csv` covers all six dataset
CSVs after `make fetch-data` downloads them into ./data; when a file is
absent the demo falls back to a seeded synthetic stationary stream so the
pipeline and meta-eval are runnable with zero downloads (results clearly
labeled "synthetic-demo" and never reported as the real scorecard).

Week-4 work: wire real fetchers (UCI/Kaggle require auth or consent flows -
fetch once manually, commit to data/ which is gitignored).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from model_observatory.inject_synthetics.corruptions import CorruptionParams, apply_corruption
from model_observatory.inject_synthetics.ground_truth import Episode

MAGNITUDES = {"small": 0.3, "medium": 0.6, "large": 1.2}
DRIFT_TYPES = ("sudden", "gradual", "recurring", "label_shift", "anomaly_burst")
MAGNITUDE_LEVELS = ("small", "medium", "large")
EPISODE_DURATION_WINDOWS = 12


def load_local_csv(path: Path, feature: str, n: int = 100_000) -> np.ndarray:
    import pandas as pd

    return pd.read_csv(path)[feature].to_numpy(dtype=float)[:n]


def stationary_control(n: int = 50_000, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(loc=0.0, scale=1.0, size=n)


def plan_horizon(
    types: tuple[str, ...] = DRIFT_TYPES,
    magnitudes: tuple[str, ...] = MAGNITUDE_LEVELS,
    gap_windows: int = 20,
    window_size: int = 1000,
) -> int:
    """Events needed to place every type x magnitude combination without overlap.

    The episode matrix sets this number, not a caller's guess: `build_episode_plan`
    spends (gap_windows + episode duration) windows per combination.
    """
    return (gap_windows + EPISODE_DURATION_WINDOWS) * window_size * len(types) * len(magnitudes)


def build_episode_plan(
    run_id: str,
    stream: str,
    horizon: int,
    types: tuple[str, ...] = DRIFT_TYPES,
    magnitudes: tuple[str, ...] = MAGNITUDE_LEVELS,
    feature: str = "f0",
    gap_windows: int = 20,
    window_size: int = 1000,
) -> list[Episode]:
    """Non-overlapping episodes (evaluation-plan constraint) across the horizon.
    Episode k occupies [k*spacing, k*spacing + duration)."""
    eps: list[Episode] = []
    combos = [(t, m) for t in types for m in magnitudes]
    spacing = (gap_windows + EPISODE_DURATION_WINDOWS) * window_size
    need = plan_horizon(types, magnitudes, gap_windows, window_size)
    if need > horizon:
        raise ValueError(
            f"horizon {horizon} too short for {len(combos)} non-overlapping episodes: "
            f"needs at least {need} events (pass --horizon 0 to size the stream to the matrix)"
        )
    for i, (t, m) in enumerate(combos):
        start = i * spacing + window_size
        eps.append(
            Episode(
                run_id=run_id,
                stream=stream,
                drift_type=t,
                feature=feature,
                magnitude=m,
                t_start=start,
                t_end=start + EPISODE_DURATION_WINDOWS * window_size,
            )
        )
    return eps


def inject(base: np.ndarray, episodes: list[Episode], seed: int = 0) -> np.ndarray:
    """Return corrupted copy of `base` per episode plan (deterministic)."""
    out = [float(v) for v in base]
    std = float(np.std(out[: len(out) // 4])) or 1.0
    for i, ep in enumerate(episodes):
        params = CorruptionParams(
            kind=ep.drift_type,
            t_start=ep.t_start,
            t_end=ep.t_end,
            magnitude=MAGNITUDES[ep.magnitude],
            period=4 * (ep.t_end - ep.t_start) // 10,
        )
        out = apply_corruption(out, params, std=std, rng_seed=seed + i)
    return np.asarray(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Replay a stream with injected ground-truth drift")
    ap.add_argument("--stream", default="synthetic-demo")
    ap.add_argument("--csv", default="", help="optional local CSV with column --feature")
    ap.add_argument("--feature", default="f0")
    ap.add_argument("--run-id", required=True)
    ap.add_argument(
        "--horizon",
        type=int,
        default=0,
        help="events to generate; 0 (default) sizes the stream to fit the full "
        "drift-type x magnitude matrix, which is what the episode plan needs",
    )
    ap.add_argument("--window-size", type=int, default=1000)
    ap.add_argument("--out", default="data/runs")
    args = ap.parse_args()

    horizon = args.horizon if args.horizon > 0 else plan_horizon(window_size=args.window_size)
    if args.csv and Path(args.csv).exists():
        base = load_local_csv(Path(args.csv), args.feature, horizon)
        if len(base) < horizon:
            raise SystemExit(
                f"{args.csv}: --feature {args.feature} has {len(base)} usable rows, the "
                f"{len(DRIFT_TYPES)} x 3 episode plan needs {horizon}; use a larger CSV "
                "or a smaller --window-size"
            )
    else:
        base = stationary_control(horizon)
    episodes = build_episode_plan(args.run_id, args.stream, horizon, window_size=args.window_size)
    corrupted = inject(base, episodes)
    out_dir = Path(args.out) / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "stream.npy", corrupted)
    np.save(out_dir / "reference.npy", base[: args.window_size * 20])
    with (out_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
        import json

        for ep in episodes:
            f.write(json.dumps(ep.__dict__) + "\n")
    print(f"wrote {len(corrupted)} events, {len(episodes)} episodes -> {out_dir}")


if __name__ == "__main__":
    main()
