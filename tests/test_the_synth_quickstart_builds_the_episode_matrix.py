"""`make synth` is the documented way to build the meta-eval corpus, so it has to run.

The Makefile target passes no --horizon, so the CLI default decides the stream length.
That default (50_000) was shorter than the injector's own 5 drift types x 3 magnitudes
plan needs (480_000), so the quickstart raised before writing anything and no test caught
it because every caller passed an explicit horizon.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def _synth_argv() -> list[str]:
    """The exact command line under the Makefile's `synth:` target."""
    recipe = re.search(r"^synth:\n\t(.+)$", (REPO / "Makefile").read_text(encoding="utf-8"), re.M)
    assert recipe, "Makefile lost its synth target"
    return [sys.executable, *recipe.group(1).split()[1:]]  # drop the leading "python"


def _run_synth(tmp_path: Path, extra: list[str] = ()) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        _synth_argv() + list(extra) + ["--out", str(tmp_path / "runs")],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
        capture_output=True,
        text=True,
    )


def _episodes(run_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]


def test_the_synth_target_builds_every_drift_type_and_magnitude(tmp_path: Path) -> None:
    streams = pytest.importorskip("model_observatory.inject_synthetics.streams")
    res = _run_synth(tmp_path)
    assert res.returncode == 0, f"make synth failed:\n{res.stdout}\n{res.stderr}"
    episodes = _episodes(tmp_path / "runs" / "demo")
    combos = {(ep["drift_type"], ep["magnitude"]) for ep in episodes}
    assert combos == {(t, m) for t in streams.DRIFT_TYPES for m in streams.MAGNITUDE_LEVELS}


def test_every_episode_lands_inside_the_stream_the_target_writes(tmp_path: Path) -> None:
    res = _run_synth(tmp_path)
    assert res.returncode == 0, res.stderr
    run_dir = tmp_path / "runs" / "demo"
    stream = np.load(run_dir / "stream.npy")
    for ep in _episodes(run_dir):
        assert 0 <= ep["t_start"] < ep["t_end"] <= len(stream), ep


def test_the_derived_default_is_the_length_the_plan_actually_consumes() -> None:
    streams = pytest.importorskip("model_observatory.inject_synthetics.streams")
    horizon = streams.plan_horizon()
    plan = streams.build_episode_plan("r", "s", horizon)
    assert len(plan) == len(streams.DRIFT_TYPES) * len(streams.MAGNITUDE_LEVELS)
    assert plan[-1].t_end <= horizon


def test_an_explicitly_short_horizon_is_still_rejected_with_the_number_it_needs() -> None:
    streams = pytest.importorskip("model_observatory.inject_synthetics.streams")
    with pytest.raises(ValueError) as exc:
        streams.build_episode_plan("r", "s", 50_000)
    assert str(streams.plan_horizon()) in str(exc.value)


def test_a_truncated_csv_is_reported_instead_of_silently_shortening_the_stream(tmp_path: Path) -> None:
    csv = tmp_path / "tiny.csv"
    csv.write_text("f0\n" + "\n".join("1.0" for _ in range(1000)), encoding="utf-8")
    pytest.importorskip("pandas")
    res = _run_synth(tmp_path, ["--csv", str(csv)])
    assert res.returncode != 0
    assert "usable rows" in res.stderr, res.stderr[-800:]


def test_the_documented_corpus_size_is_the_number_the_injector_can_produce() -> None:
    """The plan doc once gated on ">= 120 episodes (5 types x 3 magnitudes x 6 streams)" - 90.

    Nothing in the injector can exceed types x magnitudes x streams, so the gate was
    unsatisfiable, and the README repeated it as the headline corpus number.
    """
    streams = pytest.importorskip("model_observatory.inject_synthetics.streams")
    per_stream = len(streams.build_episode_plan("r", "s", streams.plan_horizon()))
    names = re.search(r"Place CSVs in \./data: (.+)", (REPO / "Makefile").read_text(encoding="utf-8"))
    assert names and ".csv" in names.group(1)
    n_streams = len(names.group(1).split())
    plan = (REPO / "docs" / "evaluation-plan.md").read_text(encoding="utf-8")
    documented = re.search(r"Target corpus size: (\d+) labeled episodes", plan)
    assert documented, "evaluation-plan.md lost the corpus-size line"
    assert int(documented.group(1)) == per_stream * n_streams == 90
