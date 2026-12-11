"""Behavior: episode window labels honor the grace rule (midpoint inside episode)."""

from model_observatory.inject_synthetics.ground_truth import Episode, episode_windows


def _ep(t_start=2000, t_end=8000):
    return Episode("run", "demo", "sudden", "f0", "medium", t_start, t_end)


def test_windows_before_grace_are_never_in_episode():
    # W=1000, stride=500: first window fully usable after grace=1W
    wins = episode_windows(_ep(t_start=2000, t_end=8000), window_size=1000, stride=500)
    assert all(w >= 4 for w in wins)  # midpoint >= t_start + grace*W


def test_windows_after_episode_end_not_included():
    wins = episode_windows(_ep(t_start=1000, t_end=2500), window_size=1000, stride=500)
    # window midpoint must be <= t_end=2500 -> starts at 1500 (mid 2000), 2000 (mid 2500)
    assert wins == {3, 4}


def test_plan_episodes_do_not_overlap():
    from model_observatory.inject_synthetics.streams import build_episode_plan

    eps = build_episode_plan(
        "r", "s", horizon=480_000, types=("sudden", "gradual"), magnitudes=("medium",)
    )
    spans = sorted((e.t_start, e.t_end) for e in eps)
    for (_, e1), (s2, _) in zip(spans, spans[1:], strict=False):
        assert e1 <= s2
