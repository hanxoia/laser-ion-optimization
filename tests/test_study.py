import numpy as np
import pandas as pd
import pytest

from src.study import improvement


def test_expected_improvement_matches_exact_cases():
    result = improvement(np.array([2., 1., 0., 1.]), np.array([0., 0., 0., 1.]), 1.)
    np.testing.assert_allclose(result, [1., 0., 0., 0.3989422804])


def test_adaptive_quota_rises_with_reward_and_remaining_budget_pressure():
    from src.study import quota
    assert quota(0., 1., 30) == 1
    assert quota(0.3, 1., 55) > quota(0.3, 1., 30)
    assert quota(3., 1., 55) == 5
    assert quota(3., 0., 55) == 5


def test_paired_paths_stay_inside_pool_and_never_read_future_feedback():
    from src.study import paths, RULES
    x = np.random.default_rng(33).uniform(size=(80, 2))
    y = np.sin(x[:, 0])
    pool = np.arange(70)
    initial = None
    for method in RULES:
        a = list(paths(x, y, pool, 4, method))
        if initial is None:
            initial = a[0][0]
        np.testing.assert_array_equal(initial, a[0][0])
        assert len(a) == 7 and len(set(a[-1][0])) == 60
        assert max(a[-1][0]) < 70
        # Invalidate every point not yet sampled, including the full holdout.
        altered = np.full(len(y), 1e6)
        observed = a[1][0]
        altered[observed] = y[observed]
        it = paths(x, altered, pool, 4, method)
        next(it)
        next(it)
        np.testing.assert_array_equal(next(it)[0], a[2][0])


def test_fixed_policy_reproduces_archived_trajectory_and_naive_predictor():
    from src.study import scenarios, replay
    from src.experiment import INPUT
    case = next(scenarios())
    runs = replay(case, ("hybrid",), seeds=1)
    ref = pd.read_csv(INPUT.parents[1] / "docs/results/runs.csv")
    ref = ref[(ref.method == "hybrid") & (ref.seed == 0) & (ref.budget <= 60)]
    np.testing.assert_allclose(runs.mae, ref.mae, atol=1e-8)
    np.testing.assert_allclose(runs.constant, ref.mean_baseline_mae, atol=1e-8)
    assert (np.diff(runs.cumulative) >= -1e-10).all()


def test_paired_interval_respects_equal_seed_references_and_missing_starts():
    from src.study import paired
    sample = pd.DataFrame([
        dict(scenario="S", method=method, budget=35, seed=i, mae=i+1+delta)
        for method, delta in (("adaptive", .5), ("random", 0)) for i in range(4)])
    out = paired(sample.sample(frac=1., random_state=3))
    assert out.loc[out.method == "adaptive", "low"].item() == pytest.approx(.5)
    with pytest.raises(ValueError):
        paired(sample.iloc[:-1])


def test_offline_export_matches_the_numeric_record(tmp_path):
    import csv
    from src.export import publish
    publish({"sample": [{"trial": 4, "value": 0.125}]}, tmp_path)
    with (tmp_path / "sample.csv").open() as f:
        assert list(csv.DictReader(f)) == [{"trial": "4", "value": "0.125"}]
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert '"value":0.125' in html and "@@TABLES@@" not in html


def test_conditional_hits_weight_each_strip_equally_after_exclusions():
    from src.study import conditional_rates
    # A: 1/1, B: 0/2. The strip average is 1/2, pooled 1/3.
    runs = pd.DataFrame(dict(scenario=["Z1", "Z1", "Z2", "Z2"],
                             method="ei", budget=45, start_hit=[1, 0, 0, 0],
                             new_hit=[0, 1, 0, 0]))
    rates = conditional_rates(runs)
    assert rates.loc[rates.scenario == "blocked", "new_hit_rate"].item() == .5
