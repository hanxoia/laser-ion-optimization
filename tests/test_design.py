"""Behaviour checks for covariance-aware batches and spatial validation."""

import numpy as np
import pandas as pd

from src import experiment as ex


def test_selecting_a_peak_discounts_its_neighbour_in_the_same_batch():
    # Sites 0 and 1 are near-duplicates. Only site 0 has a large predicted mean.
    cov = np.diag([1., 1., .8, .7, .6, .5])
    cov[0, 1] = cov[1, 0] = .99
    batch = ex.hybrid_batch(np.arange(6), np.array([4, 0, 0, 0, 0, 0]), cov)
    np.testing.assert_array_equal(batch, [0, 2, 3, 4, 5])


def test_hybrid_replay_queries_only_fresh_candidates_and_never_reads_future_labels():
    scan = ex.read_scan()
    x = scan[["z_um", "astig_um"]].to_numpy()
    x = (x - x.min(0)) / np.ptp(x, axis=0)
    pool, _ = ex.split()
    y = scan.energy_mev.to_numpy()
    paths = list(ex.trial(x, y, pool, 0, "hybrid"))
    for budget, (ids, _, _) in zip(ex.BUDGETS, paths, strict=True):
        assert len(set(ids)) == budget and set(ids) <= set(pool)

    # At 30 observations, all further labels including the 31st remain hidden.
    masked = np.arange(len(y), dtype=float) * 1e4
    first = paths[0][0]
    masked[first] = y[first]
    replay = ex.trial(x, masked, pool, 0, "hybrid")
    next(replay)
    np.testing.assert_array_equal(next(replay)[0], paths[1][0])


def test_spatial_folds_hold_out_whole_adjacent_columns_once_each():
    test_ids = []
    for pool, test in ex.spatial_splits().values():
        assert set(pool) == set(range(143)) - set(test)
        columns = np.unique(test % 13)
        assert len(columns) in (2, 3)
        assert np.all(np.diff(columns) == 1)
        assert not np.isin(pool % 13, columns).any()
        test_ids.extend(test)
    assert sorted(test_ids) == list(range(143))


def test_paired_comparison_matches_seeds_and_excludes_initial_hits():
    rows = pd.DataFrame([
        ("random", 1, 30, 0.2, 1), ("random", 2, 30, 0.3, 0),
        ("hybrid", 2, 30, 0.3, 0), ("hybrid", 1, 30, 0.2, 1),
        ("random", 1, 60, 0.2, 1), ("random", 2, 60, 0.4, 0),
        ("hybrid", 2, 60, 0.5, 1), ("hybrid", 1, 60, 0.3, 1),
    ], columns=["method", "seed", "budget", "mae", "hit"])
    result = ex.paired_summary(rows).query('method == "hybrid" and budget == 60').iloc[0]
    assert result.mae_wins == 0
    np.testing.assert_allclose(result.mae_delta, .1)
    assert result.initial_misses == 1 and result.new_hits == 1
