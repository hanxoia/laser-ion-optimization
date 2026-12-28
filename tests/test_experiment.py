"""Regression, policy isolation and reporting checks on the public scan."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import experiment as ex
from src.prepare import export
from src.report import render


@pytest.fixture(scope="module")
def scan():
    return ex.read_scan()


@pytest.fixture(scope="module")
def tables(scan):
    return ex.benchmark(scan)


def test_static_input_integrity(scan):
    assert hashlib.sha256(ex.INPUT.read_bytes()).hexdigest() == (
        "0931699c8e017665fc04b93782a3f50588ac573ca264cc880bd2e3a6b545fc2a"
    )
    assert len(scan) == 143
    assert scan.energy_mev.iloc[0] == pytest.approx(0.552992992993)
    assert scan.energy_mev.iloc[43] == pytest.approx(2.220340, abs=1e-6)
    with pytest.raises(ValueError, match="snapshot"):
        export(b"unexpected file")


@pytest.mark.parametrize("column,value", [
    ("point_id", 1), ("energy_mev", -1), ("energy_mev", np.nan), ("z_um", 0), ("astig_um", 9),
])
def test_malformed_input(tmp_path, scan, column, value):
    rows = scan.copy()
    rows.loc[0, column] = value
    file = tmp_path / "malformed.csv"
    rows.to_csv(file, index=False)
    with pytest.raises(ValueError):
        ex.read_scan(file)


def test_partitions_and_paired_paths(tables):
    pool, test = ex.split()
    assert len(pool) == 114 and len(test) == 29 and not set(pool) & set(test)
    trace = tables["trace"]
    assert len(trace) == 20 * 4 * 90
    assert set(trace.point_id).isdisjoint(test)
    assert not trace.duplicated(["seed", "method", "point_id"]).any()
    for _, group in trace.groupby("seed"):
        starts = group[group.budget == 30].groupby("method").point_id.apply(tuple)
        assert len(set(starts)) == 1 and len(starts.iloc[0]) == 30
        assert group[group.budget > 30].groupby(["budget", "method"]).size().eq(5).all()


@pytest.mark.parametrize("method", ex.METHODS)
def test_changing_hidden_labels_does_not_change_path(scan, method):
    pool, test = ex.split()
    x = scan[["z_um", "astig_um"]].to_numpy()
    x = (x - x.min(0)) / np.ptp(x, axis=0)
    y = scan.energy_mev.to_numpy()
    observed, mean, std = list(ex.trial(x, y, pool, 2, method))[-1]
    changed = y.copy()
    changed[test] += 500
    changed[np.setdiff1d(pool, observed)] = -25
    new_ids, new_mean, new_std = list(ex.trial(x, changed, pool, 2, method))[-1]
    np.testing.assert_array_equal(observed, new_ids)
    np.testing.assert_allclose(mean, new_mean)
    np.testing.assert_allclose(std, new_std)


def test_scores_use_separate_domains():
    y = np.array([1., 3., 8., 12.])
    row = ex.evaluate(y, np.array([0, 1]), np.array([2, 3]), np.array([0]),
                      np.array([1., 0., 8., 8.]), np.ones(4))
    assert row["mae"] == 2 and row["rmse"] == pytest.approx(np.sqrt(8))
    assert row["gap"] == 2 and row["hit"] == 0


def test_learning_curves(tables):
    runs, summary = tables["runs"], tables["summary"]
    assert len(runs) == 1040 and len(summary) == 52
    assert np.isfinite(runs.select_dtypes("number")).all().all()
    assert not runs.duplicated(["seed", "method", "budget"]).any()
    assert (runs.groupby(["seed", "method"]).gap.diff().dropna() <= 0).all()
    actual = summary[summary.budget == 60].set_index("method").loc[list(ex.METHODS)]
    np.testing.assert_allclose(actual.mae, [.26332148, .24175335, .28698039, .24717], atol=5e-6)
    np.testing.assert_allclose(actual.hit_rate, [.55, .7, 1, 1])
    published = pd.read_csv(Path(__file__).parents[1] / "docs/results/summary.csv")
    pd.testing.assert_frame_equal(summary, published, atol=1e-7, rtol=1e-6)


def test_spatial_replay_has_paired_starts_and_scores_only_its_own_pool(tables, scan):
    paths = tables["blocked_trace"]
    runs = tables["blocked_runs"]
    assert len(paths) == 5 * 20 * 4 * 90
    assert len(runs) == 5 * 20 * 4 * 13
    assert not paths.duplicated(["split", "seed", "method", "point_id"]).any()
    starts = paths[paths.budget == 30].groupby(["split", "seed", "method"]).point_id.apply(tuple)
    assert starts.groupby(level=[0, 1]).nunique().eq(1).all()
    for name, (pool, held_out) in ex.spatial_splits().items():
        assert set(paths.loc[paths.split == name, "point_id"]).isdisjoint(held_out)
        subset = runs[runs.split == name]
        np.testing.assert_allclose(subset.gap + subset.best_seen, scan.energy_mev.iloc[pool].max())
    paired = tables["paired"]
    assert len(paired) == 6 * 4 * 13
    assert (paired.new_hits <= paired.initial_misses).all()
    assert paired.loc[paired.budget == 30, "mae_wins"].eq(0).all()


def test_render_offline(scan, tables, tmp_path):
    render(scan, tables, tmp_path)
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "__PAYLOAD__" not in html and "<script src=" not in html
    assert all((tmp_path / path).stat().st_size > 1000
               for path in ["maps.png", "curves.png", "regions.png"])
    payload = json.loads(html.split("const datasets=")[1].split(";")[0])
    assert set(payload) == {"scattered", "Z1", "Z2", "Z3", "Z4", "Z5"}
    for name, case in payload.items():
        assert len(case["test"]) in (22, 29, 33)
        for method in ex.METHODS:
            assert len(case["maps"][method]) == len(ex.BUDGETS)
            for frame in case["maps"][method]:
                assert set(frame["seen"]).isdisjoint(case["test"])
    assert 98 in payload["Z3"]["test"]  # Full-map optimum is ineligible in this split.
    assert payload["Z5"]["pairs"]["hybrid"][6]["mae_wins"] == 2
