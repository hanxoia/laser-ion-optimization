"""Separate the policy's partial observations from full-grid offline scoring."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern
from threadpoolctl import threadpool_limits

INPUT = Path(__file__).resolve().parents[1] / "data" / "scan.csv"
METHODS = ("random", "uncertainty", "ucb", "hybrid")
BUDGETS = range(30, 91, 5)
N_TRIALS = 20
SPLIT_SEED = 2026
ALPHA = 0.1


def ranked_candidates(available, score):
    """Break near-ties on the symmetric lattice by stable coordinate ID."""
    rank = np.lexsort((available, -np.round(score[available], 12)))
    return available[rank]


def hybrid_batch(available, mean, cov, noise=ALPHA, ucb_count=1):
    """Condition after each UCB or integrated-variance pick, without labels.

    Covariance and the diagonal noise variance must have the same units. The
    design measure assigns equal weight to each of the 143 known coordinates.
    """
    if not 1 <= ucb_count <= 5:
        raise ValueError("UCB quota must be 1..5")
    if len(available) < 5:
        raise ValueError("Need at least five choices")
    score = mean + 2 * np.sqrt(np.maximum(0, np.diag(cov)))
    batch = []
    for _ in range(5):
        chosen = ranked_candidates(available, score)[0]
        batch.append(chosen)
        if len(batch) == 5:
            break
        available = available[available != chosen]
        # Condition the latent covariance only. No new mean or label is needed.
        column = cov[:, chosen]
        cov = cov - np.outer(column, column) / (cov[chosen, chosen] + noise)
        if len(batch) < ucb_count:
            score = mean + 2 * np.sqrt(np.maximum(0, np.diag(cov)))
        else:
            score = np.sum(cov ** 2, axis=0) / (np.diag(cov) + noise)
    return np.asarray(batch)


def read_scan(path=INPUT):
    scan = pd.read_csv(path).sort_values("point_id").reset_index(drop=True)
    cols = ["point_id", "z_um", "astig_um", "energy_mev"]
    if list(scan.columns) != cols or not np.array_equal(scan.point_id, np.arange(143)):
        raise ValueError("Expected unique IDs 0..142 and the four survey columns")
    if not np.isfinite(scan.to_numpy(dtype=float)).all() or (scan.energy_mev < 0).any():
        raise ValueError("Missing, nonfinite or negative energy data")
    z, a = np.meshgrid(np.round(np.linspace(-200, 200, 13), 1),
                       np.round(np.linspace(-2, 2, 11), 1))
    if not np.array_equal(scan[cols[1:3]].to_numpy(), np.c_[z.ravel(), a.ravel()]):
        raise ValueError("Each point ID must map to its unique archived coordinate")
    return scan


def split():
    """Coordinates only. A fixed held-out set for every budget, method and seed."""
    ids = np.arange(143)
    test = np.sort(np.random.default_rng(SPLIT_SEED).choice(ids, size=29, replace=False))
    pool = np.setdiff1d(ids, test)
    return pool, test


def spatial_splits():
    """Five contiguous test strips, symmetric in target position, defined by IDs."""
    ids = np.arange(143)
    result = {}
    for i, columns in enumerate(np.split(np.arange(13), [3, 5, 8, 10]), 1):
        mask = np.isin(ids % 13, columns)
        result[f"Z{i}"] = (ids[~mask], ids[mask])
    return result


def posterior(x, observed, values, *, full_cov=False):
    """Only known labels enter the fit. x includes all known grid coordinates."""
    gp = GaussianProcessRegressor(
        kernel=Matern(length_scale=[0.16, 0.25], nu=1.5),
        normalize_y=True, alpha=ALPHA, optimizer=None,
    )
    gp.fit(x[observed], values)
    return gp.predict(x, return_std=not full_cov, return_cov=full_cov)


def acquire(method, available, mean, std, rng):
    """Select a batch without observing any of its outcomes or the holdout labels."""
    if method == "random":
        return rng.choice(available, 5, replace=False)
    if method == "uncertainty":
        score = std
    elif method == "ucb":
        score = mean + 2 * std
    else:
        raise ValueError(f"Unknown rule {method}")
    return ranked_candidates(available, score)[:5]


def trial(x, y, pool, seed, method):
    """Yield one replay path. Label queries are confined to previously chosen IDs."""
    rng = np.random.default_rng(seed)
    observed = rng.choice(pool, 30, replace=False)
    for budget in BUDGETS:
        labels = y[observed]
        if method == "hybrid":
            mean, cov = posterior(x, observed, labels, full_cov=True)
            std = np.sqrt(np.maximum(0, np.diag(cov)))
        else:
            mean, std = posterior(x, observed, labels)
        yield observed, mean, std
        if budget != BUDGETS[-1]:
            available = np.setdiff1d(pool, observed)
            if method == "hybrid":
                # sklearn returns covariance in MeV², but alpha is standardized.
                scale = labels.std() or 1.
                batch = hybrid_batch(available, mean, cov, ALPHA * scale ** 2)
            else:
                batch = acquire(method, available, mean, std, rng)
            observed = np.concatenate((observed, batch))


def evaluate(y, pool, test, observed, mean, std):
    """The full pool maximum and hidden test outcomes enter scoring only."""
    err = mean[test] - y[test]
    best = y[observed].max()
    return {
        "mae": np.abs(err).mean(),
        "rmse": np.sqrt(np.mean(err ** 2)),
        "max_error": np.abs(err).max(),
        "mean_baseline_mae": np.abs(y[observed].mean() - y[test]).mean(),
        "mean_std": std[test].mean(),
        "best_seen": best,
        "gap": y[pool].max() - best,
        "hit": int(best == y[pool].max()),
    }


def summarize(runs):
    records = []
    for (method, budget), block in runs.groupby(["method", "budget"], sort=False):
        row = dict(method=method, budget=budget, trials=len(block), hit_rate=block.hit.mean())
        for key in ("mae", "rmse", "max_error", "mean_baseline_mae", "mean_std", "best_seen", "gap"):
            row[key] = block[key].mean()
            row[key + "_sd"] = block[key].std(ddof=1)
        records.append(row)
    return pd.DataFrame(records)


def paired_summary(runs):
    """One split at a time. Align comparisons by start, never by row order."""
    baseline = runs.loc[runs.method == "random", ["seed", "budget", "mae"]]
    initial = baseline.budget.min()
    missed = runs.loc[(runs.budget == initial) & (runs.hit == 0), ["method", "seed"]]
    paired = runs.merge(baseline.rename(columns={"mae": "reference"}),
                        on=["seed", "budget"], how="left", validate="many_to_one")
    if paired.reference.isna().any():
        raise ValueError("Missing random reference for a paired budget")
    paired = paired.merge(missed.assign(eligible=True), on=["method", "seed"],
                          how="left", validate="many_to_one")
    paired["mae_delta"] = paired.mae - paired.reference
    paired["won"] = paired.mae_delta < -1e-12
    paired["recovered"] = paired.eligible.notna() & (paired.hit == 1)
    return paired.groupby(["method", "budget"], sort=False, as_index=False).agg(
        trials=("seed", "size"), mae=("mae", "mean"), mae_delta=("mae_delta", "mean"),
        mae_wins=("won", "sum"), hits=("hit", "sum"), initial_misses=("eligible", "count"),
        new_hits=("recovered", "sum"),
    )


def _replay(scan, pool, test):
    coords = scan[["z_um", "astig_um"]].to_numpy()
    x = (coords - coords.min(axis=0)) / np.ptp(coords, axis=0)
    y = scan.energy_mev.to_numpy()
    partition = scan[["point_id", "z_um", "astig_um"]].copy()
    partition["role"] = np.where(scan.point_id.isin(test), "test", "pool")
    rows, paths, grids = [], [], []
    with threadpool_limits(limits=1):
        for seed in range(N_TRIALS):
            for method in METHODS:
                for obs, mean, std in trial(x, y, pool, seed, method):
                    key = dict(seed=seed, method=method, budget=len(obs))
                    rows.append({**key, **evaluate(y, pool, test, obs, mean, std)})
                    batch = obs if len(obs) == 30 else obs[-5:]
                    paths.extend({**key, "point_id": int(i)} for i in batch)
                    if seed == 0:
                        # The example path is fixed in advance. Scores always use all 20 trials.
                        status = np.where(scan.point_id.isin(obs), "seen", partition.role)
                        grids.append(scan.assign(**key, status=status, pred_mev=mean,
                                                 std_mev=std, abs_error_mev=np.abs(y - mean)))
    runs = pd.DataFrame(rows)
    return {"runs": runs, "trace": pd.DataFrame(paths), "split": partition,
            "summary": summarize(runs), "grid": pd.concat(grids, ignore_index=True)}


def benchmark(scan):
    """Preserve the scattered holdout as a reference, then change only the split."""
    tables = _replay(scan, *split())
    pairs = [paired_summary(tables["runs"]).assign(split="scattered")]
    blocked = {name: [] for name in tables}
    for name, (pool, test) in spatial_splits().items():
        replay = _replay(scan, pool, test)
        pairs.append(paired_summary(replay["runs"]).assign(split=name))
        for kind, frames in blocked.items():
            frames.append(replay[kind].assign(split=name))
    for kind, frames in blocked.items():
        tables[f"blocked_{kind}"] = pd.concat(frames, ignore_index=True)
    tables["paired"] = pd.concat(pairs, ignore_index=True)
    return tables
