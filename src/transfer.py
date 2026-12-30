"""Transfer across observables, keeping decisions blind to unobserved labels."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .experiment import INPUT, posterior, read_scan, spatial_splits, split
from .study import paths


def responses():
    data = pd.read_csv(INPUT.with_name("responses.csv"), float_precision="round_trip")
    if not np.array_equal(data.pop("point_id"), np.arange(143)):
        raise ValueError("Wrong coordinate IDs")
    if list(data) != list("efgh") or not np.isfinite(data.values).all():
        raise ValueError("Need four complete maps")
    np.testing.assert_allclose(data.h, read_scan().energy_mev, atol=1e-13, rtol=0)
    return data


def calibrate(x, obs, values):
    """Fit a constrained blend by minimizing inner strip-balanced absolute error."""
    if len(obs) != len(values) or len(set(obs)) != len(obs) or not np.isfinite(values).all():
        raise ValueError("Need one revealed value for each distinct observation")
    ratios, weights = [], []
    for _, hidden in spatial_splits().values():
        val = np.isin(obs, hidden)
        if not val.any() or (~val).sum() < 2:
            continue
        pos = obs[~val]
        fit = values[~val]
        avg = fit.mean()
        # Query geometry is public. The inner fold never uses hidden outcomes.
        mean, _ = posterior(x, pos, fit)
        d = mean[obs[val]] - avg
        keep = abs(d) > 1e-12
        ratios.extend((values[val][keep] - avg)/d[keep])
        weights.extend(abs(d[keep]) / val.sum())
    if not weights:
        return 0.
    order = np.argsort(ratios)
    cumulative = np.cumsum(np.asarray(weights)[order])
    j = np.searchsorted(cumulative, cumulative[-1] / 2)
    return float(np.clip(ratios[order[j]], 0, 1))


def evaluate(panel, y, rule, partition, seed, x=None):
    if x is None:
        raw = read_scan()[["z_um", "astig_um"]].to_numpy()
        x = (raw - raw.min(0))/np.ptp(raw, axis=0)
    pool, test = split() if partition == "scattered" else spatial_splits()[partition]
    obs, mean, _, _ = list(paths(x, y, pool, seed, rule))[-1]
    alpha = calibrate(x, obs, y[obs])
    level = y[obs].mean()
    blended = level + alpha * (mean[test] - level)
    return dict(panel=panel, rule=rule, partition=partition, seed=seed, obs=len(obs),
                test=len(test), alpha=alpha, gp=abs(y[test]-mean[test]).mean(),
                constant=abs(y[test]-level).mean(), blend=abs(y[test]-blended).mean())


def tables():
    raw = read_scan()[["z_um", "astig_um"]].to_numpy()
    x = (raw - raw.min(0))/np.ptp(raw, axis=0)
    data = responses()
    with threadpool_limits(limits=1):
        rows = [evaluate(panel, data[panel].to_numpy(), rule, name, seed, x)
                for panel in data for rule in ["random", "ucb", "adaptive"]
                for name in ["scattered", *spatial_splits()] for seed in range(20)]
    trials = pd.DataFrame(rows)
    trials["difference"] = trials.blend - trials.gp
    trials["won"] = trials.difference < -1e-12
    blocked = trials.loc[trials.partition != "scattered"].assign(partition="blocked")
    metrics = ["gp", "constant", "blend", "alpha", "difference", "won"]
    groups = ["panel", "rule", "partition"]
    summary = pd.concat([trials, blocked]).groupby(groups, as_index=False)[metrics].mean()
    return dict(summary=summary, trials=trials)


if __name__ == "__main__":
    from .export import transfer
    transfer(tables, ('trials',))
