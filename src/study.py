"""Paired budget curves on the archived map and controlled synthetic objectives."""

import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import qmc
from sklearn.gaussian_process.kernels import Matern
from threadpoolctl import threadpool_limits

from .experiment import ALPHA, hybrid_batch, ranked_candidates, read_scan, spatial_splits, split

RULES = ("random", "lhs", "uncertainty", "ucb", "ei", "thompson",
         "hybrid", "fixed3", "adaptive")


def improvement(mean, std, best):
    """Expected positive improvement, including a degenerate posterior."""
    gap = mean - best
    z = np.divide(gap, std, out=np.zeros_like(gap, dtype=float), where=std > 0)
    ei = gap * ndtr(z) + std * np.exp(-.5 * z**2) / np.sqrt(2 * np.pi)
    return np.where(std > 0, ei, np.maximum(gap, 0))


def quota(top_ei, rms_std, budget):
    """Reserve at least one UCB slot. Increase its share late if EI remains large."""
    pressure = 1 + (budget - 30) / 25
    ratio = np.clip(pressure * top_ei / max(rms_std, 1e-12), 0., 1.)
    return 1 + int(np.floor(4 * ratio))


def draw_batch(method, x, available, mean, cov, labels, rng):
    std = np.sqrt(np.maximum(0, np.diag(cov)))
    ei = improvement(mean, std, max(labels))
    if method in ("hybrid", "fixed3", "adaptive"):
        k = {"hybrid": 1, "fixed3": 3}.get(method)
        if k is None:
            k = quota(max(ei[available]), np.sqrt(np.mean(std[available]**2)), len(labels))
        noise = ALPHA * (labels.std() or 1.) ** 2
        return hybrid_batch(available, mean, cov, noise, k), k
    if method == "random":
        return rng.choice(available, 5, replace=False), 0
    if method in ("thompson", "lhs"):
        if method == "thompson":
            factor = np.linalg.cholesky(cov + np.eye(len(mean)) * 1e-12)
            scores = mean + rng.normal(size=(5, len(mean))) @ factor.T
        else:
            points = qmc.LatinHypercube(d=x.shape[1], seed=int(rng.integers(2**31))).random(5)
            scores = -np.linalg.norm(x - points[:, None, :], axis=2)
        picks = []
        for score in scores:
            j = ranked_candidates(available, score)[0]
            available = available[available != j]
            picks.append(j)
        return np.array(picks), 0
    score = {"uncertainty": std, "ucb": mean + 2 * std, "ei": ei}[method]
    return ranked_candidates(available, score)[:5], 5 if method == "ucb" else 0


def paths(x, feedback, pool, seed, method):
    """Only query previously selected IDs. No full-map scores enter this generator."""
    from .experiment import posterior
    from sklearn.gaussian_process import GaussianProcessRegressor

    if method not in RULES or len(np.unique(pool)) != len(pool) or len(pool) < 60:
        raise ValueError("Unknown policy, duplicate IDs or insufficient choices")
    rng = np.random.default_rng(seed)
    obs = rng.choice(pool, 30, replace=False)
    last_quota = 0
    for budget in range(30, 61, 5):
        labels = feedback[obs]
        if x.shape[1] == 2:
            mean, cov = posterior(x, obs, labels, full_cov=True)
        else:
            gp = GaussianProcessRegressor(kernel=Matern(length_scale=0.25, nu=1.5),
                                          normalize_y=True, alpha=ALPHA, optimizer=None)
            mean, cov = gp.fit(x[obs], labels).predict(x, return_cov=True)
        yield obs, mean, np.sqrt(np.maximum(cov.diagonal(), 0)), last_quota
        if budget < 60:
            batch, last_quota = draw_batch(method, x, np.setdiff1d(pool, obs), mean,
                                          cov, labels, rng)
            obs = np.r_[obs, batch]


def scenarios():
    """Synthetic objectives use a fixed domain and score clean values, even under noise."""
    scan = read_scan()
    x = scan[["z_um", "astig_um"]].to_numpy()
    x = (x - x.min(0)) / np.ptp(x, axis=0)
    y = scan.energy_mev.to_numpy()
    for name, (pool, test) in {"scattered": split(), **spatial_splits()}.items():
        yield name, x, y, pool, test, 0.
    u, v = x.T
    a, b = 15*u - 5, 15*v
    branin = (b - 5.1*a**2/(4*np.pi**2) + 5*a/np.pi - 6)**2
    branin += 10*(1 - 1/(8*np.pi))*np.cos(a) + 10
    yield "Branin", x, -branin / 100, *split(), 0.
    xyz = np.random.default_rng(72).uniform(size=(143, 3))
    twin = (np.exp(-np.sum((xyz - [.28, .7, .4])**2, axis=1)/.08)
            + 1.4*np.exp(-np.sum((xyz - [.75, .3, .65])**2, axis=1)/.025))
    yield "Twin", xyz, twin, *split(), 0.
    yield "Noisy", xyz, twin, *split(), .08


def replay(case, methods=RULES, seeds=20):
    name, x, y, pool, test, noise = case
    peak = y[pool].max()
    rows = []
    for seed in range(seeds):
        feedback = y + noise * np.random.default_rng(500 + seed).normal(size=len(y))
        for method in methods:
            for obs, mean, std, k in paths(x, feedback, pool, seed, method):
                err = abs(mean[test] - y[test])
                if len(obs) == 30:
                    initial_hit = float(peak == y[obs].max())
                best = obs[np.argmax(feedback[obs])]
                rows.append(dict(scenario=name, method=method, seed=seed, budget=len(obs),
                                 mae=err.mean(), constant=abs(feedback[obs].mean() - y[test]).mean(),
                                 coverage=(err <= 1.96*std[test]).mean(),
                                 gap=peak-y[best], hit=int(peak == y[best]),
                                 cumulative=(peak - y[obs]).sum(), start_hit=initial_hit,
                                 new_hit=(1-initial_hit)*int(peak == y[best]), ucb_slots=k,
                                 batch=" ".join(str(j) for j in
                                                (obs if len(obs) == 30 else obs[-5:]))))
    return pd.DataFrame(rows)


def paired(runs):
    """Conditional on the map, bootstrap paired seed differences from random."""
    rows = []
    for (scenario, budget), block in runs.groupby(["scenario", "budget"]):
        values = block.pivot(index="seed", columns="method", values="mae")
        if "random" not in values or values.isna().any().any():
            raise ValueError("Missing paired start")
        diff = values.subtract(values["random"], axis=0)
        starts = np.random.default_rng(7).integers(len(diff), size=(2000, len(diff)))
        for method, series in diff.items():
            bootstrap = series.to_numpy()[starts].mean(1)
            low, high = np.quantile(bootstrap, [.025, .975])
            rows.append(dict(scenario=scenario, budget=budget, method=method,
                             difference=series.mean(), low=low, high=high))
    return pd.DataFrame(rows)


def conditional_rates(runs):
    """Compute within-partition ratios first, then average the strip rates."""
    keys = ["scenario", "method", "budget"]
    counts = runs.groupby(keys, as_index=False).agg(
        found=("new_hit", "sum"), initial=("start_hit", "sum"), trials=("start_hit", "size"))
    if (counts.initial >= counts.trials).any():
        raise ValueError("No eligible starts for the conditional rate")
    counts["new_hit_rate"] = counts.found / (counts.trials - counts.initial)
    strips = counts[counts.scenario.str.startswith("Z")].assign(scenario="blocked")
    avg = strips.groupby(keys, as_index=False).new_hit_rate.mean()
    return pd.concat([counts[keys + ["new_hit_rate"]], avg], ignore_index=True)


def tables():
    with threadpool_limits(limits=1):
        runs = pd.concat([replay(case) for case in scenarios()], ignore_index=True)
    keys = ["scenario", "method", "budget"]
    # Aggregate the five correlated partitions inside each seed before bootstrapping.
    z = runs[runs.scenario.str.startswith("Z")].assign(scenario="blocked")
    z = z.groupby(keys + ["seed"], as_index=False).mean(numeric_only=True)
    all_runs = pd.concat([runs, z], ignore_index=True)
    stats = all_runs.groupby(keys, as_index=False).mean(numeric_only=True).drop(columns="seed")
    stats = stats.drop(columns="new_hit").merge(conditional_rates(runs), on=keys,
                                                  validate="1:1")
    return dict(paths=runs, policies=stats.merge(paired(all_runs), on=keys, validate="1:1"))


if __name__ == "__main__":
    from .export import run
    run(tables)
