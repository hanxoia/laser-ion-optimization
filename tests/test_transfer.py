from pathlib import Path
import numpy as np
from src.transfer import responses
from src.experiment import read_scan


def test_last_buffer_matches_all_original_proton_values():
    data = responses()
    np.testing.assert_allclose(data["h"], read_scan().energy_mev, atol=1e-12)
    assert data.shape == (143, 4)
    assert np.isfinite(data.values).all()


def test_adaptation_never_reads_the_hidden_band():
    from src.transfer import calibrate
    from src.experiment import spatial_splits
    x = read_scan()[["z_um", "astig_um"]].to_numpy()
    x = (x-x.min(0))/np.ptp(x, axis=0)
    y = responses().e.to_numpy()
    pool, test = spatial_splits()["Z4"]
    obs = pool[::2]
    a = calibrate(x, obs, y[obs])
    y[test] = 1e7
    b = calibrate(x, obs, y[obs])
    assert 0 <= a <= 1 and a == b
    assert calibrate(x, obs, np.ones(len(obs))) == 0.


def test_same_observations_and_uncalibrated_baseline_as_first_replay():
    from src.transfer import evaluate
    result = evaluate("h", responses().h.to_numpy(), "random", "scattered", 0)
    import csv
    with (Path(__file__).resolve().parents[1] / "docs/results/runs.csv").open() as f:
        original = next(r for r in csv.DictReader(f) if r["seed"] == "0"
                        and r["budget"] == "60" and r["method"] == "random")
    np.testing.assert_allclose(result["gp"], float(original["mae"]))
    assert result["obs"] == 60 and result["test"] == 29


def test_independent_result_check_does_not_accept_broken_scores(tmp_path):
    from src.export import verify_table
    p = tmp_path / "reference.csv"
    q = tmp_path / "computed.csv"
    p.write_text("case,mae\nforward,0.10000\n")
    q.write_text("case,mae\nforward,0.1000000001\n")
    verify_table(p, q)
    for bad in ["case,mae\nforward,0.25\n", "case,mae\nreverse,0.1\n", "case,mae\n"]:
        q.write_text(bad)
        with np.testing.assert_raises(ValueError):
            verify_table(p, q)
