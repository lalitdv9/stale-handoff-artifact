"""T10 acceptance: the analysis package recovers known effects in simulation, and holds nominal
error on null data."""
import numpy as np
import pandas as pd

from analysis import stats


def simulate(n_fx=150, reps=8, beta_size=0.8, beta_iface=0.6, sd_fx=1.0, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    u = rng.normal(0, sd_fx, n_fx)                      # order-level heterogeneity
    for f in range(n_fx):
        for r in range(reps):
            log_size = rng.choice(np.log([2, 4, 9, 27]))
            iface = rng.integers(0, 2)
            eta = -2 + beta_size * (log_size - np.log(8)) + beta_iface * iface + u[f]
            rows.append(dict(fixture=f"f{f}", log_size=log_size, iface=iface, y=rng.random() < 1 / (1 + np.exp(-eta))))
    d = pd.DataFrame(rows)
    d["y"] = d["y"].astype(int)
    return d


def test_gee_recovers_direction_and_covers():
    d = simulate()
    out, _ = stats.gee_logit(d, "y ~ log_size + iface")
    # population-averaged coefficients are attenuated vs conditional ones, but direction and significance hold
    assert out.loc["log_size", "coef"] > 0 and out.loc["log_size", "p"] < 1e-3
    assert out.loc["iface", "coef"] > 0 and out.loc["iface", "p"] < 1e-2


def test_mixed_recovers_conditional_effect():
    d = simulate(seed=2)
    out, _ = stats.mixed_logit(d, "y ~ log_size + iface")
    assert 0.4 < out.loc["log_size", "coef"] < 1.3


def test_gee_null_type1():
    rej = 0
    for s in range(40):
        d = simulate(beta_size=0, beta_iface=0, seed=100 + s, n_fx=80, reps=6)
        out, _ = stats.gee_logit(d, "y ~ iface")
        rej += out.loc["iface", "p"] < 0.05
    assert rej <= 6          # ~5% of 40, generous


def test_bootstrap_tost_holm_i2():
    d = pd.DataFrame({"fixture": [f"f{i // 4}" for i in range(400)], "ok": [1] * 396 + [0] * 4})
    t = stats.tost_min_rate(d, "ok", n=500)
    assert t["equivalent"] and t["estimate"] == 0.99
    assert list(np.round(stats.holm([0.01, 0.04, 0.03]), 3)) == [0.03, 0.06, 0.06]
    assert stats.i2([0.5, 0.52, 0.48], [0.1, 0.1, 0.1])["I2"] == 0.0
    assert stats.i2([0.1, 1.5, -0.5], [0.1, 0.1, 0.1])["I2"] > 0.9
