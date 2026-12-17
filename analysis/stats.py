"""Order-clustered inference (PROPOSAL A4). The unit is the source order (fixture); repeated
draws, menus, interfaces and models of one order are correlated.

- gee_logit: population-averaged logistic GEE, exchangeable working correlation clustered by
  fixture, robust (sandwich) SEs. Primary test for H1-H4, H9.
- mixed_logit: Bayesian mixed GLM (variational), random intercept per fixture. Robustness check.
- cluster_bootstrap: percentile CI for any statistic, resampling fixtures with replacement.
- tost_min_rate: equivalence (non-inferiority) test that a rate is >= bound - margin (H5).
- holm: Holm step-down adjustment within an RQ.
- i2: heterogeneity of log-odds effects across replications/domains (H8).
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats


def gee_logit(df, formula, cluster="fixture"):
    m = smf.gee(formula, groups=df[cluster], data=df, family=sm.families.Binomial(),
                cov_struct=sm.cov_struct.Exchangeable())
    r = m.fit()
    out = pd.DataFrame({"coef": r.params, "se": r.bse, "z": r.tvalues, "p": r.pvalues,
                        "ci_lo": r.conf_int()[0], "ci_hi": r.conf_int()[1]})
    out["odds_ratio"] = np.exp(out["coef"])
    return out, r


def mixed_logit(df, formula, cluster="fixture"):
    from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
    m = BinomialBayesMixedGLM.from_formula(formula, {"fx": f"0 + C({cluster})"}, df)
    r = m.fit_vb()
    return pd.DataFrame({"coef": r.fe_mean, "sd": r.fe_sd}, index=m.exog_names), r


def cluster_bootstrap(df, stat, cluster="fixture", n=2000, seed=0, alpha=0.05):
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(cluster)}
    keys = np.array(list(groups))
    point = stat(df)
    boots = []
    for _ in range(n):
        pick = rng.choice(keys, size=len(keys), replace=True)
        boots.append(stat(pd.concat([groups[k] for k in pick], ignore_index=True)))
    lo, hi = np.nanpercentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"estimate": point, "ci_lo": lo, "ci_hi": hi, "n_clusters": len(keys)}


def tost_min_rate(df, col, bound=0.95, margin=0.05, cluster="fixture", n=4000, seed=0, alpha=0.05):
    """Non-inferiority: reject H0 (rate <= bound - margin) if the one-sided (1-alpha) cluster-bootstrap
    lower bound exceeds bound - margin."""
    r = cluster_bootstrap(df, lambda d: d[col].mean(), cluster, n, seed, alpha=2 * alpha)
    return {**r, "threshold": bound - margin, "equivalent": r["ci_lo"] > bound - margin}


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def i2(effects, ses):
    e, s = np.asarray(effects, float), np.asarray(ses, float)
    w = 1 / s ** 2
    pooled = np.sum(w * e) / np.sum(w)
    q = np.sum(w * (e - pooled) ** 2)
    k = len(e)
    return {"pooled": pooled, "pooled_se": np.sqrt(1 / np.sum(w)), "Q": q, "df": k - 1,
            "p_Q": 1 - stats.chi2.cdf(q, k - 1) if k > 1 else np.nan,
            "I2": max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0}
