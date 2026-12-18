"""Firm-disjoint and walk-forward valuation experiments."""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .evaluation import PEER_EST, boot_mdae_diff, evaluate
from .sensitivity import feature_comparison, fold_comparison, history_comparison
from .neighbors import (
    FIN, FN_F, HY_F, K_GRID, KSIC_F, TEXT_F, peer_features, relative, year_similarity,
)

TEST_YEARS = range(2021, 2026)
MODELS = {
    "FIN": FIN,
    "FIN+KSIC": FIN + KSIC_F,
    "TEXT": TEXT_F,
    "FIN+TEXT": FIN + TEXT_F,
    "FIN+TEXT+KSIC": FIN + TEXT_F + KSIC_F,
    "FINNB": FN_F,
    "FIN+FINNB": FIN + FN_F,
    "FIN+HYB": FIN + HY_F,
}
PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=30, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=5, verbose=-1, n_jobs=2)
SEEDS = [0, 1, 2]


def fit_predict(tr, te, cols, explain=False):
    preds, contribs = [], []
    for s in SEEDS:
        m = lgb.LGBMRegressor(random_state=s, **PARAMS)
        m.fit(tr[cols], tr["y"])
        preds.append(m.predict(te[cols]))
        if explain:
            contribs.append(m.predict(te[cols], pred_contrib=True)[:, :-1])
    return np.mean(preds, axis=0), np.mean(contribs, axis=0) if explain else None


def joint_predictions(tr, test, years):
    """Hold out the firm for every year and train strictly before each test FY."""
    rows = []
    assert not set(tr.stock_code).intersection(test.stock_code)
    for t in years:
        earlier = tr[tr.fy < t]
        later = test[test.fy == t]
        if later.empty:
            continue
        if earlier.empty or earlier.F.max() >= later.F.min():
            raise ValueError(f"FY{t} 학습 시점 오류")
        out = later[["stock_code", "fy", "log_q"]].copy()
        for model in ["FIN", "FIN+TEXT", "FIN+TEXT+KSIC"]:
            y, _ = fit_predict(earlier, later, MODELS[model])
            out[model] = y + later.pool_med.values
        rows.append(out)
    return rows


def run(f, output):
    sims = year_similarity(f)
    rng = np.random.default_rng(42)
    all_rows = f.index.values
    shap_store = []

    # ---------------- split 1: cold start (firm-disjoint 5-fold)
    gkf = GroupKFold(n_splits=5)
    cs_pred, joint = [], []
    for fold, (tr_i, te_i) in enumerate(gkf.split(f, groups=f["stock_code"])):
        print(f"기업 분리 검증 {fold + 1}/5", flush=True)
        pool = np.zeros(len(f), bool)
        pool[tr_i] = True
        Ftr = peer_features(f, sims, pool, all_rows[tr_i], rng)
        Fte = peer_features(f, sims, pool, all_rows[te_i], rng, k_grid=K_GRID)
        tr = f.join(relative(Ftr), how="inner")
        te = f.join(Fte, how="inner")
        te_rel = relative(Fte)
        te_m = f.join(te_rel, how="inner")
        tr["y"] = tr["log_q"] - tr["pool_med"]
        out = te[["stock_code", "fy", "log_q"] + list(Fte.columns)].copy()
        for name, cols in MODELS.items():
            p, c = fit_predict(tr, te_m, cols, explain=name == "FIN+TEXT+KSIC")
            out[name] = p + te_m["pool_med"].values
            if c is not None:
                shap_store.append(pd.DataFrame(c, columns=cols))
        # Training and validation pools both exclude every held-out firm.
        joint.extend(joint_predictions(tr, te_m, TEST_YEARS))
        out["fold"] = fold
        cs_pred.append(out)
    cs = pd.concat(cs_pred)
    cs.to_csv(output / "peer_pred_coldstart.csv", index=False)

    # ---------------- split 2: temporal walk-forward (pool = all other firms in the same FY)
    pool_all = np.ones(len(f), bool)
    Fall = peer_features(f, sims, pool_all, all_rows, np.random.default_rng(7))
    fa = f.join(relative(Fall), how="inner")
    fa["y"] = fa["log_q"] - fa["pool_med"]
    tp_pred = []
    full = f.join(Fall, how="inner")
    for t in TEST_YEARS:
        print(f"시계열 검증 FY{t}", flush=True)
        tr, te = fa[fa.fy < t], fa[fa.fy == t]
        out = te[["stock_code", "fy", "log_q"]].copy()
        raw = full.loc[te.index]
        for c in PEER_EST.values():
            out[c] = raw[c]
        for name, cols in MODELS.items():
            p, _ = fit_predict(tr, te, cols)
            out[name] = p + te["pool_med"].values
        tp_pred.append(out)
    tp = pd.concat(tp_pred)
    tp.to_csv(output / "peer_pred_temporal.csv", index=False)

    joint = pd.concat(joint).sort_index()
    pd.testing.assert_frame_equal(joint[["stock_code", "fy"]], tp[["stock_code", "fy"]])
    joint.to_csv(output / "peer_pred_joint.csv", index=False)
    comparisons = []
    for label, d in [("firm_subset", cs[cs.fy.isin(TEST_YEARS)]), ("temporal", tp), ("joint", joint)]:
        diff, lo, hi, _ = boot_mdae_diff(d, "FIN+TEXT", "FIN")
        errors = d[["FIN", "FIN+TEXT", "FIN+TEXT+KSIC"]].sub(d.log_q, axis=0).abs().median()
        comparisons.append(dict(split=label, n=len(d), **errors.to_dict(), dMdAE=diff, ci_lo=lo, ci_hi=hi))
    pd.DataFrame(comparisons).to_csv(output / "joint_comparison.csv", index=False)

    # Average each row's three signed contributions before taking the absolute value.
    sh = pd.concat(shap_store).abs().mean().sort_values()
    sh.to_csv(output / "peer_shap.csv", header=["mean_abs_shap"])
    history_comparison(f, tp, output)
    feature_comparison(f, cs, output)
    fold_comparison(f, sims, output)
    evaluate(cs, tp, MODELS, output)
