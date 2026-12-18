"""Aggregate prediction errors, matched comparisons and firm-cluster intervals."""

import numpy as np
import pandas as pd
from scipy import stats

from .neighbors import K_GRID

W25 = np.log(1.25)


def metrics(df, est_col):
    e = (df[est_col] - df["log_q"]).abs()
    # the leave-self-out year median is a decreasing function of the target's own value: its IC is meaningless
    ic = [np.nan] if est_col == "pool_med" else \
        [stats.spearmanr(g[est_col], g["log_q"])[0] for _, g in df.groupby("fy") if len(g) > 10]
    return {"n": int(e.notna().sum()), "MdAE": e.median(), "MAE": e.mean(), "within25": (e < W25).mean(),
            "IC_mean": np.mean(ic), "IC_t": np.mean(ic) / (np.std(ic, ddof=1) / np.sqrt(len(ic))) if len(ic) > 1 else np.nan}


def boot_mdae_diff(df, a, b, n=1000, seed=0):
    """Firm-cluster bootstrap of MdAE(a) - MdAE(b). Negative = a more accurate."""
    rng = np.random.default_rng(seed)
    ea = (df[a] - df["log_q"]).abs().values
    eb = (df[b] - df["log_q"]).abs().values
    firms, inv = np.unique(df["stock_code"].values, return_inverse=True)
    groups = [np.where(inv == j)[0] for j in range(len(firms))]
    d0 = np.median(ea) - np.median(eb)
    ds = []
    for _ in range(n):
        pick = np.concatenate([groups[j] for j in rng.integers(0, len(firms), len(firms))])
        ds.append(np.median(ea[pick]) - np.median(eb[pick]))
    lo, hi = np.percentile(ds, [2.5, 97.5])
    return d0, lo, hi, np.mean(np.array(ds) >= 0)


PEER_EST = {"ALL (year median)": "pool_med", "RAND10": "rand_med", "KSIC2": "k2_med", "KSIC3": "k3_med",
            "TEXT10": "nb_med", "TEXT10 (sim-weighted mean)": "nb_wmean", "TEXT10 | KSIC2": "tk_med",
            "FIN10": "fn_med", "FIN10 (sim-weighted mean)": "fn_wmean", "HYB10": "hy_med"}


def evaluate(cs, tp, models, output):
    peer_rows = []
    for split, df in [("coldstart", cs), ("temporal", tp)]:
        for label, col in PEER_EST.items():
            peer_rows.append({"split": split, "kind": "peer", "method": label, **metrics(df, col)})
        for name in models:
            peer_rows.append({"split": split, "kind": "model", "method": name, **metrics(df, name)})
    tab = pd.DataFrame(peer_rows)
    tab.to_csv(output / "peer_metrics.csv", index=False)
    main = tab[tab.method.isin(["FIN", "FIN+TEXT", "FIN+TEXT+KSIC"])]
    print(main[["split", "method", "n", "MdAE"]].round(5).to_string(index=False), flush=True)
    print("기업 단위 부트스트랩을 계산합니다.", flush=True)
    intervals(cs, tp, output)
    matched_comparison(cs, output)
    diagnostic_tables(cs, tp, output)


def intervals(cs, tp, output):
    # bootstrap differences (MdAE)
    comps = [("nb_med", "k2_med"), ("nb_med", "k3_med"), ("tk_med", "k2_med"), ("k2_med", "pool_med"),
             ("FIN+TEXT", "FIN"), ("FIN+TEXT", "TEXT"), ("FIN+TEXT", "FIN+KSIC"),
             ("FIN+TEXT+KSIC", "FIN+KSIC"), ("FIN+KSIC", "FIN"),
             ("nb_med", "fn_med"), ("fn_med", "k2_med"), ("hy_med", "nb_med"), ("hy_med", "fn_med"),
             ("FIN+FINNB", "FIN"), ("FIN+TEXT", "FIN+FINNB"), ("FIN+HYB", "FIN+TEXT"), ("FIN+HYB", "FIN"),
             ("TEXT", "FINNB")]
    brow = []
    for split, df in [("coldstart", cs), ("temporal", tp)]:
        for a, b in comps:
            d0, lo, hi, p = boot_mdae_diff(df, a, b)
            brow.append({"split": split, "a": a, "b": b, "dMdAE": d0, "ci_lo": lo, "ci_hi": hi, "p_boot": p})
    bt = pd.DataFrame(brow)
    bt.to_csv(output / "peer_bootstrap.csv", index=False)
    sensitivity = []
    for split, df in [("coldstart", cs), ("temporal", tp)]:
        for baseline in ["FIN", "FIN+FINNB"]:
            d, lo, hi, _ = boot_mdae_diff(df, "FIN+TEXT", baseline, n=20000)
            sensitivity.append((split, "FIN+TEXT", baseline, d, lo, hi))
    cols = ["split", "a", "b", "dMdAE", "ci_lo", "ci_hi"]
    pd.DataFrame(sensitivity, columns=cols).to_csv(output / "bootstrap_20000.csv", index=False)


def matched_comparison(cs, output):
    # homophily (cold-start pool): corr of own value with peer-mean value; size-matched KSIC vs text
    h = cs.dropna(subset=["k2k_mean", "txk_mean", "fnk_mean", "hyk_mean"])
    # Use the same firms, candidate pools and k for both statistics.
    rows = []
    for method, key in [("KSIC2", "k2k"), ("TEXT", "txk"), ("FIN", "fnk"), ("HYB", "hyk")]:
        corr = stats.pearsonr(h[f"{key}_mean"], h.log_q).statistic
        error = (h[f"{key}_med"] - h.log_q).abs().median()
        rows.append((method, len(h), corr, error))
    table = pd.DataFrame(rows, columns=["method", "n", "pearson_pooled", "MdAE"])
    table.to_csv(output / "matched_summary.csv", index=False)
    # Fixed predictions and a common set of firms for both matched contrasts.
    diff, lo, hi, _ = boot_mdae_diff(h, "hyk_med", "fnk_med")
    y, hy, fn = (h[c].to_numpy() for c in ["log_q", "hyk_mean", "fnk_mean"])
    def corr_gap(idx):
        r = np.corrcoef([y[idx], hy[idx], fn[idx]])
        return r[0, 1] - r[0, 2]

    _, labels = np.unique(h.stock_code.to_numpy(), return_inverse=True)
    groups = [np.flatnonzero(labels == j) for j in range(labels.max() + 1)]
    rng = np.random.default_rng(0)
    gaps = []
    for _ in range(1000):
        sample = rng.integers(len(groups), size=len(groups))
        gaps.append(corr_gap(np.concatenate([groups[j] for j in sample])))
    pd.DataFrame([
        ("HYB-FIN", "MdAE", len(h), diff, lo, hi),
        ("HYB-FIN", "pearson", len(h), corr_gap(slice(None)), *np.quantile(gaps, [.025, .975])),
    ], columns=["contrast", "metric", "n", "difference", "ci_lo", "ci_hi"]).to_csv(
        output / "matched_intervals.csv", index=False)
    hom = []
    for label, col in [("TEXT10 mean", "nb_mean_all"), ("KSIC2 median (all peers)", "k2_med"),
                       ("KSIC2 random-k mean (size-matched)", "k2k_mean"), ("TEXT size-matched mean", "txk_mean"),
                       ("FIN size-matched mean", "fnk_mean"), ("HYB size-matched mean", "hyk_mean"),
                       ("FIN10 mean", "fn_mean"), ("HYB10 mean", "hy_mean"),
                       ("RAND10 median", "rand_med")]:
        d = cs.dropna(subset=[col]) if col in ("nb_mean_all", "k2_med", "rand_med", "fn_mean", "hy_mean") else h
        r_yr = [stats.pearsonr(g[col], g["log_q"])[0] for _, g in d.groupby("fy")]
        hom.append({"peer_set": label, "n": len(d), "pearson_pooled": stats.pearsonr(d[col], d["log_q"])[0],
                    "pearson_by_year_mean": np.mean(r_yr), "spearman_pooled": stats.spearmanr(d[col], d["log_q"])[0]})
    hom = pd.DataFrame(hom)
    hom.to_csv(output / "peer_homophily.csv", index=False)


def diagnostic_tables(cs, tp, output):
    origin = np.select([cs.k3_n.ge(3), cs.k2_n.gt(0)], ["KSIC3", "KSIC2"], default="all")
    counts = pd.crosstab(cs.fy, origin).reindex(columns=["KSIC3", "KSIC2", "all"], fill_value=0)
    counts.to_csv(output / "ksic3_source.csv")
    # by year (temporal)
    by = []
    for fy, g in tp.groupby("fy"):
        for col in ["k2_med", "nb_med", "fn_med", "hy_med", "FIN", "FIN+KSIC", "FIN+TEXT", "FIN+FINNB", "FIN+HYB"]:
            by.append({"fy": fy, "method": col, "MdAE": (g[col] - g["log_q"]).abs().median(),
                       "IC": stats.spearmanr(g[col], g["log_q"])[0]})
    pd.DataFrame(by).to_csv(output / "peer_by_year.csv", index=False)

    # MdAE of peer-median estimate vs k (cold start)
    kg = []
    for k in K_GRID:
        for lab, pre in [("Text top-k", "text_k"), ("Financial top-k", "fin_k"), ("Hybrid top-k", "hyb_k"),
                         ("KSIC2 random k", "ksic_k"), ("Random k", "rand_k")]:
            col = f"{pre}{k}"
            d = cs.dropna(subset=[col])
            kg.append({"k": k, "set": lab, "MdAE": (d[col] - d["log_q"]).abs().median()})
    kg = pd.DataFrame(kg)
    kg.to_csv(output / "peer_k_curve.csv", index=False)
