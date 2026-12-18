"""Select same-year neighbours without exposing the target firm's value."""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

K = 10
K_GRID = [1, 2, 3, 5, 7, 10, 15, 20, 30]
FIN = ["roa", "rev_g", "lev", "cfo_ta", "log_assets", "firm_age",
       "capex_int", "intang_int", "div_ta", "buy_ta", "inv_share", "payout_ta", "div_payer"]
TEXT_F = ["nb_mean", "nb_wmean", "nb_med", "nb_std", "nb_sim", "nb_mean5"]
KSIC_F = ["k2_med", "k2_n", "k3_med"]
FN_F = ["fn_mean", "fn_wmean", "fn_med", "fn_std", "fn_sim", "fn_mean5"]
HY_F = ["hy_mean", "hy_med", "hy_std", "hy_mean5"]


def year_similarity(f):
    """Per fiscal year: row indices and the cosine-similarity matrix of business-section TF-IDF vectors."""
    out = {}
    for fy, g in f.groupby("fy"):
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 3), min_df=2, max_df=0.8,
                              max_features=100000, sublinear_tf=True)
        X = vec.fit_transform(g["_biz"].str[:20000])
        S = (X @ X.T).toarray()
        np.fill_diagonal(S, -np.inf)
        # Similarity is one minus the mean absolute within-year rank difference.
        R = g[FIN].rank(pct=True).fillna(0.5).values
        D = np.abs(R[:, None, :] - R[None, :, :]).sum(-1)
        Fs = 1.0 - D / len(FIN)
        np.fill_diagonal(Fs, -np.inf)
        out[fy] = (g.index.values, S, Fs)
    return out


def peer_features(f, sims, pool_mask, rows, rng=None, k_grid=None):
    """Neighbour aggregates for `rows` (index labels of f) using only pool firms of the same FY (self excluded).

    pool_mask: boolean array over f.index marking firms whose label may be used.
    Returns a DataFrame indexed by rows. If k_grid is given, also returns peer-median estimates for each k.
    """
    rec = {}
    y = f["log_q"].values
    k2 = f["ksic2"].astype(str).values
    k3 = f["ksic3"].astype(str).values
    pos_of = {}
    for fy, (idx, _, _) in sims.items():
        for p, i in enumerate(idx):
            pos_of[i] = (fy, p)
    for i in rows:
        fy, p = pos_of[i]
        idx, S, FS = sims[fy]
        cand = pool_mask[idx].copy()
        cand[p] = False
        cidx = idx[cand]
        if len(cidx) < max(k_grid or [K]):
            raise ValueError(f"FY{fy} 비교기업이 {len(cidx)}개뿐입니다. 입력 자료를 확인하세요.")
        s = S[p, cand]
        yc = y[cidx]
        med_pool = np.median(yc)
        order = np.argsort(-s)
        top = order[:K]
        w = np.maximum(s[top], 1e-6)
        r = {"pool_med": med_pool,
             "nb_mean": yc[top].mean(), "nb_wmean": np.sum(w * yc[top]) / w.sum(), "nb_med": np.median(yc[top]),
             "nb_std": yc[top].std(), "nb_sim": s[top].mean(), "nb_mean5": yc[order[:5]].mean()}
        # financial neighbours
        fs = FS[p, cand]
        forder = np.argsort(-fs)
        ftop = forder[:K]
        fw = np.maximum(fs[ftop], 1e-6)
        r.update({"fn_mean": yc[ftop].mean(), "fn_wmean": np.sum(fw * yc[ftop]) / fw.sum(),
                  "fn_med": np.median(yc[ftop]), "fn_std": yc[ftop].std(), "fn_sim": fs[ftop].mean(),
                  "fn_mean5": yc[forder[:5]].mean()})
        # Stable sort breaks tied rank sums by candidate order (ascending stock code).
        rk = np.empty(len(s))
        rk[order] = np.arange(len(s))
        rf = np.empty(len(s))
        rf[forder] = np.arange(len(s))
        horder = np.argsort(rk + rf, kind="stable")
        htop = horder[:K]
        r.update({"hy_mean": yc[htop].mean(), "hy_med": np.median(yc[htop]), "hy_std": yc[htop].std(),
                  "hy_mean5": yc[horder[:5]].mean()})
        same2 = k2[cidx] == k2[i]
        same3 = (k3[cidx] == k3[i]) & (k3[i] != "nan")
        r["k2_n"] = same2.sum()
        r["k3_n"] = same3.sum()
        r["k2_med"] = np.median(yc[same2]) if same2.any() else med_pool
        r["k3_med"] = np.median(yc[same3]) if same3.sum() >= 3 else r["k2_med"]
        # text neighbours inside the same KSIC2 code, topped up with global text neighbours
        in2 = order[same2[order]][:K]
        if len(in2) < K:
            in2 = np.concatenate([in2, order[~same2[order]][: K - len(in2)]])
        r["tk_med"] = np.median(yc[in2])
        if rng is not None:
            r["rand_med"] = np.median(yc[rng.choice(len(cidx), K, replace=False)])
            if same2.sum() >= 2:
                sel = rng.choice(np.where(same2)[0], min(K, same2.sum()), replace=False)
                r["k2k_med"] = np.median(yc[sel])
                r["k2k_mean"] = yc[sel].mean()
                kk = len(sel)  # size-matched text set for the homophily comparison
                for key, ranking in (("txk", order), ("fnk", forder), ("hyk", horder)):
                    subset = yc[ranking[:kk]]
                    r[f"{key}_mean"] = subset.mean()
                    r[f"{key}_med"] = np.median(subset)
            r["nb_mean_all"] = yc[top].mean()
        if k_grid is not None:
            for k in k_grid:
                r[f"text_k{k}"] = np.median(yc[order[:k]])
                r[f"fin_k{k}"] = np.median(yc[forder[:k]])
                r[f"hyb_k{k}"] = np.median(yc[horder[:k]])
                if same2.sum() >= 1:
                    sel2 = rng.choice(np.where(same2)[0], min(k, same2.sum()), replace=False)
                    r[f"ksic_k{k}"] = np.median(yc[sel2])
                r[f"rand_k{k}"] = np.median(yc[rng.choice(len(cidx), k, replace=False)])
        rec[i] = r
    return pd.DataFrame.from_dict(rec, orient="index")


def relative(df):
    """Express value-level features relative to the same-FY pool median (removes market-wide level shifts)."""
    df = df.copy()
    for c in ["nb_mean", "nb_wmean", "nb_med", "nb_mean5", "k2_med", "k3_med",
              "fn_mean", "fn_wmean", "fn_med", "fn_mean5", "hy_mean", "hy_med", "hy_mean5"]:
        df[c] = df[c] - df["pool_med"]
    return df
