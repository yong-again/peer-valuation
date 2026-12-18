"""Post-hoc checks, computed entirely on the corrected sample."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from .evaluation import boot_mdae_diff
from .neighbors import FIN, K


def history_comparison(frame, temporal, output):
    """Exposure to a firm is defined by earlier years in the final sample."""
    first = frame.groupby("stock_code").fy.min()
    seen = temporal.fy.gt(temporal.stock_code.map(first))
    rows = []
    for group, df in [("first_seen", temporal[~seen]), ("seen", temporal[seen])]:
        errors = df[["FIN", "FIN+TEXT", "FIN+TEXT+KSIC"]].sub(df.log_q, axis=0).abs().median()
        d, lo, hi, _ = boot_mdae_diff(df, "FIN+TEXT", "FIN")
        rows.append(dict(group=group, n=len(df), firms=df.stock_code.nunique(),
                         **errors.to_dict(), dMdAE=d, ci_lo=lo, ci_hi=hi))
    pd.DataFrame(rows).to_csv(output / "temporal_by_history.csv", index=False)


def feature_comparison(frame, cold, output):
    """Rebuild financial neighbours only, holding firms, folds and k fixed."""
    folds = cold.fold.reindex(frame.index)
    results = []
    for omitted in [[], ["lev"], ["log_assets"], ["lev", "log_assets"],
                    ["buy_ta", "payout_ta", "inv_share"]]:
        cols = [c for c in FIN if c not in omitted]
        pred = np.empty(len(frame))
        for _, group in frame.groupby("fy"):
            ranks = group[cols].rank(pct=True).fillna(0.5).to_numpy()
            fold = folds.loc[group.index].to_numpy()
            for j, idx in enumerate(group.index):
                allowed = fold != fold[j]
                dist = np.abs(ranks[allowed] - ranks[j]).sum(axis=1)
                ordered = np.argsort(-(1 - dist / len(cols)))
                pred[idx] = np.median(group.log_q.to_numpy()[allowed][ordered[:K]])
        if not omitted:
            np.testing.assert_allclose(pred, cold.fn_med.reindex(frame.index), atol=1e-12, rtol=0)
        results.append({
            "omitted": "+".join(omitted) or "none", "n": len(frame),
            "FIN10": np.median(abs(frame.log_q.to_numpy() - pred)),
            "TEXT10": (cold.nb_med - cold.log_q).abs().median(),
        })
    pd.DataFrame(results).to_csv(output / "financial_features_check.csv", index=False)


def fold_comparison(frame, sims, output):
    """Compare top-k medians across ten alternative firm-disjoint splits."""
    records = []
    for seed in range(10):
        kfold = GroupKFold(n_splits=5, shuffle=True, random_state=seed)
        folds = np.empty(len(frame), dtype=int)
        for fold, (_, test) in enumerate(kfold.split(frame, groups=frame.stock_code)):
            folds[test] = fold
        predictions = np.empty((len(frame), 3))
        for idx, text, fin in sims.values():
            y = frame.log_q.to_numpy()[idx]
            for j, row in enumerate(idx):
                mask = folds[idx] != folds[row]
                t = np.argsort(-text[j, mask])
                f = np.argsort(-fin[j, mask])
                h = np.argsort(np.argsort(t) + np.argsort(f), kind="stable")
                predictions[row] = np.median(y[mask][np.stack([f[:K], t[:K], h[:K]])], axis=1)
        errors = np.median(abs(predictions - frame.log_q.to_numpy()[:, None]), axis=0)
        records.append([seed, *errors])
    pd.DataFrame(records, columns=["seed", "FIN10", "TEXT10", "HYB10"]).to_csv(
        output / "fold_sensitivity.csv", index=False
    )
