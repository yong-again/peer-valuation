"""Convert historical share counts to the basis of adjusted closing prices."""

import json

import numpy as np
import pandas as pd

from .actions import ACTIONS, ISSUES


# Only labels that explicitly identify ordinary shares qualify. Voting rights
# alone do not establish share class, and totals may include preferred shares.
COMMON_LABELS = {
    "보통주", "보통주식", "기명식보통주", "의결권이있는주식(보통주)",
    "의결권있는주식(보통주)", "보통주(의결권있는주식)",
}


def select_shares(entries, fy, receipt):
    """Match both the calendar year-end and the exact annual filing."""
    if not isinstance(receipt, str) or not receipt.isdigit() or len(receipt) != 14:
        return np.nan, None, None
    candidates = set()
    for row in entries:
        if row.get("stlm_dt") != f"{fy}-12-31" or row.get("rcept_no") != receipt:
            continue
        kind = "".join(str(row.get("se", "")).split())
        if kind not in COMMON_LABELS:
            continue
        count = str(row.get("istc_totqy", "")).replace(",", "").strip()
        if count.isdigit() and int(count) > 0:
            candidates.add((int(count), kind))
    if len({value for value, _ in candidates}) != 1:
        return np.nan, None, None
    value, kind = sorted(candidates)[0]
    return float(value), receipt[:8], kind


def scale_outliers(frame):
    """Do not propagate a likely unit error into every earlier split factor."""
    typical = frame.groupby("stock_code").shares_dart.transform("median")
    ratio = frame.shares_dart / typical
    return ratio.ge(100) | ratio.le(0.01)


def adjustment_factors(frame, actions=ACTIONS):
    """Apply only substantiated unit changes, including concurrent events."""
    factors = np.ones(len(frame))
    for code, year, kind, num, den, _ in actions:
        if kind not in {"split", "bonus", "reverse"} or min(num, den) <= 0:
            raise ValueError(f"Invalid action for {code} in {year}")
        earlier = (frame.stock_code.eq(code) & frame.fy.lt(year)).to_numpy()
        factors[earlier] *= num / den
    return factors


def checked_shares(frame, listing):
    """Screen residual share-count changes, never impute from today's stock count."""
    frame = frame.copy()
    frame["adj_k"] = adjustment_factors(frame)
    adjusted = frame.shares_dart * frame.adj_k
    reference = frame.stock_code.map(listing).astype(float)
    for code, _, before, new, _ in ISSUES:
        reconciled = frame.stock_code.eq(code) & reference.eq(before + new)
        reference.loc[reconciled] -= new
    # A later large change may reflect issuance, retirement or an undocumented
    # split. Omit that earlier observation rather than guessing the cause.
    frame["screen_reference"] = reference
    gap = pd.Series(np.nan, index=frame.index)
    for _, g in frame.groupby("stock_code"):
        ix = g.sort_values("fy").index
        quantities = adjusted.loc[ix].to_numpy()
        anchor = reference.loc[ix[0]]
        if not np.isfinite(anchor) or anchor <= 0:
            continue
        lower = upper = anchor
        for i, quantity in reversed(list(zip(ix, quantities))):
            if not np.isfinite(quantity) or quantity <= 0:
                continue
            lower = min(lower, quantity)
            upper = max(upper, quantity)
            gap.at[i] = np.log(upper / lower)
    frame["max_log_gap"] = gap
    accepted = adjusted.gt(0) & gap.lt(0.2)
    frame["common_shares"] = adjusted.where(accepted)
    frame["shares_source"] = np.select(
        [frame.scale_outlier, adjusted.isna(), gap.isna(), ~accepted, frame.adj_k.ne(1)],
        ["scale_outlier", "no_verified_common", "missing_listing", "unresolved_change", "documented_action"],
        default="reported",
    )
    return frame


def build_shares(annual, companies, external):
    frame = annual[["stock_code", "fy", "rcept_no"]].copy()
    frame = frame.sort_values(["stock_code", "fy"]).reset_index(drop=True)
    corp = companies.set_index("stock_code").dart_corp_code
    records = []
    for row in frame.itertuples():
        filename = f"shares_{corp[row.stock_code]}_{row.fy}_11011.json"
        path = external / "dart_cache" / filename
        entries = []
        if row.fy >= 2017 and path.exists():
            entries = json.loads(path.read_text(encoding="utf-8")).get("list", [])
        records.append(select_shares(entries, row.fy, row.rcept_no))
    frame[["shares_dart", "share_filing", "row_kind"]] = pd.DataFrame(records)
    frame["share_filing"] = pd.to_datetime(frame.share_filing, format="%Y%m%d", errors="coerce")
    frame["scale_outlier"] = scale_outliers(frame)
    frame["shares_raw"] = frame.shares_dart
    frame.loc[frame.scale_outlier, "shares_dart"] = np.nan
    now = pd.read_csv(external / "krx_listing_now.csv", dtype={"stock_code": str})
    frame = checked_shares(frame, now.set_index("stock_code").Stocks)
    return frame[["stock_code", "fy", "common_shares", "shares_source", "share_filing",
                  "row_kind", "shares_raw", "adj_k", "scale_outlier", "max_log_gap", "screen_reference"]]
