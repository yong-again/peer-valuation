"""Read separate annual statements and match accounts by taxonomy ID."""

import csv
import json
import re

import numpy as np
import pandas as pd

KIND = {"재무상태표": "BS", "손익계산서": "IS1", "포괄손익계산서": "CIS", "현금흐름표": "CF"}
PERIOD_RE = re.compile(r"^\d{4}$")


def read_statement(path):
    d = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    periods = [c for c in d.columns if PERIOD_RE.match(c)]
    rcept = d.loc[d["item"].str.strip() == "rcept_no_reprt_code", periods]
    rcept = rcept.iloc[0] if len(rcept) else None
    d = d[d["item"].str.strip() != "rcept_no_reprt_code"].copy()
    d["eid"] = d["element_id"].str.replace(r"^ifrs_", "ifrs-full_", regex=True)
    d["indent"] = d["item"].str.len() - d["item"].str.lstrip().str.len()
    vals = d[periods].astype("string")
    vals = vals.apply(lambda s: pd.to_numeric(s.str.replace(",", "", regex=False), errors="coerce"))
    d[periods] = vals.astype(float)
    return d, periods, rcept


def pick(d, periods, eid):
    rows = d[d["eid"] == eid].sort_values("indent", kind="stable")
    if rows.empty:
        return pd.Series(np.nan, index=periods)
    out = rows.iloc[0][periods].astype(float)
    for _, r in rows.iloc[1:].iterrows():
        out = out.combine_first(r[periods].astype(float))
    return out


ACC = {
    "rev": ("IS", ["ifrs-full_Revenue"]),
    "ni": ("IS", ["ifrs-full_ProfitLoss"]),
    "assets": ("BS", ["ifrs-full_Assets"]),
    "liab": ("BS", ["ifrs-full_Liabilities"]),
    "cfo": ("CF", ["ifrs-full_CashFlowsFromUsedInOperatingActivities"]),
    "capex": ("CF", ["ifrs-full_PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities"]),
    "intang": ("CF", ["ifrs-full_PurchaseOfIntangibleAssetsClassifiedAsInvestingActivities",
                      "dart_PurchaseOfIntangibleAssetsOtherThanGoodwill"]),
    "div": ("CF", ["ifrs-full_DividendsPaid",
                   "ifrs-full_DividendsPaidClassifiedAsFinancingActivities",
                   "ifrs-full_DividendsPaidClassifiedAsOperatingActivities",
                   "ifrs-full_DividendsPaidToEquityHoldersOfParentClassifiedAsFinancingActivities",
                   "ifrs-full_DividendsPaidOrdinaryShares"]),
    "buyback": ("CF", ["ifrs-full_PurchaseOfTreasuryShares", "dart_AcquisitionOfTreasuryShares"]),
}
OUTFLOWS = {"capex", "intang", "div", "buyback"}


def march_closings(directory):
    """A March annual report in Q1 signals a nonstandard December transition."""
    years = set()
    for file in directory.glob("*_분기_*.csv"):
        with file.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["item"].strip() == "rcept_no_reprt_code":
                    for period, receipt in row.items():
                        if re.fullmatch(r"\d{4}Q1", period) and (receipt or "").strip().endswith("_11011"):
                            years.add(period[:4])
                    break
    return years


def company_annual(data, code):
    st = {}
    directory = data / f"companies/{code}/csv/financial_report/{code}/separate"
    for f in sorted(directory.glob("*_결산_*.csv")):
        st[KIND[f.name.split("_")[-4].split("(")[0]]] = read_statement(f)
    # Receipts identify a filing. Never splice values from different filings.
    order = [k for k in ["IS1", "CIS", "BS", "CF"] if k in st]
    index = pd.Index(sorted({year for _, years, _ in st.values() for year in years}))
    receipt = pd.Series(pd.NA, index=index, dtype="string")
    receipts = {}
    for kind in order:
        raw = st[kind][2]
        current = (raw.astype("string").str.strip().replace({"": pd.NA, "-": pd.NA})
                   if raw is not None else pd.Series(dtype="string"))
        receipts[kind] = current.reindex(index)
        receipt = receipt.fillna(receipts[kind])
    df = pd.DataFrame(index=index)
    for name, (kind, eids) in ACC.items():
        sources = ("IS1", "CIS") if kind == "IS" else (kind,)
        values = pd.Series(np.nan, index=index)
        for source in sources:
            if source not in st:
                continue
            d, periods, _ = st[source]
            same = receipts[source].eq(receipt).fillna(False) | receipt.isna()
            for eid in eids:
                if d["eid"].eq(eid).any():
                    candidate = pick(d, periods, eid).reindex(index).where(same)
                    values = values.fillna(candidate)
        # Missing rows, blanks and dashes are unknown. Only a reported zero is zero.
        df[name] = values.abs() if name in OUTFLOWS else values
    df["rcept_no"] = receipt.str.split("_").str[0]
    df["reprt_code"] = receipt.str.split("_").str[1]
    df["march_closing"] = df.index.isin(march_closings(directory))
    df.index.name = "fy"
    df = df.reset_index()
    df.insert(0, "stock_code", code)
    return df


def read_annual(root):
    data = root / "financial_csv_500_companies"
    comps = pd.DataFrame(json.loads((data / "companies.json").read_text(encoding="utf-8-sig")))
    a = pd.concat([company_annual(data, c) for c in comps["stock_code"]], ignore_index=True)
    a["fy"] = a["fy"].astype(int)
    a["rcept_date"] = pd.to_datetime(a["rcept_no"].str[:8], format="%Y%m%d", errors="coerce")
    # 해당 연도 자체 사업보고서(11011)인지: 접수일이 FY+1년 1~6월이고 보고서코드가 11011(사업보고서)인 경우만
    a["own_report"] = (
        (a["reprt_code"] == "11011")
        & (a["rcept_date"].dt.year == a["fy"] + 1)
        & (a["rcept_date"].dt.month <= 6)
    )
    return comps, a
