"""Construct the estimation sample and audit the filing cutoffs."""

import json
import re

import numpy as np
import pandas as pd

from .shares import build_shares
from .statements import read_annual

KEYS = ["stock_code", "fy"]


def financial_features(frame, annual):
    """Join by exact fiscal year. Missing prior assets fall back to current assets."""
    previous = annual[KEYS + ["rcept_date", "rev", "assets"]].copy()
    previous["eligible_lag"] = annual.reprt_code.eq("11011") & ~annual.march_closing
    previous["fy"] += 1
    f = frame.merge(previous, on=KEYS, how="left", suffixes=("", "_prev"), validate="1:1")
    usable = f.eligible_lag.eq(True) & f.rcept_date_prev.lt(f.F)
    f["previous_blocked"] = ~usable & f[["rev_prev", "assets_prev"]].notna().any(axis=1)
    avg = ((f.assets + f.assets_prev.where(usable)) / 2).fillna(f.assets)
    sales = f.rev_prev.where(usable & f.rev_prev.gt(0))
    payout = f["div"] + f.buyback
    investment = f.capex + f.intang
    total = investment + payout

    f["roa"] = f.ni / avg
    f["rev_g"] = (f.rev / sales - 1).clip(-1, 5)
    f["lev"] = f.liab / f.assets
    f["cfo_ta"] = f.cfo / avg
    f["log_assets"] = np.log(f.assets)
    f["firm_age"] = f.fy - pd.to_numeric(f.est_dt.str[:4], errors="coerce")
    f["capex_int"] = f.capex / f.rev
    f["intang_int"] = f.intang / f.rev
    f["div_ta"] = f["div"] / avg
    f["buy_ta"] = f.buyback / avg
    f["inv_share"] = investment / total.where(total > 0)
    f["payout_ta"] = payout / avg
    f["div_payer"] = (f["div"] > 0).astype(float).where(f["div"].notna())
    return f


def traded_only(frame):
    """Filter before any peer statistics, fitting or evaluation."""
    return frame[frame.volume.gt(0) & frame.close.gt(0)].copy()


def valuation_rows(companies, annual, external, audit_dir=None):
    """Build observations eligible for the text check, including share and date controls."""
    log = []

    def record(label, rows):
        log.append((label, len(rows), rows.stock_code.nunique()))

    record("별도 결산 재무제표", annual)
    ind = pd.read_csv(external / "industry.csv", dtype=str)
    corp = pd.read_csv(external / "dart_company.csv", dtype=str)
    exclude = ind.Industry.str.contains("금융|보험|은행|신탁|회사 본부", na=True)
    holding = (companies.corp_name.str.contains("홀딩스|지주", na=False)
               | companies.stock_name.str.contains("홀딩스|지주", na=False))
    codes = set(ind.loc[~exclude, "stock_code"]) - set(companies.loc[holding, "stock_code"])
    f = annual[annual.stock_code.isin(codes)]
    record("금융·지주·업종 미상 등 제외", f)
    f = f.merge(corp, on="stock_code", how="left", validate="m:1")
    f = f[f.acc_mt == "12"].copy()
    record("12월 결산", f)
    f = f[f.fy.between(2017, 2025)].copy()
    record("FY2017–2025", f)
    f["ksic2"] = f.induty_code.str[:2]
    f["ksic3"] = f.induty_code.str[:3].where(f.induty_code.str.len() >= 3)

    calendar = pd.read_parquet(external / "index.parquet", columns=["index", "date"])
    dates = calendar.loc[calendar["index"].eq("KS11") & calendar.date.dt.month.eq(6), "date"]
    f["F"] = (f.fy + 1).map(dates.groupby(dates.dt.year).max())
    f = f[f.own_report & f.rcept_date.lt(f.F)]
    record("평가일 전날까지 해당 연도 사업보고서 접수", f)
    f = f.dropna(subset=["assets", "ni", "rev"])
    f = f[f.rev > 0]
    record("필수 재무 항목 관측 및 매출 양수", f)
    f = f[~f.march_closing]
    record("1분기 사업보고서가 있는 결산 전환기 제외", f)

    shares = build_shares(annual, companies, external)
    if audit_dir is not None:
        shares.to_csv(audit_dir / "shares_fy.csv", index=False)
    f = f.merge(shares, on=KEYS, how="left", validate="1:1")
    if audit_dir is not None:
        f[KEYS + ["shares_source", "row_kind", "shares_raw", "adj_k", "max_log_gap", "screen_reference"]].to_csv(
            audit_dir / "share_selection.csv", index=False
        )
    f = f[f.shares_raw.gt(0) & f.share_filing.lt(f.F)]
    record("동일 공시의 결산일 보통주 수 확인", f)
    f = f[~f.scale_outlier]
    record("주식 수 단위 이상 제외", f)
    f = f[f.common_shares.gt(0)]
    record("공시 배율 보정 및 미확인 변동 제외", f)
    prices = pd.read_parquet(external / "prices.parquet")
    if "volume" not in prices:
        raise ValueError("prices.parquet에 volume 열이 필요합니다. fetch로 거래량을 다시 수집하세요.")
    prices = prices[prices.date.isin(f.F)].rename(columns={"date": "F"})
    f = f.merge(prices, on=["stock_code", "F"], how="left", validate="m:1")
    if audit_dir is not None:
        f[KEYS + ["F", "close", "volume"]].to_csv(audit_dir / "price_audit.csv", index=False)
    f = traded_only(f)
    record("평가일 거래량 및 수정종가 양수", f)
    cap = f.close * f.common_shares
    ratio = (cap.where(cap > 0) + f.liab) / f.assets.where(f.assets > 0)
    # Evaluate log at extended precision where available to limit rank tie drift.
    f["log_q"] = np.log(ratio.astype(np.longdouble)).astype(float)
    f = f.dropna(subset=["log_q"]).sort_values(["fy", "stock_code"])
    record("유효한 로그 가치배수", f)
    return f, log


EDITOR_MARK = re.compile(r"◆click◆[^◆]{0,160}?\.dsl", re.I)


def business_text(path):
    if not path.is_file():
        return ""
    raw = (json.loads(path.read_text(encoding="utf-8")).get("business") or "")[:20000]
    return " ".join(EDITOR_MARK.sub(" ", raw).split())


def build_sample(root, output):
    companies, annual = read_annual(root)
    external = root / "data" / "external"
    f, log = valuation_rows(companies, annual, external, audit_dir=output)
    paths = [external / "docs" / f"{n}.json" for n in f.rcept_no]
    f = f.copy()
    f["cached"] = [path.is_file() for path in paths]
    f["_biz"] = [business_text(path) for path in paths]
    f["text_chars"] = f._biz.str.len()
    f[KEYS + ["rcept_no", "cached", "text_chars"]].to_csv(output / "text_audit.csv", index=False)
    f = f[f.cached]
    log.append(("사업보고서 본문 파일 확보", len(f), f.stock_code.nunique()))
    f = f[f._biz.str.len() >= 200]
    log.append(("사업 개요 200자 이상", len(f), f.stock_code.nunique()))
    f = financial_features(f, annual)
    f[KEYS + ["rev", "rev_prev", "rev_g", "capex", "intang", "div", "buyback",
              "payout_ta", "div_payer", "inv_share", "liab", "assets", "close",
              "common_shares", "adj_k", "log_q", "ksic2", "ksic3"]].to_csv(
        output / "inputs_audit.csv", index=False
    )
    audit_cols = KEYS + ["F", "shares_source", "share_filing", "row_kind", "previous_blocked", "rcept_no", "volume"]
    f[audit_cols].to_csv(output / "share_audit.csv", index=False)
    blocked = f.loc[f.previous_blocked, KEYS + ["F", "rcept_date_prev"]]
    blocked.rename(columns={"rcept_date_prev": "previous_filing"}).to_csv(output / "prior_cutoff.csv", index=False)
    f = f.reset_index(drop=True)
    if f.empty:
        raise ValueError("평가 대상이 없습니다. 공시 본문과 주식 수 캐시를 확인하세요.")
    log.append(("최종 표본", len(f), f.stock_code.nunique()))
    counts = pd.DataFrame(log, columns=["step", "firm_years", "firms"])
    counts.to_csv(output / "peer_sample_log.csv", index=False)
    print(counts.to_string(index=False), flush=True)
    return f
