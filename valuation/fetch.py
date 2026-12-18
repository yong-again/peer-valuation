"""Optional, resumable collection of the external inputs used by the pilot."""

import io
import json
import os
import re
import time
import zipfile
from getpass import getpass

import pandas as pd

from .sample import valuation_rows
from .statements import read_annual

TITLE = re.compile(r"<TITLE[^>]*>(.*?)</TITLE>", re.S)
TOP = re.compile(r"^\s*[IVX]+\.\s")
SUB = re.compile(r"^\s*\d+\.\s")
START, END = "2015-10-01", "2026-12-15"


def business_section(raw):
    """Use 사업의 개요 when available, falling back to the older 사업의 내용 section."""
    try:
        xml = raw.decode("utf-8")
    except UnicodeDecodeError:
        xml = raw.decode("cp949", errors="ignore")
    headings = [(m.start(), m.end(), " ".join(m[1].split())) for m in TITLE.finditer(xml)]
    for label, level in [("사업의 개요", SUB), ("사업의 내용", TOP)]:
        for i, (_, start, title) in enumerate(headings):
            if label not in title or not level.match(title):
                continue
            end = next((pos for pos, _, t in headings[i + 1:] if TOP.match(t) or level.match(t)), len(xml))
            text = re.sub(r"<TABLE.*?</TABLE>", " ", xml[start:end], flags=re.S)
            text = re.sub(r"<[^>]+>|&[a-z]+;|&#\d+;", " ", text)
            text = " ".join(text.split())
            if text:
                return text[:20000]
    return ""


def document(content, number):
    if not content.startswith(b"PK"):
        status = re.search(rb"<status>(\d+)</status>", content)
        return {"status": status[1].decode() if status else "invalid"}
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        name = f"{number}.xml"
        if name not in archive.namelist():
            name = sorted(archive.namelist())[0]
        return {"status": "000", "business": business_section(archive.read(name))}


def dart(session, key, path, endpoint, **params):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    time.sleep(1)
    try:
        response = session.get(
            f"https://opendart.fss.or.kr/api/{endpoint}",
            params={"crtfc_key": key, **params}, timeout=90,
        )
        response.raise_for_status()
        if endpoint == "document.xml":
            data = document(response.content, params["rcept_no"])
        else:
            data = response.json()
    except (OSError, ValueError, zipfile.BadZipFile):
        # Request exceptions can contain the key in their URL.
        raise SystemExit(f"DART 요청 실패 ({endpoint}). 캐시를 유지한 채 다시 실행하세요.") from None
    status = data.get("status")
    if status == "020":
        raise SystemExit("DART 요청 한도에 도달했습니다. 한도가 초기화되면 다시 실행하세요.")
    if status not in {"000", "013"}:
        raise SystemExit(f"DART 응답 오류 ({endpoint}, 상태 {status})")
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)
    return data


def collect_market(fdr, companies, external):
    codes = companies[["stock_code"]]
    for filename, listing, field in [
        ("industry.csv", "KRX-DESC", "Industry"),
        ("krx_listing_now.csv", "KRX", "Stocks"),
    ]:
        path = external / filename
        if not path.exists():
            table = fdr.StockListing(listing).rename(columns={"Code": "stock_code"})
            merged = codes.merge(table[["stock_code", field]], on="stock_code", how="left")
            merged.to_csv(path, index=False)

    path = external / "index.parquet"
    if not path.exists():
        index = fdr.DataReader("KS11", START, END)[["Close"]].reset_index()
        index.columns = ["date", "close"]
        index["index"] = "KS11"
        index.to_parquet(path, index=False)

    if (external / "prices.parquet").exists() and "volume" in pd.read_parquet(external / "prices.parquet"):
        return
    cache = external / "prices_raw"
    cache.mkdir(exist_ok=True)
    parts = []
    for code in codes.stock_code:
        path = cache / f"{code}.parquet"
        if not path.exists() or "volume" not in pd.read_parquet(path):
            time.sleep(0.2)
            prices = fdr.DataReader(code, START, END)[["Close", "Volume"]].reset_index()
            prices.columns = ["date", "close", "volume"]
            prices.to_parquet(path, index=False)
        parts.append(pd.read_parquet(path, columns=["date", "close", "volume"]).assign(stock_code=code))
    pd.concat(parts, ignore_index=True).to_parquet(external / "prices.parquet", index=False)


def fetch_missing_docs(session, key, docs, numbers):
    docs.mkdir(exist_ok=True, parents=True)
    count = 0
    for number in dict.fromkeys(numbers):
        if not re.fullmatch(r"[0-9]{14}", str(number)):
            raise ValueError("사업보고서 접수번호 형식을 확인하세요.")
        path = docs / f"{number}.json"
        if path.is_file():
            continue
        dart(session, key, path, "document.xml", rcept_no=number)
        count += 1
        if count % 100 == 0:
            print(f"사업보고서 {count}건 수집", flush=True)
    print(f"사업보고서 신규 응답 {count}건", flush=True)
    return count


def collect(root, documents_only=False):
    try:
        import requests
        if not documents_only:
            import FinanceDataReader as fdr
    except ImportError:
        raise SystemExit("먼저 requirements-fetch.txt를 설치하세요.") from None
    companies, annual = read_annual(root)
    external = root / "data" / "external"
    cache, docs = external / "dart_cache", external / "docs"
    for folder in [cache, docs]:
        folder.mkdir(parents=True, exist_ok=True)
    if not documents_only:
        print("거래일, 수정주가, 거래량, 업종과 상장주식 수를 확인합니다.", flush=True)
        collect_market(fdr, companies, external)
    else:
        sample, _ = valuation_rows(companies, annual, external)
        missing = [n for n in sample.rcept_no.unique() if not (docs / f"{n}.json").is_file()]
        if not missing:
            print("추가로 받을 사업보고서가 없습니다.")
            return
        print(f"누락된 사업보고서 {len(missing)}건을 확인합니다.", flush=True)
    key = os.environ.get("DART_API_KEY") or getpass("OpenDART 인증키 (입력 숨김) ")
    if not key.strip():
        raise SystemExit("OpenDART 인증키가 필요합니다.")
    with requests.Session() as session:
        if documents_only:
            fetch_missing_docs(session, key, docs, missing)
            return
        company_file = external / "dart_company.csv"
        rows = []
        for i, company in enumerate(companies.itertuples(), start=1):
            corp = company.dart_corp_code
            if not company_file.exists():
                info = dart(session, key, cache / f"company_{corp}.json", "company.json", corp_code=corp)
                fields = {name: info.get(name) for name in ["induty_code", "est_dt", "acc_mt"]}
                rows.append(dict(stock_code=company.stock_code, dart_corp_code=corp, **fields))
            for fy in range(2017, 2026):
                dart(session, key, cache / f"shares_{corp}_{fy}_11011.json", "stockTotqySttus.json",
                     corp_code=corp, bsns_year=str(fy), reprt_code="11011")
            if i % 25 == 0:
                print(f"기업개황 및 주식 수 {i}/{len(companies)}", flush=True)
        if rows:
            pd.DataFrame(rows).to_csv(company_file, index=False)
        sample, _ = valuation_rows(companies, annual, external)
        fetch_missing_docs(session, key, docs, sample.rcept_no.unique())
