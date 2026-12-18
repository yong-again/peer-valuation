"""Offline checks with synthetic filings, neighbours and predictions."""

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from valuation.evaluation import boot_mdae_diff, metrics
from valuation.fetch import business_section, dart, document, fetch_missing_docs
from valuation.neighbors import peer_features, relative
from valuation.sample import business_text, financial_features, traded_only
from valuation.shares import adjustment_factors, checked_shares, scale_outliers, select_shares
from valuation.statements import company_annual, march_closings


class StatementsTest(unittest.TestCase):
    def test_standalone_taxonomy_and_missing_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "companies/001A00/csv/financial_report/001A00/separate"
            folder.mkdir(parents=True)
            path = folder / "001A00_테스트_현금흐름표(별도)_2019-2021_결산_v1.csv"
            path.write_text(
                "item,element_id,currency,2019,2020,2021\n"
                "rcept_no_reprt_code,,,20200301000001_11011,,\n"
                "배당,ifrs_DividendsPaidClassifiedAsFinancingActivities,KRW,-50,-,0\n"
                "  하위,ifrs-full_DividendsPaidClassifiedAsFinancingActivities,KRW,500,,600\n",
                encoding="utf-8-sig",
            )
            rows = company_annual(root, "001A00").set_index("fy")
            self.assertEqual(rows.loc["2019", "rcept_no"], "20200301000001")
            self.assertEqual(rows.loc["2019", "div"], 50)
            self.assertTrue(pd.isna(rows.loc["2020", "div"]))
            self.assertEqual(rows.loc["2021", "div"], 0)
            self.assertTrue(rows.buyback.isna().all())

    def test_yearly_fallback_does_not_overwrite_zero_or_cross_filings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "companies/002960/csv/financial_report/002960/separate"
            folder.mkdir(parents=True)
            for kind, values, last in [
                    ("손익계산서", "0,-,16,-", "20260317000001"),
                    ("포괄손익계산서", "5,12,18,77", "20260317000002")]:
                path = folder / f"002960_테스트_{kind}(별도)_2022-2025_결산_v1.csv"
                path.write_text(
                    "item,element_id,currency,2022,2023,2024,2025\n"
                    f"rcept_no_reprt_code,,,20230301000001_11011,20240301000001_11011,20250301000001_11011,{last}_11011\n"
                    f"매출,ifrs_Revenue,KRW,{values}\n", encoding="utf-8-sig")
            f = company_annual(root, "002960")
            np.testing.assert_allclose(f.rev, [0, 12, 16, np.nan], equal_nan=True)

    def test_no_inferred_zero_or_partial_capex(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "companies/001A00/csv/financial_report/001A00/separate"
            folder.mkdir(parents=True)
            path = folder / "001A00_테스트_현금흐름표(별도)_2022-2024_결산_v1.csv"
            path.write_text(
                "item,element_id,currency,2022,2023,2024\n"
                "공사,dart_PurchaseOfConstructionInProgress,KRW,44039229271,-,-\n"
                "기타,dart_PurchaseOfOtherPropertyPlantAndEquipment,KRW,12,-,-\n"
                "취득,ifrs_PurchaseOfTreasuryShares,KRW,4228703020,-,0\n"
                "배당,ifrs-full_DividendsPaid,KRW,-15,-,-\n"
                "보통주배당,ifrs-full_DividendsPaidOrdinaryShares,KRW,-13,-,-16178555520\n"
                "배당,ifrs_DividendsPaidToEquityHoldersOfParentClassifiedAsFinancingActivities,KRW,-,-21,-\n",
                encoding="utf-8-sig")
            f = company_annual(root, "001A00")
            self.assertTrue(f.capex.isna().all())
            np.testing.assert_allclose(f.buyback, [4228703020, np.nan, 0], equal_nan=True)
            np.testing.assert_allclose(f["div"], [15, 21, 16178555520])

    def test_prior_year_cutoff_and_gap(self):
        current = pd.DataFrame({
            "stock_code": ["001", "002", "003"], "fy": 2023, "F": pd.Timestamp("2024-06-28"),
            "assets": 150, "ni": 15, "rev": 200, "liab": 5, "cfo": 4, "est_dt": "20000101",
            "div": 0, "buyback": 0, "capex": 0, "intang": 0, "rcept_date": pd.Timestamp("2024-03-01"),
        })
        previous = pd.DataFrame({
            "reprt_code": "11011", "march_closing": False,
            "stock_code": current.stock_code, "fy": [2022, 2022, 2021], "rev": 100, "assets": 50,
            "rcept_date": pd.to_datetime(["2024-06-27", "2024-06-28", "2023-03-10"]),
        })
        rows = financial_features(current, previous)
        np.testing.assert_allclose(rows.roa, [0.15, 0.1, 0.1])
        np.testing.assert_allclose(rows.rev_g, [1, np.nan, np.nan], equal_nan=True)
        self.assertTrue(rows.inv_share.isna().all())

        for field, value in [("reprt_code", "11014"), ("march_closing", True)]:
            blocked = financial_features(current, previous.assign(**{field: value}))
            self.assertTrue(blocked.rev_g.isna().all())
            self.assertTrue(blocked.previous_blocked.iloc[0])

    def test_march_transition_from_quarterly_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "주식회사_분기_자료.csv").write_text(
                "item,2019Q1,2020Q1,2020Q4\n"
                "rcept_no_reprt_code,20190512000001_11013,20200602000000_11011,20210303000000_11011\n",
                encoding="utf-8-sig",
            )
            self.assertEqual(march_closings(folder), {"2020"})

    def test_share_filing_matches_selected_row(self):
        receipt = "20240312000001"
        row = dict(se="보통주", istc_totqy="1,000", rcept_no=receipt, stlm_dt="2023-12-31")
        wrong_month = dict(row, stlm_dt="2023-03-31", istc_totqy="777")
        wrong_receipt = dict(row, rcept_no="20240701000123", istc_totqy="888")
        total = dict(row, se="합계", istc_totqy="1,200")
        preferred = dict(row, se="우선주", istc_totqy="200")
        rejected = [wrong_month, wrong_receipt, total, preferred]
        for label in ["보통주식", "의결권이 있는주식(보통주)", "보통\n주", "기명식보통주"]:
            picked = select_shares(rejected + [dict(row, se=label)], 2023, receipt)
            self.assertEqual(picked[:2], (1000, "20240312"))
        self.assertTrue(pd.isna(select_shares(rejected, 2023, receipt)[0]))
        conflict = [row, dict(row, istc_totqy="1,001")]
        self.assertTrue(pd.isna(select_shares(conflict, 2023, receipt)[0]))

    def test_unit_spike_is_not_a_split(self):
        frame = pd.DataFrame({
            "stock_code": "001", "fy": [2023, 2024, 2025], "capital": 200, "equity": 500,
            "shares_dart": [1000., 1_000_000_000., 1000.],
        })
        mask = scale_outliers(frame)
        self.assertEqual(mask.tolist(), [False, True, False])
        frame.loc[mask, "shares_dart"] = np.nan
        np.testing.assert_allclose(adjustment_factors(frame), [1, 1, 1])

    def test_non_traded_prices_are_never_candidates(self):
        frame = pd.DataFrame({"close": [9, 9, 9, None, 0], "volume": [0, 4, None, 1, 7]})
        self.assertEqual(traded_only(frame).index.tolist(), [1])

    def test_a_change_in_count_alone_is_not_a_split(self):
        data = pd.DataFrame({"stock_code": "001", "fy": [2017, 2018, 2019],
                             "shares_dart": [100., 200., 1000.], "scale_outlier": False})
        np.testing.assert_allclose(adjustment_factors(data), 1)
        checked = checked_shares(data, pd.Series({"001": 1000}))
        np.testing.assert_allclose(checked.common_shares, [np.nan, np.nan, 1000], equal_nan=True)

    def test_merger_shares_never_replace_ordinary_shares(self):
        data = pd.DataFrame({"stock_code": "002420", "fy": [2024, 2025],
                             "shares_dart": [5558848., 5969948.], "scale_outlier": False})
        checked = checked_shares(data, pd.Series({"002420": 31167884}))
        np.testing.assert_allclose(checked.common_shares, [5558848., 5969948.])
        checked = checked_shares(data, pd.Series({"002420": 5969948}))
        np.testing.assert_allclose(checked.common_shares, [5558848., 5969948.])

    def test_split_and_bonus_multiply_once(self):
        data = pd.DataFrame({"stock_code": "001790", "fy": [2017, 2020, 2021],
                             "shares_dart": [8840002., 8969658., 89696580.], "scale_outlier": False})
        checked = checked_shares(data, pd.Series({"001790": 89696580}))
        np.testing.assert_allclose(checked.adj_k, [10, 10, 1])
        np.testing.assert_allclose(checked.common_shares, [88400020, 89696580, 89696580])

    def test_earlier_balance_excluded_even_if_later_change_reverses(self):
        data = pd.DataFrame({"stock_code": "999", "fy": [2017, 2018, 2019],
                             "shares_dart": [100., 118., 85.], "scale_outlier": False})
        checked = checked_shares(data, pd.Series({"999": 100}))
        np.testing.assert_allclose(checked.common_shares, [np.nan, np.nan, 85], equal_nan=True)


class DisclosureTest(unittest.TestCase):
    def test_clean_editor_directives_without_altering_cached_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "business.json"
            text = "제품 ◆click◆『수주상황』 삽입 11011#*_수주상황.dsl 제조"
            path.write_text(json.dumps({"business": text}), encoding="utf-8")
            self.assertEqual(business_text(path), "제품 제조")
            self.assertEqual(json.loads(path.read_text())["business"], text)

    @patch("valuation.fetch.dart")
    def test_only_missing_documents_are_requested(self, request):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            old, new = "20250320000001", "20250320000002"
            (path / f"{old}.json").write_text("{}", encoding="utf-8")
            session = Mock()
            with patch("builtins.print"):
                self.assertEqual(fetch_missing_docs(session, "", path, [old, new, new]), 1)
            request.assert_called_once_with(session, "", path / f"{new}.json", "document.xml", rcept_no=new)

    def test_modern_document_keeps_only_business_prose(self):
        xml = ("<TITLE>II. 사업의 내용</TITLE><TITLE>1. 사업의 개요</TITLE>"
               "<P>반도체</P><TABLE>수치</TABLE> 제조<TITLE>2. 주요 제품</TITLE>기타")
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("123.xml", xml.encode())
        self.assertEqual(document(stream.getvalue(), "123")["business"], "반도체 제조")

    def test_legacy_section(self):
        xml = "<TITLE>II. 사업의 내용</TITLE>금속 가공<TITLE>III. 재무</TITLE>요약"
        self.assertEqual(business_section(xml.encode("cp949")), "금속 가공")

    @patch("valuation.fetch.time.sleep")
    def test_cache_and_limit(self, _sleep):
        session = Mock()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "company.json"
            session.get.return_value.json.return_value = {"status": "020"}
            with self.assertRaises(SystemExit):
                dart(session, "", path, "company.json")
            self.assertFalse(path.exists())
            session.get.return_value.json.return_value = {"status": "013"}
            dart(session, "", path, "company.json")
            dart(session, "", path, "company.json")
            self.assertEqual(session.get.call_count, 2)


class ValuationTest(unittest.TestCase):
    def test_excludes_self_and_unavailable_values(self):
        df = pd.DataFrame({"log_q": np.arange(12, dtype=float), "ksic2": "10", "ksic3": "101"})
        sim = np.ones((12, 12))
        pool = np.ones(12, bool)
        pool[-1] = False
        sims = {2020: (df.index.to_numpy(), sim, sim)}

        def features():
            return peer_features(df, sims, pool, [0], np.random.default_rng(42))

        original = features()
        df.loc[[0, 11], "log_q"] = [-1e9, 1e9]
        pd.testing.assert_frame_equal(features(), original)
        self.assertEqual(original.at[0, "pool_med"], 5.5)
        self.assertEqual(relative(original).at[0, "nb_med"], 0)
        self.assertEqual(original.at[0, "txk_med"], original.at[0, "k2k_med"])

    def test_hit_rate_is_a_log_interval(self):
        frame = pd.DataFrame({"log_q": 0, "pool_med": np.log([0.79, 0.81, 1.24, 1.26])})
        self.assertEqual(metrics(frame, "pool_med")["within25"], 0.5)

    def test_paired_cluster_bootstrap_direction(self):
        frame = pd.DataFrame({"stock_code": ["001", "001", "002"], "log_q": 0, "a": 0, "b": 1})
        self.assertEqual(boot_mdae_diff(frame, "a", "b", n=100), (-1, -1, -1, 0))


if __name__ == "__main__":
    unittest.main()
