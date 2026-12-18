"""Documented unit changes for the frozen price history through 2026-12-15.

Each factor converts one share held before the event to the new price unit.
The fiscal input is a Dec 31 balance. Actions in year Y therefore rescale
balances for Y-1 and earlier. This is a partial register, not an event feed.
"""
# (stock_code, effective year, event type, numerator, denominator, disclosure)
ACTIONS = (
    ("000670", 2025, "split", 10, 1, "https://kind.krx.co.kr/external/2025/04/24/000185/20250424000330/68155.htm"),
    ("000860", 2025, "split", 2, 1, "https://kind.krx.co.kr/external/2026/03/18/002012/20260318009296/11011.htm"),
    ("001000", 2026, "reverse", 1, 5, "https://kind.krx.co.kr/external/2026/07/23/000479/20260723001108/00591.htm"),
    ("001130", 2026, "split", 10, 1, "https://kind.krx.co.kr/external/2026/05/15/002715/20260515006177/11013.htm"),
    ("001380", 2026, "reverse", 1, 2, "https://kind.krx.co.kr/external/2026/05/06/000170/20260506000288/68155.htm"),
    ("001390", 2023, "split", 5, 1, "https://www.paxnet.co.kr/news/001390/disclosureView?articleId=20230824062665&currentPageNo=1&objId=A20230824062665&stockCode=001390"),
    ("001460", 2024, "split", 10, 1, "https://samara.kr/disclosure/20240814003577"),
    ("001790", 2021, "split", 5, 1, "https://kind.krx.co.kr/external/2021/05/17/000651/20210517001488/11013.htm"),
    ("001790", 2021, "bonus", 2, 1, "https://kind.krx.co.kr/external/2021/05/17/000651/20210517001488/11013.htm"),
    ("002200", 2023, "split", 10, 1, "https://www.paxnet.co.kr/news/002200/disclosureView?articleId=20230414034798&currentPageNo=1&objId=A20230414034798&stockCode=002200"),
    ("002310", 2024, "split", 5, 1, "https://kind.krx.co.kr/external/2024/04/26/000450/20240426001219/00634.htm"),
    ("002420", 2021, "split", 10, 1, "https://kind.krx.co.kr/external/2021/08/13/001552/20210813004331/11012.htm"),
    ("003200", 2023, "split", 10, 1, "https://kind.krx.co.kr/external/2023/04/24/000075/20230424000104/00650.htm"),
    ("003920", 2024, "split", 10, 1, "https://kind.krx.co.kr/external/2024/11/15/000107/20241115000180/68155.htm"),
    ("005800", 2022, "split", 10, 1, "https://www.paxnet.co.kr/news/005800/disclosureView?articleId=20220413033957&currentPageNo=1&objId=A20220413033957&stockCode=005800"),
    ("005880", 2020, "split", 10, 1, "https://www.edaily.co.kr/news/read?mediaCodeNo=257&newsId=03998326625866664"),
    ("005930", 2018, "split", 50, 1, "https://kind.krx.co.kr/external/2018/05/15/001849/20180515003807/11013.htm"),
    ("011370", 2026, "reverse", 1, 5, "https://kind.krx.co.kr/external/2026/07/14/000163/20260714000243/00591.htm"),
    ("025900", 2024, "split", 5, 2, "https://kind.krx.co.kr/external/2024/05/02/000682/20240502001733/70764.htm"),
    ("027580", 2026, "reverse", 1, 5, "https://kind.krx.co.kr/external/2026/05/14/000688/20260514001551/11013.htm"),
)

# Merger shares are new units issued for consideration. Strip them ONLY from
# the listing cross-check when the archived pre/post balances reconcile.
# (code, issued, pre-issue shares, new shares, source)
ISSUES = (
    ("002420", "2026-08-10", 5_969_948, 25_197_936, "https://stock.mk.co.kr/news/disclosure/template/1123442"),
)
