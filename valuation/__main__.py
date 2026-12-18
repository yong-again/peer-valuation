"""Command-line interface for the replication package."""

import argparse
import os
from pathlib import Path

REFERENCE = Path(__file__).resolve().parents[1] / "reference"


def verify(output):
    import pandas as pd

    tables = sorted(REFERENCE.glob("*.csv"))
    if not tables:
        raise SystemExit("비교할 이전 실행의 집계 CSV를 reference/에 넣어 주세요.")
    for path in tables:
        expected = pd.read_csv(path)
        actual = pd.read_csv(output / path.name)
        try:
            pd.testing.assert_frame_equal(actual, expected, rtol=1e-9, atol=1e-12)
        except AssertionError as exc:
            raise SystemExit(f"{path.name} 불일치\n{exc}") from None
        print(f"일치  {path.name}")


def main():
    parser = argparse.ArgumentParser(description="비교기업 선정과 기업가치 추정")
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run", help="표본 구성, 모형 학습, 검증 및 그림 생성")
    fetch = commands.add_parser("fetch", help="누락된 외부 자료 수집 (별도 설치 및 DART 키 필요)")
    fetch.add_argument("--documents-only", action="store_true", help="기존 외부 자료를 사용해 빠진 사업보고서만 수집")
    figures = commands.add_parser("figures", help="실행 결과에서 그림 다시 생성")
    check = commands.add_parser("verify", help="실행 결과와 기준 표 비교")
    for sub in [run, fetch]:
        sub.add_argument("--data-root", type=Path, default=Path("."), help="과제 자료와 data 폴더의 상위 경로")
    for sub in [run, figures, check]:
        sub.add_argument("--output", type=Path, default=Path("outputs"), help="실험 결과 폴더")
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if args.action in ("fetch", "run"):
        if not (args.data_root / "financial_csv_500_companies" / "companies.json").is_file():
            parser.error("과제 자료가 없습니다. --data-root 경로를 확인하세요.")
    if args.action == "fetch":
        from .fetch import collect
        collect(args.data_root, documents_only=args.documents_only)
        return
    output = args.output.resolve()
    if output == REFERENCE or REFERENCE in output.parents:
        parser.error("reference는 읽기 전용입니다. 다른 경로를 지정하세요.")
    if args.action == "verify":
        verify(output)
        return
    output.mkdir(exist_ok=True, parents=True)
    if args.action == "run":
        from .experiment import run
        from .sample import build_sample
        run(build_sample(args.data_root, output), output)
    from .figures import draw
    source = output
    if args.action == "figures" and not (output / "peer_k_curve.csv").is_file():
        if not (REFERENCE / "peer_k_curve.csv").is_file():
            parser.error("먼저 run으로 결과를 생성하거나 --output으로 기존 결과 폴더를 지정하세요.")
        source = REFERENCE
    draw(source, output / "figures")
    print(f"저장 위치  {output}")


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        raise SystemExit(f"필요한 파일이 없습니다. {exc.filename}") from None
