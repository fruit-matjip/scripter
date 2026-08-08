"""KRX 데이터 수집 — 로컬 실행 전용.

⚠️ 이 스크립트는 개발 컨테이너에서 실행할 수 없다. 외부 네트워크가 차단되어
   있어 KRX·DART·네이버 어느 쪽에도 접근할 수 없다. **형 PC에서 돌려야 한다.**

⚠️ 이 파일은 네트워크가 없는 환경에서 작성되어 **실행 검증이 되지 않았다.**
   pykrx의 함수 시그니처가 버전에 따라 다르므로 첫 실행 시 조정이 필요할 수
   있다. 조정했다면 그 내용을 커밋에 남길 것.

사전 준비
---------
    pip install pykrx numpy

    # pykrx는 KRX 데이터 계정을 요구한다 (http://data.krx.co.kr 회원가입)
    export KRX_ID=...
    export KRX_PW=...

사용
----
    python tools/fetch_data.py --from 2015-01-01 --to 2025-12-31 --out data/krx.npz

생존편향 차단
------------
    종목 목록을 **날짜별로** 조회해서 합집합을 만든다. 오늘의 상장 목록만
    쓰면 그 기간에 상장폐지된 종목이 통째로 빠져 생존 편향이 생긴다
    (규칙서 §10-1). 이 스크립트의 존재 이유의 절반이 이것이다.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timedelta

import numpy as np

TICKER_SCAN_STEP_DAYS = 30   # 상장/폐지 포착 주기. 짧을수록 정확, 느림.


def _ymd(d: date) -> str:
    return d.strftime("%Y%m%d")


def historical_universe(start: date, end: date, step_days: int) -> tuple[list[str], dict[str, date]]:
    """기간 내 **한 번이라도 상장되어 있던** 전 종목과 최초 관측일.

    step_days 간격으로 그날의 상장 목록을 조회해 합집합을 만든다.
    """
    from pykrx import stock

    seen: dict[str, date] = {}
    d = start
    while d <= end:
        try:
            for tk in stock.get_market_ticker_list(_ymd(d), market="ALL"):
                seen.setdefault(tk, d)
        except Exception as e:  # 휴장일 등
            print(f"  {d} 조회 실패({type(e).__name__}) — 건너뜀", file=sys.stderr)
        d += timedelta(days=step_days)
    return sorted(seen), seen


def fetch(start: date, end: date, out_path: str, step_days: int) -> None:
    from pykrx import stock

    print(f"[1/3] 기간 내 전체 종목 스캔 ({step_days}일 간격)...")
    tickers, first_seen = historical_universe(start, end, step_days)
    print(f"      종목 {len(tickers)}개 (상장폐지 포함)")

    print("[2/3] 종목별 시계열 수집...")
    frames: dict[str, object] = {}
    all_dates: set[date] = set()
    for i, tk in enumerate(tickers, 1):
        if i % 100 == 0:
            print(f"      {i}/{len(tickers)}")
        try:
            # adjusted=True 필수. 수정주가가 아니면 PricePanel이 생성을 거부한다.
            ohlcv = stock.get_market_ohlcv(_ymd(start), _ymd(end), tk, adjusted=True)
            if ohlcv is None or len(ohlcv) == 0:
                continue
            cap = stock.get_market_cap(_ymd(start), _ymd(end), tk)
            fund = stock.get_market_fundamental(_ymd(start), _ymd(end), tk)
            frames[tk] = (ohlcv, cap, fund)
            all_dates.update(d.date() for d in ohlcv.index)
        except Exception as e:
            print(f"      {tk} 실패: {type(e).__name__} {e}", file=sys.stderr)

    if not frames:
        raise SystemExit("수집된 데이터가 없다. KRX_ID/KRX_PW 설정과 네트워크를 확인할 것.")

    print("[3/3] 행렬 조립 및 저장...")
    dates = sorted(all_dates)
    di = {d: i for i, d in enumerate(dates)}
    keep = sorted(frames)
    n_d, n_t = len(dates), len(keep)

    arrs = {k: np.full((n_d, n_t), np.nan) for k in
            ("open", "high", "low", "close", "value", "market_cap", "per", "pbr")}

    col = {"open": "시가", "high": "고가", "low": "저가", "close": "종가", "value": "거래대금"}
    for j, tk in enumerate(keep):
        ohlcv, cap, fund = frames[tk]
        idx = [di[d.date()] for d in ohlcv.index]
        for key, kcol in col.items():
            if kcol in ohlcv:
                arrs[key][idx, j] = ohlcv[kcol].to_numpy(dtype=float)
        if cap is not None and "시가총액" in cap:
            ci = [di[d.date()] for d in cap.index if d.date() in di]
            arrs["market_cap"][ci, j] = cap["시가총액"].to_numpy(dtype=float)[:len(ci)]
        if fund is not None:
            fi = [di[d.date()] for d in fund.index if d.date() in di]
            for key, kcol in (("per", "PER"), ("pbr", "PBR")):
                if kcol in fund:
                    arrs[key][fi, j] = fund[kcol].to_numpy(dtype=float)[:len(fi)]

    np.savez_compressed(
        out_path,
        tickers=np.array(keep),
        dates=np.array([d.isoformat() for d in dates]),
        listed_since=np.array([first_seen[t].isoformat() for t in keep]),
        adjusted=np.array([True]),
        **arrs,
    )
    print(f"저장 완료: {out_path}  ({n_d} 거래일 × {n_t} 종목)")
    print("\n주의: listed_since는 스캔 간격 기준 '최초 관측일'이며 실제 상장일이 아니다.")
    print("      §1-1의 '상장 3년 이상' 판정에 쓰려면 정확한 상장일을 별도로 받아야 한다.")


def main() -> None:
    p = argparse.ArgumentParser(description="KRX 과거 데이터 수집 (로컬 실행 전용)")
    p.add_argument("--from", dest="start", required=True, help="YYYY-MM-DD")
    p.add_argument("--to", dest="end", required=True, help="YYYY-MM-DD")
    p.add_argument("--out", default="data/krx.npz")
    p.add_argument("--step-days", type=int, default=TICKER_SCAN_STEP_DAYS,
                   help="종목 스캔 간격. 짧을수록 폐지 종목 포착이 정확하다.")
    a = p.parse_args()

    fetch(
        datetime.strptime(a.start, "%Y-%m-%d").date(),
        datetime.strptime(a.end, "%Y-%m-%d").date(),
        a.out,
        a.step_days,
    )


if __name__ == "__main__":
    main()
