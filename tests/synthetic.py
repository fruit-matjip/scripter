"""테스트용 합성 데이터 생성기.

실데이터로는 "미래참조가 없다"를 증명할 수 없다. 미래를 알고 만든 데이터로
통제된 실험을 해야 증명이 된다. 이 모듈은 그 실험 재료를 만든다.

난수는 항상 고정 시드를 쓴다. 테스트가 재현되지 않으면 검증이 아니다.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np

from backtest.data import FinancialRecord, PricePanel


def trading_days(start: date, n: int) -> list[date]:
    """주말을 뺀 거래일 n개. (공휴일은 무시 — 테스트 목적상 불필요)"""
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


def random_walk(n: int, *, seed: int, start: float = 50_000.0,
                drift: float = 0.0003, vol: float = 0.02) -> np.ndarray:
    rng = np.random.default_rng(seed)
    steps = rng.normal(drift, vol, n)
    return start * np.exp(np.cumsum(steps))


def ohlc_from_close(close: np.ndarray, *, seed: int) -> tuple[np.ndarray, ...]:
    """종가에서 시/고/저를 만든다. high >= max(open, close) 불변식을 지킨다."""
    rng = np.random.default_rng(seed)
    prev = np.concatenate(([close[0]], close[:-1]))
    open_ = prev * (1.0 + rng.normal(0.0, 0.004, close.size))
    hi = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.006, close.size)))
    lo = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.006, close.size)))
    return open_, hi, lo


def make_panel(
    n_days: int = 400,
    tickers: tuple[str, ...] = ("000001", "000002", "000003"),
    *,
    seed: int = 42,
    start_date: date = date(2020, 1, 2),
    delisted: dict[str, int] | None = None,   # ticker -> 상장폐지 거래일 인덱스
    listed_from: dict[str, int] | None = None,  # ticker -> 상장 거래일 인덱스
) -> PricePanel:
    """합성 가격 패널.

    delisted / listed_from 으로 상장·폐지 구간을 만들어 생존편향을 테스트한다.
    해당 구간은 NaN이 되며, NaN 여부가 곧 상장 여부다.
    """
    delisted = delisted or {}
    listed_from = listed_from or {}
    dates = trading_days(start_date, n_days)
    n_t = len(tickers)

    o = np.empty((n_days, n_t))
    h = np.empty((n_days, n_t))
    lo = np.empty((n_days, n_t))
    c = np.empty((n_days, n_t))
    val = np.empty((n_days, n_t))
    cap = np.empty((n_days, n_t))

    listed_since: dict[str, date] = {}
    for j, tk in enumerate(tickers):
        close = random_walk(n_days, seed=seed + j)
        oj, hj, lj = ohlc_from_close(close, seed=seed + 1000 + j)
        o[:, j], h[:, j], lo[:, j], c[:, j] = oj, hj, lj, close
        val[:, j] = 5_000_000_000.0
        cap[:, j] = close * 2_000_000.0

        lo_idx = listed_from.get(tk, 0)
        hi_idx = delisted.get(tk, n_days)
        if lo_idx > 0:
            o[:lo_idx, j] = h[:lo_idx, j] = lo[:lo_idx, j] = c[:lo_idx, j] = np.nan
            val[:lo_idx, j] = cap[:lo_idx, j] = np.nan
        if hi_idx < n_days:
            o[hi_idx:, j] = h[hi_idx:, j] = lo[hi_idx:, j] = c[hi_idx:, j] = np.nan
            val[hi_idx:, j] = cap[hi_idx:, j] = np.nan
        listed_since[tk] = dates[lo_idx]

    return PricePanel(
        tickers=tuple(tickers), dates=tuple(dates),
        open=o, high=h, low=lo, close=c, value=val, market_cap=cap,
        adjusted=True, listed_since=listed_since,
    )


def truncate(panel: PricePanel, n_days: int) -> PricePanel:
    """패널을 앞에서 n_days 거래일만 남기고 자른다.

    절단 불변성 테스트의 핵심 도구. "미래를 아예 존재하지 않게 만든"
    패널에서 계산한 값이 원본과 같아야 미래참조가 없는 것이다.
    """
    return PricePanel(
        tickers=panel.tickers,
        dates=panel.dates[:n_days],
        open=panel.open[:n_days].copy(),
        high=panel.high[:n_days].copy(),
        low=panel.low[:n_days].copy(),
        close=panel.close[:n_days].copy(),
        value=panel.value[:n_days].copy(),
        market_cap=panel.market_cap[:n_days].copy(),
        adjusted=panel.adjusted,
        listed_since=dict(panel.listed_since),
    )


def make_financials() -> list[FinancialRecord]:
    """PIT 테스트용. 2023Q2는 흑자, 2023Q3부터 적자로 돌아선 종목.

    핵심은 **공시 지연**이다. 2023Q3 실적(적자)은 2023-11-14에야 공시된다.
    2023-10-01에 그 사실을 알 수 있었다고 처리하면 미래참조다.
    """
    return [
        FinancialRecord("000001", "2023Q2", date(2023, 8, 14), 5_000_000_000, 80.0, False, False),
        FinancialRecord("000001", "2023Q3", date(2023, 11, 14), -3_000_000_000, 210.0, False, False),
        FinancialRecord("000002", "2023Q2", date(2023, 8, 14), 9_000_000_000, 60.0, False, False),
    ]
