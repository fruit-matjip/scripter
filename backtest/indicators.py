"""지표 계산 — 규칙서 §2-2 판정식의 구현.

시프트 규약을 함수 이름에 박아둔다. 규칙서 §2-2 D는 "RSI(14, **전일** 종가
기준)"이고 E는 "종가 > **전일** 종가"다. 이 하루 차이를 코드에서 놓치면
미래참조가 되므로, 호출부에서 인덱싱으로 처리하지 않고 전용 함수를 쓴다.

모든 함수는 계산 불가 시 None을 돌려준다 (데이터 부족, 거래정지 구간 등).
호출부는 None을 "조건 불충족"으로 처리한다 — 모르면 사지 않는다.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "sma", "sma_series", "rsi_wilder", "rsi_prev_day", "atr_wilder",
    "pct_change", "rolling_max", "rolling_min", "percentile_rank", "clean_tail",
]


def clean_tail(x: np.ndarray) -> np.ndarray:
    """마지막 NaN 이후의 연속 구간만 반환.

    선행 NaN(상장 전)과 중간 NaN(거래정지)을 모두 잘라낸다. 거래정지를
    사이에 둔 값으로 지표를 이어 계산하면 정지 기간이 없었던 것처럼
    처리되므로, 정지 이후 구간만 쓴다.
    """
    if x.size == 0:
        return x
    bad = np.isnan(x)
    if not bad.any():
        return x
    last_bad = int(np.max(np.nonzero(bad)[0]))
    return x[last_bad + 1:]


def sma(x: np.ndarray, n: int) -> float | None:
    """단순이동평균의 마지막 값 (§2-2 A/B: MA200, MA60)."""
    x = clean_tail(x)
    if x.size < n:
        return None
    return float(np.mean(x[-n:]))


def sma_series(x: np.ndarray, n: int) -> np.ndarray | None:
    """SMA 전체 시리즈. §2-2 B(MA200의 20일 전 대비 상승) 판정용."""
    x = clean_tail(x)
    if x.size < n:
        return None
    c = np.cumsum(np.insert(x, 0, 0.0))
    return (c[n:] - c[:-n]) / n


def rsi_wilder(closes: np.ndarray, n: int = 14) -> float | None:
    """Wilder RSI의 마지막 값. closes의 **마지막 원소 시점** 기준."""
    x = clean_tail(closes)
    if x.size < n + 1:
        return None

    delta = np.diff(x)
    gain = np.clip(delta, 0.0, None)
    loss = np.clip(-delta, 0.0, None)

    avg_gain = float(np.mean(gain[:n]))
    avg_loss = float(np.mean(loss[:n]))
    for i in range(n, delta.size):
        avg_gain = (avg_gain * (n - 1) + gain[i]) / n
        avg_loss = (avg_loss * (n - 1) + loss[i]) / n

    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0.0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def rsi_prev_day(closes_through_today: np.ndarray, n: int = 14) -> float | None:
    """규칙서 §2-2 D: RSI(14, **전일** 종가 기준).

    당일 종가를 제외하고 계산한다. D(전일까지 과매도)와 E(당일 반등)를
    분리하기 위한 것이므로, 당일 종가를 넣으면 조건 자체가 무의미해진다.
    """
    if closes_through_today.size < 2:
        return None
    return rsi_wilder(closes_through_today[:-1], n)


def atr_wilder(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, n: int = 20
) -> float | None:
    """Wilder ATR의 마지막 값 (§2-2 G, §3-1, §5-1)."""
    if not (high.size == low.size == close.size):
        raise ValueError("high/low/close 길이가 다르다")
    valid = ~(np.isnan(high) | np.isnan(low) | np.isnan(close))
    if not valid.any():
        return None
    bad = ~valid
    if bad.any():
        start = int(np.max(np.nonzero(bad)[0])) + 1
        high, low, close = high[start:], low[start:], close[start:]
    if close.size < n + 1:
        return None

    prev_close = close[:-1]
    tr = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - prev_close), np.abs(low[1:] - prev_close)),
    )
    atr = float(np.mean(tr[:n]))
    for i in range(n, tr.size):
        atr = (atr * (n - 1) + tr[i]) / n
    return atr


def pct_change(x: np.ndarray, n: int) -> float | None:
    """최근 n거래일 수익률 (§2-2 F: 5일 수익률 > −15%)."""
    x = clean_tail(x)
    if x.size < n + 1 or x[-n - 1] == 0:
        return None
    return float(x[-1] / x[-n - 1] - 1.0)


def rolling_max(x: np.ndarray, n: int) -> float | None:
    """최근 n거래일 최고값 (§2-2 C: 60일 최고 종가)."""
    x = clean_tail(x)
    if x.size < n:
        return None
    return float(np.max(x[-n:]))


def rolling_min(x: np.ndarray, n: int) -> float | None:
    """최근 n거래일 최저값 (§3-1: 20일 최저 종가)."""
    x = clean_tail(x)
    if x.size < n:
        return None
    return float(np.min(x[-n:]))


def percentile_rank(values: np.ndarray, x: float) -> float | None:
    """유니버스 내 백분위 (0.0 = 최저, 1.0 = 최고).

    §1-3: PBR/PER이 **상위 30%(고평가)면 제외** → rank >= 0.70 이면 배제.
    §5-2: 보유 종목이 **상위 20%**에 들면 K를 조인다 → rank >= 0.80.

    절대값 기준을 쓰지 않는 이유는 규칙서 §1-3 참조 — 시장 전체가
    재평가되면 절대 기준은 통째로 틀린다.
    """
    v = values[~np.isnan(values)]
    if v.size == 0 or np.isnan(x):
        return None
    return float(np.sum(v < x) / v.size)
