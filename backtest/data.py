"""데이터 계층 — 미래참조·생존편향 방화벽.

규칙서 §9-② "생존편향·미래참조·수정주가·재무발표시점 4종 편향 차단"의 구현.

설계 원칙:
    편향은 "조심해서" 막지 않는다. 구조적으로 불가능하게 만든다.
    시뮬레이션 시점 이후의 데이터에 접근하면 LookAheadError가 발생한다.

이 모듈은 네트워크에 접근하지 않는다. 데이터 수집은 tools/fetch_data.py 담당.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
from datetime import date

import numpy as np


class LookAheadError(RuntimeError):
    """시뮬레이션 시점 이후의 데이터를 요청했다."""


class UnadjustedPriceError(RuntimeError):
    """수정주가가 아닌 데이터로 백테스트를 시도했다."""


# ---------------------------------------------------------------------------
# 가격 패널
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PricePanel:
    """전 종목 × 전 거래일 가격 행렬.

    상장폐지 종목을 **포함해야 한다**. 현재 상장된 종목만 담으면 생존 편향이
    발생하며, 규칙서 §10에 따르면 눌림목 전략에서 이 왜곡은 특히 치명적이다.

    미상장/상장폐지 구간은 NaN으로 둔다. NaN 여부가 곧 상장 여부다.
    """

    tickers: tuple[str, ...]
    dates: tuple[date, ...]          # 거래일. 오름차순, 중복 없음.
    open: np.ndarray                 # [n_dates, n_tickers] float64
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    value: np.ndarray                # 거래대금(원)
    market_cap: np.ndarray           # 시가총액(원)
    adjusted: bool                   # 수정주가 여부. False면 사용 거부.
    listed_since: dict[str, date] = field(default_factory=dict)  # 상장일(§1-1 3년 조건)

    def __post_init__(self) -> None:
        if not self.adjusted:
            raise UnadjustedPriceError(
                "수정주가가 아닌 데이터는 사용할 수 없다. "
                "액면분할·유상증자가 가짜 급락으로 잡혀 §2-2 F(5일 −15%)와 "
                "§4 손절을 오작동시킨다."
            )
        n_d, n_t = len(self.dates), len(self.tickers)
        for name in ("open", "high", "low", "close", "value", "market_cap"):
            arr = getattr(self, name)
            if arr.shape != (n_d, n_t):
                raise ValueError(f"{name}.shape={arr.shape}, expected {(n_d, n_t)}")
        if list(self.dates) != sorted(set(self.dates)):
            raise ValueError("dates는 중복 없이 오름차순이어야 한다")

    @property
    def ticker_index(self) -> dict[str, int]:
        return {t: i for i, t in enumerate(self.tickers)}

    def date_index(self, d: date) -> int:
        """d 이하의 마지막 거래일 인덱스. 없으면 -1."""
        return bisect_right(self.dates, d) - 1

    def view_at(self, d: date) -> "AsOfView":
        """d 시점의 방화벽 뷰를 만든다."""
        i = self.date_index(d)
        if i < 0:
            raise LookAheadError(f"{d}는 데이터 시작({self.dates[0]}) 이전이다")
        return AsOfView(self, i)


# ---------------------------------------------------------------------------
# 시점 방화벽
# ---------------------------------------------------------------------------


class AsOfView:
    """t 시점에서 '그때 알 수 있었던 것'만 반환하는 뷰.

    모든 접근자는 t를 **포함하는** 과거만 돌려준다.
    t 이후를 요청하면 LookAheadError.

    규칙서 §2-4: 신호는 장 마감 후 계산한다. 따라서 당일 종가는 알 수 있다.
    당일 시가/고가/저가도 알 수 있다. **다음날 시가는 알 수 없다.**
    """

    __slots__ = ("_panel", "_t", "_ti")

    def __init__(self, panel: PricePanel, t_idx: int) -> None:
        if not 0 <= t_idx < len(panel.dates):
            raise IndexError(f"t_idx={t_idx} out of range")
        self._panel = panel
        self._t = t_idx
        self._ti = panel.ticker_index

    @property
    def date(self) -> date:
        return self._panel.dates[self._t]

    @property
    def t_index(self) -> int:
        return self._t

    # -- 시리즈 접근 --------------------------------------------------------

    def _series(self, field_name: str, ticker: str, lookback: int | None) -> np.ndarray:
        """ticker의 field를 t까지(포함) 반환. lookback이 있으면 최근 n개."""
        j = self._ti.get(ticker)
        if j is None:
            raise KeyError(f"unknown ticker: {ticker}")
        arr = getattr(self._panel, field_name)
        end = self._t + 1                      # <-- 방화벽. t 이후는 절대 안 나간다.
        start = 0 if lookback is None else max(0, end - lookback)
        return arr[start:end, j]

    def closes(self, ticker: str, lookback: int | None = None) -> np.ndarray:
        return self._series("close", ticker, lookback)

    def highs(self, ticker: str, lookback: int | None = None) -> np.ndarray:
        return self._series("high", ticker, lookback)

    def lows(self, ticker: str, lookback: int | None = None) -> np.ndarray:
        return self._series("low", ticker, lookback)

    def opens(self, ticker: str, lookback: int | None = None) -> np.ndarray:
        return self._series("open", ticker, lookback)

    def values(self, ticker: str, lookback: int | None = None) -> np.ndarray:
        return self._series("value", ticker, lookback)

    def market_cap(self, ticker: str) -> float:
        return float(self._series("market_cap", ticker, 1)[-1])

    # -- 유니버스 ----------------------------------------------------------

    def listed_tickers(self) -> list[str]:
        """t 시점에 상장되어 거래된 종목.

        생존 편향 차단의 핵심. 오늘 상장폐지된 종목이라도 t 시점에 살아
        있었다면 여기 포함된다. 반대로 t 시점에 아직 상장 전이면 제외된다.
        """
        row = self._panel.close[self._t]
        return [tk for tk, ok in zip(self._panel.tickers, ~np.isnan(row)) if ok]

    def listed_years(self, ticker: str) -> float | None:
        """상장 경과 연수(§1-1: 3년 이상)."""
        since = self._panel.listed_since.get(ticker)
        if since is None:
            return None
        return (self.date - since).days / 365.25

    # -- 금지된 접근 --------------------------------------------------------

    def future(self, *_args, **_kwargs):  # pragma: no cover - 존재 자체가 문서
        raise LookAheadError(
            "미래 데이터 접근은 지원하지 않는다. "
            "다음날 시가가 필요하면 Executor를 통해서만 접근한다."
        )


# ---------------------------------------------------------------------------
# 재무 데이터 (Point-In-Time)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FinancialRecord:
    """한 건의 재무 공시.

    fiscal_period : 실적의 귀속 분기 (예: 2023Q3)
    disclosed_at  : 그 실적이 **실제로 공시된 날**
    """

    ticker: str
    fiscal_period: str
    disclosed_at: date
    operating_profit_4q: float | None   # 최근 4개 분기 누적 영업이익
    debt_ratio: float | None            # 부채비율 (%)
    audit_opinion_adverse: bool         # 감사의견 비적정
    capital_impairment: bool            # 자본잠식


class FundamentalStore:
    """발표시점(PIT) 기준 재무 데이터.

    규칙서 §10-2: 2023년 백테스트에서 2023년 3분기 실적을 11월 공시 **이전에**
    참조하면 미래 참조다. 이 클래스는 disclosed_at <= as_of 인 레코드만 돌려준다.

    최신 재무제표를 전 기간에 적용하면 "부실기업을 미리 알고 피한" 결과가 되어
    백테스트가 통째로 무효가 된다. 그 실수를 구조적으로 막는다.
    """

    def __init__(self, records: list[FinancialRecord]) -> None:
        self._by_ticker: dict[str, list[FinancialRecord]] = {}
        for r in records:
            self._by_ticker.setdefault(r.ticker, []).append(r)
        for lst in self._by_ticker.values():
            lst.sort(key=lambda r: r.disclosed_at)

    def as_of(self, ticker: str, d: date) -> FinancialRecord | None:
        """d 시점에 공시되어 있던 가장 최근 재무 레코드."""
        lst = self._by_ticker.get(ticker)
        if not lst:
            return None
        keys = [r.disclosed_at for r in lst]
        i = bisect_right(keys, d) - 1        # <-- 방화벽. 미공시 레코드는 안 나간다.
        return lst[i] if i >= 0 else None

    def excluded(self, ticker: str, d: date) -> str | None:
        """§1-2 재무 부실 배제 판정. 배제 사유 문자열, 통과면 None.

        레코드가 아직 없으면(신규 상장 등) 배제한다. 모르면 사지 않는다.
        """
        r = self.as_of(ticker, d)
        if r is None:
            return "공시된 재무 데이터 없음"
        if r.audit_opinion_adverse:
            return "감사의견 비적정"
        if r.capital_impairment:
            return "자본잠식"
        if r.operating_profit_4q is not None and r.operating_profit_4q < 0:
            return "최근 4개 분기 누적 영업이익 적자"
        if r.debt_ratio is not None and r.debt_ratio > 200.0:
            return f"부채비율 {r.debt_ratio:.0f}% > 200%"
        return None
