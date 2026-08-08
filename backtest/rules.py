"""판정 계층 — 규칙서 §1~§6의 구현.

전부 순수 함수다. 포트폴리오 상태를 바꾸지 않는다. 엔진(engine.py)이 상태를
관리하고, 이 모듈은 "이 시점에 이 종목을 사도 되는가"만 답한다.

모든 거부에는 **사유를 남긴다.** 전략이 거래를 0건 내는 것이 이 단계에서 가장
흔한 사고이고, 사유 없이는 원인을 못 찾는다. 규칙이 의도대로 좁은 것인지
구현이 틀린 것인지는 사유 분포를 봐야 구분된다.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from backtest import indicators as ind
from backtest.data import AsOfView, FundamentalStore

__all__ = ["RuleConfig", "EntryPlan", "Rejection", "universe", "market_gate",
           "evaluate_entry", "size_position", "exit_reason", "effective_stop",
           "gap_too_high", "entry_slots_left", "liquidity_cap", "pbr_rank"]


@dataclass(frozen=True)
class RuleConfig:
    """규칙서 §8 '파라미터 동결 목록'.

    ⚠️ 백테스트 결과를 보고 이 값을 조정하면 과최적화다. 조정했다면 그 결과는
       인샘플 성적일 뿐 검증이 아니다 (§8).
    """

    # §1-1 유니버스
    min_market_cap: float = 500_000_000_000.0   # 5,000억
    min_avg_value: float = 3_000_000_000.0      # 30억
    min_listed_years: float = 3.0
    min_price: float = 2_000.0

    # §1-3 밸류 배제 (상위 30% 고평가 제외)
    valuation_exclude_rank: float = 0.70

    # §1-4 유동성
    max_order_vs_value: float = 0.005           # 20일 평균 거래대금의 0.5%

    # §2-2
    ma_long: int = 200
    ma_mid: int = 60
    ma_trend_lookback: int = 20
    pullback_window: int = 60
    pullback_deep: float = 0.75                 # C 하단 (−25%)
    pullback_shallow: float = 0.90              # C 상단 (−10%)
    rsi_n: int = 14
    rsi_max: float = 35.0
    crash_window: int = 5
    crash_min: float = -0.15
    atr_n: int = 20
    atr_max_ratio: float = 0.06

    # §2-4
    max_gap_up: float = 0.03

    # §3
    risk_per_trade: float = 0.005
    max_weight: float = 0.10
    atr_stop_mult: float = 2.5
    max_stop_width: float = 0.15

    # §5
    trail_k: float = 3.0
    trail_k_rich: float = 1.5
    rich_rank: float = 0.80                     # §5-2 상위 20%
    time_stop_days: int = 120
    time_stop_gain: float = 0.05

    # §6
    max_positions: int = 12
    max_per_sector: int = 2
    entries_per_week: int = 2
    entries_per_month: int = 3
    week_days: int = 5
    month_days: int = 21    # ⚠️ 해석 결정 — 아래 주석 참조

    # 검증 스위치 (§9-1 비교 실험용). 실전 기본값은 전부 True/기본.
    use_market_gate: bool = True
    use_rich_trail: bool = True
    sell_immediately_when_rich: bool = False


# 규칙서 §6-1은 "1주(5거래일)당"은 명시하나 "1개월당"의 기준은 명시하지 않는다.
# 여기서는 **이동 21거래일 창**으로 해석했다. 달력 월 기준은 매월 1일에 한도가
# 리셋되어 월말/월초에 몰아 진입하는 경로가 열린다. 더 엄격한 쪽을 택한 것이며,
# 규칙서에 확정 문구를 넣을 때 이 해석을 확인할 것.


@dataclass(frozen=True)
class Rejection:
    ticker: str
    stage: str      # "universe" | "entry" | "sizing" | "portfolio"
    reason: str


@dataclass(frozen=True)
class EntryPlan:
    """진입 계획. 아직 주문이 아니다 — 다음날 시가에 §2-4 갭 체크를 통과해야 한다."""

    ticker: str
    signal_close: float      # 신호 발생일 종가 (갭 판정 기준)
    shares: int
    stop_price: float        # §4 진입 전 확정, 이후 갱신하지 않는다
    stop_width: float
    atr: float
    pbr_rank: float | None   # §2-3 우선순위
    pullback: float          # 종가 / 60일 최고가. 클수록 얕은 조정


# ---------------------------------------------------------------------------
# §1 유니버스
# ---------------------------------------------------------------------------


def universe(
    view: AsOfView,
    cfg: RuleConfig,
    store: FundamentalStore | None = None,
    reject: list[Rejection] | None = None,
) -> list[str]:
    """§1-1 ~ §1-3을 통과한 종목.

    store가 None이면 §1-2 재무 배제를 **적용하지 않는다.** 규칙서 §10의
    "편향된 좋은 숫자보다 편향 없는 나쁜 숫자가 낫다"에 해당하는 모드이며,
    그 결과는 성과의 **하한**으로 읽어야 한다.
    """
    base: list[str] = []
    for tk in view.listed_tickers():
        r = _basic_filter(view, tk, cfg, store)
        if r is None:
            base.append(tk)
        elif reject is not None:
            reject.append(Rejection(tk, "universe", r))

    if not base:
        return []

    # §1-3 밸류 배제는 그날 유니버스 전체 분포를 알아야 하므로 2패스다.
    return _valuation_filter(view, base, cfg, reject)


def _basic_filter(
    view: AsOfView, tk: str, cfg: RuleConfig, store: FundamentalStore | None
) -> str | None:
    closes = view.closes(tk, lookback=1)
    if closes.size == 0 or np.isnan(closes[-1]):
        return "미상장/거래정지"
    if closes[-1] < cfg.min_price:
        return f"주가 {closes[-1]:,.0f} < {cfg.min_price:,.0f}"

    cap = view.market_cap(tk)
    if np.isnan(cap) or cap < cfg.min_market_cap:
        return f"시총 미달"

    av = view.avg_value(tk, 20)
    if av is None or av < cfg.min_avg_value:
        return "거래대금 미달"

    yrs = view.listed_years(tk)
    if yrs is None or yrs < cfg.min_listed_years:
        return f"상장 {cfg.min_listed_years}년 미만"

    if store is not None:
        why = store.excluded(tk, view.date)
        if why is not None:
            return why
    return None


def _valuation_filter(
    view: AsOfView, base: list[str], cfg: RuleConfig, reject: list[Rejection] | None
) -> list[str]:
    """§1-3: PER/PBR이 유니버스 상위 30%(고평가)면 제외."""
    out: list[str] = []
    for field_name in ("pbr", "per"):
        dist = view.valuation_cross_section(field_name, base)
        if dist.size == 0:
            continue                        # 데이터 없으면 이 필터는 건너뛴다
        survivors = []
        for tk in base:
            x = getattr(view, field_name)(tk)
            if x is None:
                survivors.append(tk)        # 판정 불가는 통과 (§1-2가 이미 적자를 거른다)
                continue
            rank = ind.percentile_rank(dist, x)
            if rank is not None and rank >= cfg.valuation_exclude_rank:
                if reject is not None:
                    reject.append(
                        Rejection(tk, "universe", f"{field_name.upper()} 고평가 상위 {1 - rank:.0%}")
                    )
                continue
            survivors.append(tk)
        base = survivors
    out = base
    return out


def pbr_rank(view: AsOfView, tk: str, uni: list[str]) -> float | None:
    """§2-3 우선순위 / §5-2 고평가 판정에 쓰는 PBR 백분위."""
    dist = view.valuation_cross_section("pbr", uni)
    x = view.pbr(tk)
    if dist.size == 0 or x is None:
        return None
    return ind.percentile_rank(dist, x)


# ---------------------------------------------------------------------------
# §2-1 시장 게이트
# ---------------------------------------------------------------------------


def market_gate(index_closes: np.ndarray | None, cfg: RuleConfig) -> bool:
    """KOSPI 종가 > MA(200)이면 신규 진입 허용.

    index_closes는 t까지의 지수 종가. None이면 게이트를 적용하지 않는다
    (§9-1의 '게이트 유무 비교' 실험용).
    """
    if not cfg.use_market_gate or index_closes is None:
        return True
    ma = ind.sma(index_closes, cfg.ma_long)
    if ma is None:
        return False        # 데이터 부족이면 진입하지 않는다. 모르면 사지 않는다.
    return float(index_closes[-1]) > ma


# ---------------------------------------------------------------------------
# §2-2 진입 조건
# ---------------------------------------------------------------------------


def evaluate_entry(
    view: AsOfView, tk: str, cfg: RuleConfig, reject: list[Rejection] | None = None
) -> tuple[float, float] | None:
    """§2-2 A~G 판정. 통과하면 (조정비율, ATR), 아니면 None.

    조정비율 = 종가 / 60일 최고 종가. §2-3 2순위(덜 망가진 순)에 쓴다.
    """

    def no(reason: str):
        if reject is not None:
            reject.append(Rejection(tk, "entry", reason))
        return None

    c = view.closes(tk)
    h = view.highs(tk)
    lo = view.lows(tk)
    close = float(c[-1])

    ma_long = ind.sma(c, cfg.ma_long)
    ma_mid = ind.sma(c, cfg.ma_mid)
    if ma_long is None or ma_mid is None:
        return no("데이터 부족 (MA)")

    # A. 정배열
    if not (close > ma_long and ma_mid > ma_long):
        return no("A 정배열 아님")

    # B. MA200 우상향
    s = ind.sma_series(c, cfg.ma_long)
    if s is None or s.size <= cfg.ma_trend_lookback:
        return no("데이터 부족 (MA 추세)")
    if not (s[-1] > s[-1 - cfg.ma_trend_lookback]):
        return no("B MA200 우상향 아님")

    # C. 눌림 깊이
    high_n = ind.rolling_max(c, cfg.pullback_window)
    if high_n is None or high_n <= 0:
        return no("데이터 부족 (60일 최고)")
    pullback = close / high_n
    if not (cfg.pullback_deep <= pullback <= cfg.pullback_shallow):
        return no(f"C 조정 깊이 {1 - pullback:.1%} 범위 밖")

    # D. 전일까지 과매도
    rsi = ind.rsi_prev_day(c, cfg.rsi_n)
    if rsi is None:
        return no("데이터 부족 (RSI)")
    if rsi > cfg.rsi_max:
        return no(f"D RSI(전일) {rsi:.1f} > {cfg.rsi_max:.0f}")

    # E. 당일 반등
    if c.size < 2 or not (close > float(c[-2])):
        return no("E 당일 반등 없음")

    # F. 급락 배제
    r5 = ind.pct_change(c, cfg.crash_window)
    if r5 is None:
        return no("데이터 부족 (5일 수익률)")
    if r5 <= cfg.crash_min:
        return no(f"F 급락 {r5:.1%}")

    # G. 변동성 상한
    atr = ind.atr_wilder(h, lo, c, cfg.atr_n)
    if atr is None:
        return no("데이터 부족 (ATR)")
    if atr / close >= cfg.atr_max_ratio:
        return no(f"G ATR {atr / close:.1%} >= {cfg.atr_max_ratio:.0%}")

    return pullback, atr


# ---------------------------------------------------------------------------
# §3 사이징
# ---------------------------------------------------------------------------


def size_position(
    equity: float, price: float, atr: float, low_20: float, cfg: RuleConfig
) -> tuple[int, float, float] | str:
    """§3-1. 성공하면 (수량, 손절가, 손절폭), 실패하면 사유 문자열.

    손절폭 = max(2.5 × ATR, 진입가 − 20일 최저 종가)
    구조적 손절선을 쓰는 이유는 규칙서 §3-1 참조.
    """
    width = max(cfg.atr_stop_mult * atr, price - low_20)
    if width <= 0:
        return "손절폭 계산 불가"
    if width / price > cfg.max_stop_width:
        return f"손절폭 {width / price:.1%} > {cfg.max_stop_width:.0%}"

    shares = int((equity * cfg.risk_per_trade) // width)
    max_shares = int((equity * cfg.max_weight) // price)
    shares = min(shares, max_shares)
    if shares <= 0:
        return "수량 0주"
    return shares, price - width, width


def liquidity_cap(shares: int, price: float, avg_value: float, cfg: RuleConfig) -> int:
    """§1-4: 주문 금액 ≤ 20일 평균 거래대금 × 0.5%."""
    cap = avg_value * cfg.max_order_vs_value
    if price * shares <= cap:
        return shares
    return int(cap // price)


# ---------------------------------------------------------------------------
# §4 / §5 청산
# ---------------------------------------------------------------------------


def effective_stop(
    stop_price: float, highest_close: float, atr_now: float | None,
    rich: bool, cfg: RuleConfig,
) -> float:
    """§5-1: 초기 손절과 트레일링 중 **더 높은 쪽**.

    트레일링은 올라가기만 한다. 호출부가 이전 값과 max를 취해 단조성을 보장한다.
    """
    if atr_now is None:
        return stop_price
    k = cfg.trail_k_rich if (rich and cfg.use_rich_trail) else cfg.trail_k
    return max(stop_price, highest_close - k * atr_now)


def exit_reason(
    close: float, effective_stop_price: float, held_days: int,
    entry_price: float, cfg: RuleConfig,
) -> str | None:
    """§4 / §5 청산 판정. 종가 기준. 반환값이 있으면 다음날 시가에 전량 매도."""
    if close <= effective_stop_price:
        return "stop"
    if held_days >= cfg.time_stop_days and close < entry_price * (1 + cfg.time_stop_gain):
        return "time"
    return None


def gap_too_high(open_price: float, signal_close: float, cfg: RuleConfig) -> bool:
    """§2-4: 다음날 시가가 신호일 종가 대비 +3% 이상이면 진입 포기.

    눌림목 매수에서는 진입가 자체가 우위의 전부다 (규칙서 §2-4).
    """
    return open_price >= signal_close * (1.0 + cfg.max_gap_up)


def entry_slots_left(entry_indices: list[int], t: int, cfg: RuleConfig) -> int:
    """§6-1 진입 속도 제한. t 시점에 추가로 진입 가능한 종목 수.

    entry_indices는 과거 진입들의 거래일 인덱스. 거래일 기준 이동창을 쓴다
    (달력 월 기준은 월초 리셋을 노린 몰아치기 경로가 열린다).
    """
    week = sum(1 for i in entry_indices if t - i < cfg.week_days)
    month = sum(1 for i in entry_indices if t - i < cfg.month_days)
    return max(0, min(cfg.entries_per_week - week, cfg.entries_per_month - month))
