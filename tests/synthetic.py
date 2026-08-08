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
    cut = lambda a: None if a is None else a[:n_days].copy()  # noqa: E731
    return PricePanel(
        tickers=panel.tickers,
        dates=panel.dates[:n_days],
        open=cut(panel.open),
        high=cut(panel.high),
        low=cut(panel.low),
        close=cut(panel.close),
        value=cut(panel.value),
        market_cap=cut(panel.market_cap),
        adjusted=panel.adjusted,
        listed_since=dict(panel.listed_since),
        # per/pbr/sectors를 빠뜨리면 절단 패널에서만 §1-3과 §6이 사라져
        # 불변성 테스트가 엔진이 아니라 이 헬퍼의 버그를 잡게 된다.
        per=cut(panel.per),
        pbr=cut(panel.pbr),
        sectors=dict(panel.sectors),
    )


def sawtooth(
    n: int, *, up_days: int = 80, down_days: int = 30,
    up_total: float = 0.30, down_total: float = 0.18,
    start: float = 50_000.0, phase: int = 0,
) -> np.ndarray:
    """상승 추세 안에 주기적 눌림목이 있는 결정론적 시계열.

    §2-2 진입 조건은 매우 좁아서 난수 보행으로는 신호가 거의 안 난다.
    엔진을 테스트하려면 조건을 **의도적으로 만족시키는** 데이터가 필요하다.

    한 주기 = up_days 상승 + down_days 하락. 순변화는 상승(1.30 × 0.82 = 1.066)
    이므로 MA200이 우상향하고(§2-2 B), 하락 끝에서
      - 종가/60일최고 ≈ 0.82  -> §2-2 C 통과 (0.75~0.90)
      - RSI(전일)      매우 낮음 -> §2-2 D 통과
      - 첫 반등일에 종가 > 전일 -> §2-2 E 통과
    가 성립한다.
    """
    cycle = up_days + down_days
    up_step = (1.0 + up_total) ** (1.0 / up_days)
    down_step = (1.0 - down_total) ** (1.0 / down_days)
    out = np.empty(n)
    px = start
    for i in range(n):
        out[i] = px
        px *= up_step if ((i + phase) % cycle) < up_days else down_step
    return out


def make_trending_panel(
    n_days: int = 1400,
    n_tickers: int = 6,
    *,
    start_date: date = date(2018, 1, 2),
    crash_at: int | None = None,
    crash_pct: float = 0.45,
    gap_crash_at: int | None = None,
    gap_crash_pct: float = 0.35,
) -> tuple[PricePanel, np.ndarray]:
    """엔진 통합 테스트용 패널 + 시장지수.

    종목마다 위상을 어긋나게 해서 신호가 같은 날 몰리지 않게 한다.
    PBR/PER은 종목별 상수로 두어 §1-3 배제와 §2-3 우선순위가 결정론적이 되게 한다.

    crash_at    : 그 시점부터 40거래일에 걸쳐 crash_pct만큼 하락 (완만한 급락)
    gap_crash_at: 그날 **하루 만에** gap_crash_pct만큼 갭 하락

    둘을 구분하는 이유가 있다. 완만한 하락은 트레일링 스탑(§5-1)이 잡아내지만,
    갭 하락은 손절가를 건너뛴다. 규칙서 §6-2가 "단일 종목 −25%에 도달했다는
    것은 갭 하락으로 손절을 건너뛰었다는 뜻"이라고 쓴 바로 그 상황이며,
    §4의 "다음날 시가가 손절가보다 아래여도 그대로 시가에 판다"를 검증한다.
    """
    dates = trading_days(start_date, n_days)
    tickers = tuple(f"{i + 1:06d}" for i in range(n_tickers))

    o = np.empty((n_days, n_tickers)); h = np.empty_like(o)
    lo = np.empty_like(o); c = np.empty_like(o)
    val = np.full((n_days, n_tickers), 50_000_000_000.0)
    cap = np.empty_like(o)
    per = np.empty_like(o); pbr = np.empty_like(o)

    for j in range(n_tickers):
        # up_total=0.42는 임의값이 아니다. §2-2 A(종가>MA200)와 C(−10~−25% 조정)는
        # 서로를 밀어내며, 연 추세가 30%를 넘어야 둘이 동시에 성립한다.
        # 더 완만한 추세를 쓰면 신호가 0건이라 엔진을 테스트할 수 없다.
        close = sawtooth(n_days, up_total=0.42, phase=j * 19,
                         start=40_000.0 + 5_000.0 * j)
        if crash_at is not None and crash_at < n_days:
            k = np.arange(n_days)
            decay = np.where(k < crash_at, 1.0,
                             (1.0 - crash_pct) ** np.clip((k - crash_at) / 40.0, 0, 1))
            close = close * decay
        if gap_crash_at is not None and gap_crash_at < n_days:
            close = close * np.where(np.arange(n_days) < gap_crash_at,
                                     1.0, 1.0 - gap_crash_pct)
        c[:, j] = close
        o[:, j] = np.concatenate(([close[0]], close[:-1]))   # 시가 = 전일 종가
        if gap_crash_at is not None and gap_crash_at < n_days:
            # 갭 하락일의 시가도 함께 무너진다 — 손절가를 건너뛰는 상황
            o[gap_crash_at, j] = close[gap_crash_at]
        h[:, j] = np.maximum(o[:, j], close) * 1.004
        lo[:, j] = np.minimum(o[:, j], close) * 0.996
        cap[:, j] = 1_000_000_000_000.0                       # 1조 — §1-1 통과
        # PBR/PER은 주가에 비례해야 한다. 종목별 상수로 두면 보유 종목이
        # 영원히 "비싸지지" 않아 §5-2(고평가 시 K 조이기)가 발동하지 않는다.
        bps = close[0] / (0.6 + 0.25 * j)                     # 최초 PBR 0.60~1.85
        eps = close[0] / (6.0 + 2.0 * j)
        pbr[:, j] = close / bps
        per[:, j] = close / eps

    panel = PricePanel(
        tickers=tickers, dates=tuple(dates), open=o, high=h, low=lo, close=c,
        value=val, market_cap=cap, adjusted=True,
        listed_since={tk: date(2000, 1, 1) for tk in tickers},
        per=per, pbr=pbr,
        sectors={tk: f"S{i // 3}" for i, tk in enumerate(tickers)},
    )
    index_closes = np.nanmean(c, axis=1)
    return panel, index_closes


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
