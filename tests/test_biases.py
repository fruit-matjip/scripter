"""규칙서 §9-② 통과 기준: 4종 편향 차단 검증.

  1. 미래참조  (look-ahead)
  2. 생존편향  (survivorship)
  3. 수정주가  (adjusted price)
  4. 재무 발표시점 (point-in-time)

이 파일이 통과하지 못하면 어떤 백테스트 수익률도 신뢰할 수 없다.
수익률을 재기 전에 통과해야 하는 관문이다.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from backtest import indicators as ind
from backtest.data import (
    AsOfView,
    FundamentalStore,
    LookAheadError,
    PricePanel,
    UnadjustedPriceError,
)
from tests.synthetic import make_financials, make_panel, truncate

TICKER = "000001"


def signal_inputs(view: AsOfView, ticker: str) -> dict[str, float | None]:
    """규칙서 §2-2 A~G 판정에 들어가는 모든 값.

    엔진이 하루치 신호를 낼 때 참조하는 것 전부를 여기 모은다.
    절단 불변성 테스트는 이 딕셔너리 전체가 같은지를 본다.
    """
    c = view.closes(ticker)
    h = view.highs(ticker)
    lo = view.lows(ticker)
    ma200_s = ind.sma_series(c, 200)
    return {
        "close": float(c[-1]),
        "ma200": ind.sma(c, 200),                                    # A
        "ma60": ind.sma(c, 60),                                      # A
        "ma200_20d_ago": float(ma200_s[-21]) if ma200_s is not None and ma200_s.size > 20 else None,  # B
        "high60": ind.rolling_max(c, 60),                            # C
        "rsi_prev": ind.rsi_prev_day(c, 14),                         # D
        "prev_close": float(c[-2]) if c.size > 1 else None,          # E
        "ret5": ind.pct_change(c, 5),                                # F
        "atr20": ind.atr_wilder(h, lo, c, 20),                       # G
        "low20": ind.rolling_min(c, 20),                             # §3-1
    }


# ---------------------------------------------------------------------------
# 1. 미래참조 차단
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("t_day", [250, 300, 399])
def test_truncation_invariance(t_day: int) -> None:
    """절단 불변성 — 미래참조 부재의 핵심 증명.

    미래를 **아예 존재하지 않게** 잘라낸 패널에서 계산한 t시점 신호 입력값이,
    미래가 붙어 있는 원본에서 계산한 값과 완전히 같아야 한다.

    어딘가에서 단 하나라도 미래 데이터를 참조했다면 두 값은 달라진다.
    """
    full = make_panel(n_days=400)
    cut = truncate(full, t_day + 1)          # t까지만 존재하는 세계

    a = signal_inputs(full.view_at(full.dates[t_day]), TICKER)
    b = signal_inputs(cut.view_at(cut.dates[t_day]), TICKER)

    assert a.keys() == b.keys()
    for k in a:
        assert a[k] == pytest.approx(b[k], rel=1e-12, abs=1e-12), (
            f"'{k}'가 미래 데이터에 의존한다: 원본 {a[k]} vs 절단 {b[k]}"
        )


def test_view_never_returns_future_rows() -> None:
    """방화벽: 뷰가 돌려주는 시계열 길이는 t+1을 넘을 수 없다."""
    panel = make_panel(n_days=400)
    for t in (0, 1, 50, 399):
        v = panel.view_at(panel.dates[t])
        assert v.closes(TICKER).size == t + 1
        assert v.highs(TICKER).size == t + 1
        assert v.closes(TICKER, lookback=20).size == min(20, t + 1)


def test_view_last_close_matches_that_day() -> None:
    """뷰의 마지막 종가는 정확히 그날의 종가여야 한다 (한 칸 밀림 방지)."""
    panel = make_panel(n_days=100)
    j = panel.ticker_index[TICKER]
    for t in (10, 50, 99):
        v = panel.view_at(panel.dates[t])
        assert v.closes(TICKER)[-1] == panel.close[t, j]


def test_view_before_data_start_raises() -> None:
    panel = make_panel(n_days=50)
    with pytest.raises(LookAheadError):
        panel.view_at(date(1990, 1, 1))


def test_rsi_prev_day_excludes_today() -> None:
    """§2-2 D는 '전일 종가 기준'이다. 당일 종가가 섞이면 D와 E가 무의미해진다."""
    panel = make_panel(n_days=100)
    v = panel.view_at(panel.dates[99])
    c = v.closes(TICKER)
    assert ind.rsi_prev_day(c, 14) == pytest.approx(ind.rsi_wilder(c[:-1], 14))
    # 당일을 포함한 값과는 달라야 한다 (같으면 시프트가 안 걸린 것)
    assert ind.rsi_prev_day(c, 14) != pytest.approx(ind.rsi_wilder(c, 14))


# ---------------------------------------------------------------------------
# 2. 생존편향 차단
# ---------------------------------------------------------------------------


def test_delisted_ticker_visible_before_delisting() -> None:
    """상장폐지 종목은 폐지 **전** 시점의 유니버스에 반드시 들어 있어야 한다.

    오늘 기준으로 존재하는 종목만 담으면 생존 편향이 생긴다. 규칙서 §10에
    따르면 눌림목 전략은 폐지 직전 종목을 적극적으로 매수하므로, 이 편향은
    성과를 실제보다 좋게 만든다.
    """
    panel = make_panel(n_days=400, delisted={"000002": 200})

    before = panel.view_at(panel.dates[199]).listed_tickers()
    after = panel.view_at(panel.dates[200]).listed_tickers()

    assert "000002" in before, "폐지 전인데 유니버스에서 빠졌다 = 생존편향"
    assert "000002" not in after, "폐지 후인데 여전히 거래 가능하다"


def test_not_yet_listed_ticker_excluded() -> None:
    """아직 상장 전인 종목은 유니버스에 없어야 한다 (역방향 미래참조)."""
    panel = make_panel(n_days=400, listed_from={"000003": 150})

    assert "000003" not in panel.view_at(panel.dates[149]).listed_tickers()
    assert "000003" in panel.view_at(panel.dates[150]).listed_tickers()


def test_listed_years_gate() -> None:
    """§1-1: 상장 3년 미만 배제."""
    panel = make_panel(n_days=400, listed_from={"000003": 150})
    v = panel.view_at(panel.dates[399])
    assert v.listed_years("000003") < 3.0
    assert v.listed_years("000001") is not None


def test_indicators_skip_halt_gap() -> None:
    """거래정지(중간 NaN) 구간을 이어붙여 계산하지 않는다."""
    x = np.array([1.0, 2.0, np.nan, 10.0, 11.0, 12.0])
    assert ind.clean_tail(x).tolist() == [10.0, 11.0, 12.0]
    assert ind.sma(x, 3) == pytest.approx(11.0)
    assert ind.sma(x, 4) is None, "정지 이전 데이터를 끌어다 쓰면 안 된다"


# ---------------------------------------------------------------------------
# 3. 수정주가
# ---------------------------------------------------------------------------


def test_unadjusted_panel_is_rejected() -> None:
    """수정주가가 아니면 패널 생성 자체를 거부한다.

    액면분할이 가짜 급락으로 잡히면 §2-2 F(5일 −15%)와 §4 손절이 동시에
    오작동한다. 경고가 아니라 예외여야 한다.
    """
    p = make_panel(n_days=30)
    with pytest.raises(UnadjustedPriceError):
        PricePanel(
            tickers=p.tickers, dates=p.dates, open=p.open, high=p.high,
            low=p.low, close=p.close, value=p.value, market_cap=p.market_cap,
            adjusted=False,
        )


def test_panel_shape_validation() -> None:
    p = make_panel(n_days=30)
    with pytest.raises(ValueError):
        PricePanel(
            tickers=p.tickers, dates=p.dates, open=p.open[:10], high=p.high,
            low=p.low, close=p.close, value=p.value, market_cap=p.market_cap,
            adjusted=True,
        )


# ---------------------------------------------------------------------------
# 4. 재무 발표시점 (Point-In-Time)
# ---------------------------------------------------------------------------


def test_financials_respect_disclosure_lag() -> None:
    """공시일 이전에 그 실적을 알 수 없어야 한다.

    2023Q3 실적(적자, 부채비율 210%)은 2023-11-14 공시다.
    2023-11-13에 조회하면 직전 공시인 2023Q2(흑자)가 나와야 한다.
    """
    store = FundamentalStore(make_financials())

    before = store.as_of("000001", date(2023, 11, 13))
    after = store.as_of("000001", date(2023, 11, 14))

    assert before is not None and before.fiscal_period == "2023Q2"
    assert after is not None and after.fiscal_period == "2023Q3"


def test_exclusion_flips_only_after_disclosure() -> None:
    """§1-2 배제 판정이 공시일에 맞춰 뒤집혀야 한다.

    이게 깨지면 백테스트가 '부실기업을 미리 알고 피한' 결과가 되어
    통째로 무효다 (규칙서 §10-2).
    """
    store = FundamentalStore(make_financials())

    assert store.excluded("000001", date(2023, 10, 1)) is None, (
        "아직 공시되지 않은 적자를 근거로 배제했다 = 미래참조"
    )
    assert store.excluded("000001", date(2023, 11, 14)) is not None


def test_no_record_means_excluded() -> None:
    """공시 이력이 없으면 배제한다. 모르면 사지 않는다."""
    store = FundamentalStore(make_financials())
    assert store.excluded("000001", date(2023, 1, 1)) == "공시된 재무 데이터 없음"
    assert store.excluded("999999", date(2023, 12, 1)) == "공시된 재무 데이터 없음"


def test_exclusion_reasons() -> None:
    """§1-2의 네 가지 배제 사유가 각각 작동한다."""
    from backtest.data import FinancialRecord

    d = date(2023, 1, 1)
    q = date(2023, 6, 1)
    cases = [
        (FinancialRecord("A", "Q", d, 1e9, 50.0, True, False), "감사의견"),
        (FinancialRecord("A", "Q", d, 1e9, 50.0, False, True), "자본잠식"),
        (FinancialRecord("A", "Q", d, -1.0, 50.0, False, False), "영업이익 적자"),
        (FinancialRecord("A", "Q", d, 1e9, 200.1, False, False), "부채비율"),
    ]
    for rec, expected in cases:
        reason = FundamentalStore([rec]).excluded("A", q)
        assert reason is not None and expected in reason, f"{expected} 배제 실패"

    ok = FinancialRecord("A", "Q", d, 1e9, 199.9, False, False)
    assert FundamentalStore([ok]).excluded("A", q) is None
