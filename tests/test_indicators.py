"""지표 정확성 검증.

편향이 없어도 지표가 틀리면 백테스트는 의미가 없다.
값은 가능한 한 손으로 검산 가능한 형태로 둔다.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from backtest import costs
from backtest import indicators as ind

# Wilder RSI 표준 검증 시계열
WILDER = np.array([
    44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08,
    45.89, 46.03, 45.61, 46.28, 46.28, 46.00, 46.03, 46.41, 46.22, 45.64,
    46.21, 46.25, 45.71, 46.45, 45.78, 45.35, 44.03, 44.18, 44.22, 44.57,
])


def test_rsi_first_value_hand_checked() -> None:
    """첫 RSI(14) 값 손검산.

    c[:15]의 14개 변화량에서
        상승합 = 0.06+0.72+0.50+0.27+0.32+0.42+0.24+0.14+0.67+0.00 = 3.34
        하락합 = 0.25+0.54+0.19+0.42                               = 1.40
        RS  = (3.34/14) / (1.40/14) = 2.385714...
        RSI = 100 - 100/(1+RS)      = 70.4641...
    """
    assert ind.rsi_wilder(WILDER[:15], 14) == pytest.approx(70.4641, abs=1e-3)


def test_rsi_wilder_smoothing_progression() -> None:
    """Wilder 평활이 이어지는지. 값은 위 손검산과 같은 방식으로 검증됨."""
    expected = {16: 66.25, 17: 66.48, 18: 69.35, 20: 57.92, 25: 54.67, 30: 45.50}
    for k, want in expected.items():
        assert ind.rsi_wilder(WILDER[:k], 14) == pytest.approx(want, abs=0.01)


def test_rsi_bounds() -> None:
    up = np.arange(1.0, 40.0)
    down = np.arange(40.0, 1.0, -1.0)
    assert ind.rsi_wilder(up, 14) == pytest.approx(100.0)
    assert ind.rsi_wilder(down, 14) == pytest.approx(0.0, abs=1e-9)
    flat = np.full(40, 10.0)
    assert ind.rsi_wilder(flat, 14) == pytest.approx(50.0)


def test_rsi_insufficient_data() -> None:
    assert ind.rsi_wilder(np.arange(10.0), 14) is None
    assert ind.rsi_prev_day(np.arange(15.0), 14) is None   # 시프트로 1개 모자람
    assert ind.rsi_prev_day(np.arange(16.0), 14) is not None


def test_atr_constant_true_range() -> None:
    """TR이 상수면 ATR도 그 상수. Wilder 평활의 고정점 검증."""
    n = 50
    close = np.full(n, 100.0)
    high = np.full(n, 102.0)
    low = np.full(n, 98.0)
    # TR = max(102-98, |102-100|, |98-100|) = 4
    assert ind.atr_wilder(high, low, close, 20) == pytest.approx(4.0)


def test_atr_requires_matching_lengths() -> None:
    with pytest.raises(ValueError):
        ind.atr_wilder(np.zeros(10), np.zeros(9), np.zeros(10), 5)


def test_atr_insufficient_data() -> None:
    assert ind.atr_wilder(np.zeros(20), np.zeros(20), np.zeros(20), 20) is None
    assert ind.atr_wilder(np.ones(21), np.ones(21), np.ones(21), 20) is not None


def test_sma_and_series() -> None:
    x = np.arange(1.0, 11.0)                 # 1..10
    assert ind.sma(x, 3) == pytest.approx(9.0)     # (8+9+10)/3
    assert ind.sma(x, 20) is None
    s = ind.sma_series(x, 3)
    assert s.size == 8
    assert s[0] == pytest.approx(2.0)              # (1+2+3)/3
    assert s[-1] == pytest.approx(9.0)


def test_pct_change() -> None:
    x = np.array([100.0, 110.0, 90.0])
    assert ind.pct_change(x, 2) == pytest.approx(-0.10)
    assert ind.pct_change(x, 1) == pytest.approx(90.0 / 110.0 - 1.0)
    assert ind.pct_change(x, 5) is None


def test_rolling_max_min() -> None:
    x = np.array([5.0, 1.0, 9.0, 3.0])
    assert ind.rolling_max(x, 3) == pytest.approx(9.0)
    assert ind.rolling_min(x, 3) == pytest.approx(1.0)
    assert ind.rolling_max(x, 9) is None


def test_percentile_rank() -> None:
    v = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert ind.percentile_rank(v, 3.0) == pytest.approx(0.4)
    assert ind.percentile_rank(v, 0.0) == pytest.approx(0.0)
    assert ind.percentile_rank(v, 99.0) == pytest.approx(1.0)
    assert ind.percentile_rank(np.array([np.nan]), 1.0) is None


def test_percentile_rank_ignores_nan() -> None:
    v = np.array([1.0, np.nan, 3.0, 5.0])
    assert ind.percentile_rank(v, 3.0) == pytest.approx(1.0 / 3.0)


# ---------------------------------------------------------------------------
# 비용 모델
# ---------------------------------------------------------------------------


def test_round_trip_rate_matches_rulebook() -> None:
    """규칙서 §7: 왕복 0.380%."""
    assert costs.BUY_COST_RATE == pytest.approx(0.00115)
    assert costs.SELL_COST_RATE == pytest.approx(0.00265)
    assert costs.ROUND_TRIP_RATE == pytest.approx(0.00380)


def test_buy_sell_cash_flow() -> None:
    b = costs.buy(50_000.0, 40)
    assert b.gross == pytest.approx(2_000_000.0)
    assert b.cash_delta == pytest.approx(-(2_000_000.0 * 1.00115))

    s = costs.sell(50_000.0, 40)
    assert s.cash_delta == pytest.approx(2_000_000.0 * (1 - 0.00265))

    # 가격 변동이 없으면 왕복 손실은 정확히 ROUND_TRIP_RATE 만큼이어야 한다
    net = b.cash_delta + s.cash_delta
    assert net == pytest.approx(-2_000_000.0 * costs.ROUND_TRIP_RATE)


def test_annual_cost_matches_rulebook_table() -> None:
    """규칙서 §7 회전율 표 검산."""
    for months, turnover, cost in [(8.0, 1.50, 0.0057), (4.0, 3.00, 0.0114), (3.0, 4.00, 0.0152)]:
        t, c = costs.annual_cost_ratio(months)
        assert t == pytest.approx(turnover)
        assert c == pytest.approx(cost, abs=5e-5)


def test_cost_constants_do_not_drift_from_sizer() -> None:
    """tools/position_sizer.py와 backtest/costs.py의 비용 상수가 갈라지지 않게.

    같은 숫자가 두 파일에 있으면 언젠가 한쪽만 바뀐다. 그 순간
    사이징 계산과 백테스트가 다른 세계를 산다.
    """
    path = Path(__file__).resolve().parents[1] / "tools" / "position_sizer.py"
    spec = importlib.util.spec_from_file_location("position_sizer", path)
    sizer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sizer)

    assert sizer.FEE_RATE == costs.FEE_RATE
    assert sizer.TAX_RATE == costs.TAX_RATE
    assert sizer.SLIPPAGE == costs.SLIPPAGE
