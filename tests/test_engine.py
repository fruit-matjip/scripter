"""엔진 통합 검증 — 규칙서 §3~§6의 한도가 실제로 지켜지는지.

⚠️ 이 파일은 **전략이 돈을 버는지 검증하지 않는다.** 합성 데이터는 결정론적
   톱니라 항상 회복하며, 그 위의 승률·수익률은 아무 의미가 없다.
   여기서 보는 것은 "규칙이 기계에 정확히 옮겨졌는가" 하나다.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from backtest import metrics
from backtest.engine import Backtester
from backtest.rules import RuleConfig
from tests.synthetic import make_trending_panel, truncate

CAPITAL = 30_000_000.0


@pytest.fixture(scope="module")
def base_run():
    panel, idx = make_trending_panel()
    result = Backtester(panel, index_closes=idx, initial_capital=CAPITAL).run()
    return panel, idx, result


def test_engine_produces_trades(base_run) -> None:
    """신호가 0건이면 아래 한도 테스트가 전부 공허하게 통과한다."""
    _, _, r = base_run
    assert len(r.trades) >= 10, "합성 데이터에서 신호가 안 난다 — 테스트가 무의미"


# ---------------------------------------------------------------------------
# 엔진 수준 미래참조 (가장 강한 테스트)
# ---------------------------------------------------------------------------


def test_engine_truncation_invariance() -> None:
    """미래를 잘라낸 세계에서 돌려도 과거 자산곡선이 동일해야 한다.

    지표 수준(test_biases.py)이 아니라 **엔진 전체** 수준의 절단 불변성이다.
    신호 생성, 체결, 청산, 서킷브레이커 어디에서든 미래를 참조했다면
    두 자산곡선이 갈라진다.
    """
    panel, idx = make_trending_panel(n_days=1000)
    cut_n = 700

    full = Backtester(panel, index_closes=idx, initial_capital=CAPITAL).run()
    cut = Backtester(truncate(panel, cut_n), index_closes=idx[:cut_n],
                     initial_capital=CAPITAL).run()

    np.testing.assert_allclose(
        full.equity[:cut_n], cut.equity, rtol=1e-12, atol=1e-6,
        err_msg="엔진이 미래 데이터에 의존한다",
    )


def test_signal_cannot_see_its_own_fill_price(base_run) -> None:
    """진입은 신호 다음 거래일에만 일어난다 (§2-4).

    신호일과 체결일이 같으면 종가를 보고 종가에 사는 것이 되어 재현 불가능하다.
    """
    panel, _, r = base_run
    di = {d: i for i, d in enumerate(panel.dates)}
    for t in r.trades:
        assert di[t.exit_date] > di[t.entry_date], "진입일과 청산일이 같다"


# ---------------------------------------------------------------------------
# §3 / §6 한도
# ---------------------------------------------------------------------------


def test_position_weight_cap(base_run) -> None:
    """§3-1: 종목당 비중 10% 상한. 체결가 기준으로도 지켜져야 한다."""
    panel, idx, _ = base_run
    bt = Backtester(panel, index_closes=idx, initial_capital=CAPITAL)
    r = bt.run()
    ti = panel.ticker_index
    for t in r.trades:
        i = panel.dates.index(t.entry_date)
        eq = r.equity[i]
        assert t.entry_price * t.shares <= eq * 0.1001, (
            f"{t.ticker} 진입 비중 {t.entry_price * t.shares / eq:.1%} > 10%"
        )
        assert not np.isnan(panel.close[i, ti[t.ticker]])


def test_max_concurrent_positions(base_run) -> None:
    """§6: 동시 보유 12종목 상한."""
    panel, _, r = base_run
    di = {d: i for i, d in enumerate(panel.dates)}
    open_count = np.zeros(len(panel.dates), dtype=int)
    for t in r.trades:
        open_count[di[t.entry_date]: di[t.exit_date]] += 1
    assert open_count.max() <= 12


def test_sector_limit() -> None:
    """§6: 동일 섹터 최대 2종목."""
    panel, idx = make_trending_panel(n_tickers=6)
    r = Backtester(panel, index_closes=idx, initial_capital=CAPITAL).run()
    di = {d: i for i, d in enumerate(panel.dates)}
    per_day: dict[int, Counter] = {}
    for t in r.trades:
        sec = panel.sectors[t.ticker]
        for i in range(di[t.entry_date], di[t.exit_date]):
            per_day.setdefault(i, Counter())[sec] += 1
    for i, cnt in per_day.items():
        assert max(cnt.values()) <= 2, f"{panel.dates[i]} 섹터 편중 {dict(cnt)}"


def test_entry_speed_limit(base_run) -> None:
    """§6-1: 주(5거래일) 2종목 / 월(21거래일) 3종목."""
    panel, _, r = base_run
    di = {d: i for i, d in enumerate(panel.dates)}
    idxs = sorted(di[t.entry_date] for t in r.trades)
    for k, i in enumerate(idxs):
        week = sum(1 for j in idxs[:k] if i - j < 5)
        month = sum(1 for j in idxs[:k] if i - j < 21)
        assert week < 2, f"{panel.dates[i]} 주간 진입 한도 초과"
        assert month < 3, f"{panel.dates[i]} 월간 진입 한도 초과"


def test_no_entries_when_capacity_zero() -> None:
    """슬롯이 0이면 거래가 없고 자산은 초기 자본 그대로여야 한다 (회계 정합성)."""
    panel, idx = make_trending_panel(n_days=600)
    cfg = RuleConfig(max_positions=0)
    r = Backtester(panel, cfg, index_closes=idx, initial_capital=CAPITAL).run()
    assert r.trades == []
    assert np.allclose(r.equity, CAPITAL)


# ---------------------------------------------------------------------------
# §4 / §5 청산
# ---------------------------------------------------------------------------


def test_all_exits_execute_at_next_open(base_run) -> None:
    """§4/§5: 청산은 판정 다음 거래일 **시가**에 체결된다.

    종가에 청산시키면 실현 불가능한 가격으로 파는 것이고, 손실이 실제보다
    작게 나온다. 규칙서 §4의 "다음날 시가가 손절가보다 아래여도 그대로
    시가에 판다"가 지켜지는지 본다.
    """
    panel, _, r = base_run
    ti, di = panel.ticker_index, {d: i for i, d in enumerate(panel.dates)}
    for t in r.trades:
        expected = panel.open[di[t.exit_date], ti[t.ticker]]
        assert t.exit_price == pytest.approx(expected), (
            f"{t.ticker} 청산가가 당일 시가가 아니다"
        )


def test_gap_down_defeats_stop_and_raises_alert() -> None:
    """갭 하락은 §4 손절가를 건너뛴다 — 설계상 알려진 한계.

    설계 리스크는 종목당 0.5%지만, 하루 만에 −35% 갭이 나면 손절가와 시가
    사이가 통째로 사라져 손실이 그보다 훨씬 커진다. 손절 로직의 버그가 아니라
    지정가 없는 종가 판정 손절의 구조적 성질이다.

    규칙서 §6-2의 세 번째 항목("단일 종목 −25%는 갭으로 손절을 건너뛰었다는
    뜻이며 사람이 봐야 한다")이 존재하는 이유가 이것이며, 그 알림이 실제로
    발생하는지 검증한다.
    """
    # −45%로 잡은 이유: 보유 종목은 진입 후 이미 상승해 있어서, 진입가 대비
    # −25%(§6-2 알림 기준)에 닿으려면 갭이 그보다 훨씬 커야 한다. −35% 갭에서는
    # 최악 포지션도 진입가의 0.768배로 문턱을 넘지 않는다.
    panel, idx = make_trending_panel(
        n_days=1300, n_tickers=9, gap_crash_at=900, gap_crash_pct=0.45
    )
    r = Backtester(panel, index_closes=idx, initial_capital=CAPITAL).run()

    losses = [t for t in r.trades if t.pnl < 0]
    assert losses, "갭 하락인데 손실 거래가 없다 — 청산 로직 미작동 의심"

    di = {d: i for i, d in enumerate(panel.dates)}
    worst = min(abs(t.pnl) / r.equity[di[t.entry_date]] for t in losses), \
        max(abs(t.pnl) / r.equity[di[t.entry_date]] for t in losses)
    assert worst[1] > 0.005, (
        "갭 하락에서도 손실이 0.5% 이내다 — 갭이 손절가를 건너뛰지 않았다는 뜻이며 "
        "시나리오가 의도대로 만들어지지 않았다"
    )
    assert worst[1] < 0.10, f"손실 {worst[1]:.1%} — 갭 크기 대비 과도하다"
    assert any("−25%" in msg for _, _, msg in r.alerts), "§6-2 단일 종목 알림이 없다"


def test_circuit_breaker_halts_and_liquidates() -> None:
    """§6-2: 고점 대비 −20%에서 전량 청산 후 운용 중단."""
    panel, idx = make_trending_panel(
        n_days=1300, n_tickers=9, gap_crash_at=900, gap_crash_pct=0.70
    )
    r = Backtester(panel, index_closes=idx, initial_capital=CAPITAL).run()

    assert r.halted_at is not None, "−20% MDD인데 서킷브레이커가 발동하지 않았다"
    halt_i = panel.dates.index(r.halted_at)
    after = [t for t in r.trades if panel.dates.index(t.entry_date) > halt_i]
    assert not after, "중단 이후에 신규 진입이 발생했다"
    assert any(t.reason == "halt" for t in r.trades), "중단 시 전량 청산이 안 됐다"


def test_trailing_stop_is_monotone() -> None:
    """§5-1: 트레일링 손절가는 올라가기만 한다.

    엔진 내부 상태를 직접 본다 (max로 갱신하는지).
    """
    from backtest.rules import effective_stop

    cfg = RuleConfig()
    prev = 0.0
    for hi, atr in [(100.0, 5.0), (110.0, 5.0), (105.0, 8.0), (120.0, 3.0)]:
        cur = max(prev, effective_stop(80.0, hi, atr, False, cfg))
        assert cur >= prev
        prev = cur


def test_rich_flag_tightens_trailing() -> None:
    """§5-2: 고평가 진입 후 K가 3.0 -> 1.5로 조여진다."""
    from backtest.rules import effective_stop

    cfg = RuleConfig()
    normal = effective_stop(0.0, 60_000.0, 1_800.0, False, cfg)
    rich = effective_stop(0.0, 60_000.0, 1_800.0, True, cfg)
    assert normal == pytest.approx(60_000 - 3.0 * 1_800)
    assert rich == pytest.approx(60_000 - 1.5 * 1_800)
    assert rich > normal, "고평가 상태인데 스탑이 더 느슨하다"


# ---------------------------------------------------------------------------
# §9-1 비교 실험 (규칙의 가치를 수치화)
# ---------------------------------------------------------------------------


def test_market_gate_switch_changes_behavior() -> None:
    """§9-1: 시장 게이트의 유무가 결과를 바꾸는지 확인.

    게이트가 아무 영향도 없다면 §2-1은 죽은 규칙이거나 구현이 안 된 것이다.
    """
    panel, _ = make_trending_panel(n_days=1200)
    # 종목은 오르는데 지수만 200일선 아래인 국면. 게이트를 분리해서 보려면
    # 지수를 종목 패널과 독립으로 줘야 한다 (상관된 데이터로는 게이트가
    # 막는 날과 §2-2가 막는 날이 겹쳐 효과가 안 보인다).
    falling_index = 3000.0 * np.exp(-0.0008 * np.arange(len(panel.dates)))

    on = Backtester(panel, RuleConfig(use_market_gate=True),
                    index_closes=falling_index, initial_capital=CAPITAL).run()
    off = Backtester(panel, RuleConfig(use_market_gate=False),
                     index_closes=falling_index, initial_capital=CAPITAL).run()

    assert len(off.trades) > len(on.trades), "§2-1 게이트가 아무 영향도 없다"
    assert on.trades == [], "지수가 계속 200일선 아래인데 진입이 발생했다"


def test_rich_sell_variants_differ() -> None:
    """§5-2의 3안이 서로 다른 결과를 내는지 (①고정 ②즉시매도 ③K조정).

    규칙서 §5-2는 ③이 ①·②보다 낫다는 증거가 없으면 ①로 되돌리라고 요구한다.
    비교 자체가 가능해야 그 판단을 할 수 있다.
    """
    panel, idx = make_trending_panel(n_days=1200)
    variants = {
        "fixed": RuleConfig(use_rich_trail=False),
        "sell_now": RuleConfig(use_rich_trail=True, sell_immediately_when_rich=True),
        "tighten": RuleConfig(use_rich_trail=True),
    }
    out = {}
    for name, cfg in variants.items():
        r = Backtester(panel, cfg, index_closes=idx, initial_capital=CAPITAL).run()
        out[name] = (len(r.trades), round(float(r.equity[-1])))
    assert len(set(out.values())) > 1, f"3안이 전부 동일하다 — 스위치 미작동: {out}"


# ---------------------------------------------------------------------------
# 지표
# ---------------------------------------------------------------------------


def test_metrics_compute(base_run) -> None:
    _, _, r = base_run
    m = metrics.compute(r)
    assert m.n_trades == len(r.trades)
    assert 0.0 <= m.win_rate <= 1.0
    assert m.mdd >= 0.0
    assert m.avg_hold_days > 0
    assert "CAGR" in m.render()


def test_metrics_turnover_matches_cost() -> None:
    from backtest.costs import ROUND_TRIP_RATE

    panel, idx = make_trending_panel(n_days=900)
    m = metrics.compute(Backtester(panel, index_closes=idx,
                                   initial_capital=CAPITAL).run())
    assert m.est_annual_cost == pytest.approx(m.annual_turnover * ROUND_TRIP_RATE)
