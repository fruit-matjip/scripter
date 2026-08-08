"""성과 지표 — 규칙서 §9-③ 및 §9-1.

수익률(CAGR)은 이 표에서 가장 덜 중요한 숫자다. 눌림목 전략은 승률이 높아
좋아 보이기 쉬우므로, **왼쪽 꼬리**(최악 5거래)와 MDD를 먼저 본다.

개별 거래 손실이 계좌의 −0.5%를 크게 넘으면 §4 손절이 작동하지 않은 것이다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from backtest.costs import ROUND_TRIP_RATE
from backtest.engine import BacktestResult

TRADING_DAYS_PER_YEAR = 252


@dataclass
class Metrics:
    start_equity: float
    end_equity: float
    total_return: float
    cagr: float
    mdd: float
    mdd_peak_date: str
    mdd_trough_date: str
    n_trades: int
    win_rate: float
    profit_factor: float
    avg_win: float
    avg_loss: float
    payoff_ratio: float
    max_consecutive_losses: int
    avg_hold_days: float
    annual_turnover: float
    est_annual_cost: float
    worst_trades: list[tuple[str, str, float, float]] = field(default_factory=list)
    halted_at: str | None = None

    def render(self) -> str:
        pct = lambda x: f"{x * 100:6.2f}%"  # noqa: E731
        lines = [
            "=" * 62,
            f"{'기간 수익률':<22}{pct(self.total_return)}",
            f"{'CAGR':<22}{pct(self.cagr)}",
            f"{'MDD (최대낙폭)':<20}{pct(-self.mdd)}   {self.mdd_peak_date} → {self.mdd_trough_date}",
            "-" * 62,
            f"{'거래 수':<22}{self.n_trades:>7}",
            f"{'승률':<23}{pct(self.win_rate)}",
            f"{'Profit Factor':<22}{self.profit_factor:>7.2f}",
            f"{'평균 이익 / 평균 손실':<16}{self.avg_win:>12,.0f} / {self.avg_loss:,.0f}",
            f"{'손익비 (payoff)':<21}{self.payoff_ratio:>7.2f}",
            f"{'최장 연속 손실':<19}{self.max_consecutive_losses:>7}",
            f"{'평균 보유일':<21}{self.avg_hold_days:>7.1f}",
            "-" * 62,
            f"{'연 회전율':<22}{pct(self.annual_turnover)}   (설계값 150%)",
            f"{'추정 연 거래비용':<19}{pct(self.est_annual_cost)}",
        ]
        if self.halted_at:
            lines.append(f"\n⚠️  §6-2 서킷브레이커 발동으로 중단: {self.halted_at}")
        if self.worst_trades:
            lines += ["-" * 62, "왼쪽 꼬리 — 최악 5거래 (§9-1)"]
            for tk, d, pnl, pnl_pct in self.worst_trades:
                lines.append(f"  {tk:<10}{d:<12}{pnl:>12,.0f}원  {pnl_pct * 100:>7.2f}%")
        lines.append("=" * 62)
        return "\n".join(lines)


def _max_drawdown(equity: np.ndarray) -> tuple[float, int, int]:
    """(최대낙폭 비율, 고점 인덱스, 저점 인덱스)."""
    peak = np.maximum.accumulate(equity)
    dd = 1.0 - equity / peak
    trough = int(np.nanargmax(dd))
    peak_idx = int(np.nanargmax(equity[: trough + 1])) if trough > 0 else 0
    return float(dd[trough]), peak_idx, trough


def _max_consecutive_losses(pnls: list[float]) -> int:
    best = run = 0
    for p in pnls:
        run = run + 1 if p < 0 else 0
        best = max(best, run)
    return best


def compute(result: BacktestResult) -> Metrics:
    eq = result.equity
    valid = ~np.isnan(eq)
    if valid.sum() < 2:
        raise ValueError("평가 가능한 일자가 부족하다")
    eq = eq[valid]
    dates = [d for d, ok in zip(result.dates, valid) if ok]

    start, end = float(eq[0]), float(eq[-1])
    years = len(eq) / TRADING_DAYS_PER_YEAR
    cagr = (end / start) ** (1.0 / years) - 1.0 if years > 0 and start > 0 else 0.0

    mdd, pi, qi = _max_drawdown(eq)

    trades = result.trades
    pnls = [t.pnl for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    gross_win = sum(wins)
    gross_loss = -sum(losses)

    avg_win = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0

    # 회전율: 매도 거래대금 합 / 평균 자산 / 연수
    sold = sum(t.exit_price * t.shares for t in trades)
    avg_equity = float(np.mean(eq))
    turnover = (sold / avg_equity / years) if (avg_equity > 0 and years > 0) else 0.0

    worst = sorted(trades, key=lambda t: t.pnl)[:5]

    return Metrics(
        start_equity=start,
        end_equity=end,
        total_return=end / start - 1.0,
        cagr=cagr,
        mdd=mdd,
        mdd_peak_date=str(dates[pi]),
        mdd_trough_date=str(dates[qi]),
        n_trades=len(trades),
        win_rate=len(wins) / len(trades) if trades else 0.0,
        profit_factor=(gross_win / gross_loss) if gross_loss > 0 else float("inf"),
        avg_win=avg_win,
        avg_loss=avg_loss,
        payoff_ratio=(avg_win / abs(avg_loss)) if avg_loss < 0 else float("inf"),
        max_consecutive_losses=_max_consecutive_losses(pnls),
        avg_hold_days=float(np.mean([t.held_days for t in trades])) if trades else 0.0,
        annual_turnover=turnover,
        est_annual_cost=turnover * ROUND_TRIP_RATE,
        worst_trades=[(t.ticker, str(t.exit_date), t.pnl, t.pnl_pct) for t in worst],
        halted_at=str(result.halted_at) if result.halted_at else None,
    )
