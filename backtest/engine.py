"""백테스트 엔진 — 일자별 이벤트 루프.

하루의 순서를 고정한다:

    시가  ──▶  [1] 전일 신호 집행 (매도 먼저, 그다음 매수)
      │
    종가  ──▶  [2] 시가평가 → [3] 서킷브레이커 → [4] 내일 신호 생성

[4]는 AsOfView(t)만 본다. 즉 **자기가 체결될 가격을 볼 수 없다.**
이 순서가 미래참조 차단의 마지막 조각이다. 신호와 집행이 같은 날 같은
가격을 쓰면 그 백테스트는 현실에서 재현되지 않는다 (규칙서 §2-4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np

from backtest import costs, indicators as ind, rules
from backtest.data import FundamentalStore, PricePanel
from backtest.rules import RuleConfig


@dataclass
class Position:
    ticker: str
    shares: int
    entry_price: float          # 실제 체결가
    entry_index: int
    entry_date: date
    stop_price: float           # §4 진입 시 확정. 갱신하지 않는다.
    stop_width: float
    highest_close: float
    trailing_stop: float        # 단조 증가
    rich: bool = False          # §5-2 고평가 진입 여부 (단방향)
    entry_cost: float = 0.0


@dataclass
class Trade:
    ticker: str
    entry_date: date
    exit_date: date
    entry_price: float
    exit_price: float
    shares: int
    reason: str                 # stop | trail | time | rich_sell | halt
    pnl: float                  # 비용 차감 후 순손익(원)
    pnl_pct: float              # 계좌 대비가 아니라 포지션 대비 수익률
    held_days: int


@dataclass
class BacktestResult:
    dates: list[date]
    equity: np.ndarray
    trades: list[Trade]
    rejections: dict[str, int] = field(default_factory=dict)
    halted_at: date | None = None
    alerts: list[tuple[date, str, str]] = field(default_factory=list)
    entries_blocked: dict[str, int] = field(default_factory=dict)


class Backtester:
    def __init__(
        self,
        panel: PricePanel,
        cfg: RuleConfig | None = None,
        *,
        initial_capital: float = 30_000_000.0,
        store: FundamentalStore | None = None,
        index_closes: np.ndarray | None = None,
        collect_rejections: bool = False,
    ) -> None:
        self.panel = panel
        self.cfg = cfg or RuleConfig()
        self.capital = initial_capital
        self.store = store
        self.index_closes = index_closes
        self.collect_rejections = collect_rejections

        if index_closes is not None and index_closes.size != len(panel.dates):
            raise ValueError("index_closes 길이가 panel.dates와 다르다")

    # -- 실행 ---------------------------------------------------------------

    def run(self) -> BacktestResult:
        cfg, panel = self.cfg, self.panel
        n = len(panel.dates)
        ti = panel.ticker_index

        cash = self.capital
        positions: dict[str, Position] = {}
        pending_buys: list[rules.EntryPlan] = []
        pending_sells: list[tuple[str, str]] = []
        entry_indices: list[int] = []
        trades: list[Trade] = []
        equity = np.full(n, np.nan)
        rejections: dict[str, int] = {}
        blocked: dict[str, int] = {}
        alerts: list[tuple[date, str, str]] = []

        peak = self.capital
        month_anchor_equity = self.capital
        month_key = (panel.dates[0].year, panel.dates[0].month)
        month_blocked = False
        halted_at: date | None = None

        def bump(d: dict[str, int], k: str) -> None:
            d[k] = d.get(k, 0) + 1

        for t in range(n):
            today = panel.dates[t]

            # ---------- [1] 시가: 전일 신호 집행 -------------------------
            for tk, reason in pending_sells:
                pos = positions.get(tk)
                if pos is None:
                    continue
                px = self._open_price(t, ti[tk])
                if px is None:
                    continue          # 거래정지 — 재개 후 첫 시가에 판다 (§4)
                fill = costs.sell(px, pos.shares)
                cash += fill.cash_delta
                gross_pnl = (px - pos.entry_price) * pos.shares
                trades.append(Trade(
                    ticker=tk, entry_date=pos.entry_date, exit_date=today,
                    entry_price=pos.entry_price, exit_price=px, shares=pos.shares,
                    reason=reason,
                    pnl=gross_pnl - fill.cost - pos.entry_cost,
                    pnl_pct=px / pos.entry_price - 1.0,
                    held_days=t - pos.entry_index,
                ))
                del positions[tk]
            pending_sells = []

            for plan in pending_buys:
                if plan.ticker in positions or len(positions) >= cfg.max_positions:
                    continue
                px = self._open_price(t, ti[plan.ticker])
                if px is None:
                    continue
                if rules.gap_too_high(px, plan.signal_close, cfg):
                    bump(blocked, "§2-4 갭 상승")
                    continue
                # 체결가 기준으로 §3-1 비중 상한과 §4 손절가를 다시 확정한다.
                cur_equity = cash + self._holdings_value(positions, t, ti, use_open=True)
                shares = min(plan.shares, int((cur_equity * cfg.max_weight) // px))
                if shares <= 0:
                    bump(blocked, "체결가 기준 수량 0")
                    continue
                fill = costs.buy(px, shares)
                if -fill.cash_delta > cash:
                    bump(blocked, "현금 부족")
                    continue
                cash += fill.cash_delta
                positions[plan.ticker] = Position(
                    ticker=plan.ticker, shares=shares, entry_price=px,
                    entry_index=t, entry_date=today,
                    stop_price=px - plan.stop_width, stop_width=plan.stop_width,
                    highest_close=px, trailing_stop=px - plan.stop_width,
                    entry_cost=fill.cost,
                )
                entry_indices.append(t)
            pending_buys = []

            # ---------- [2] 종가: 평가 ------------------------------------
            eq = cash + self._holdings_value(positions, t, ti)
            equity[t] = eq
            peak = max(peak, eq)

            if (today.year, today.month) != month_key:
                month_key = (today.year, today.month)
                month_anchor_equity = eq
                month_blocked = False

            if halted_at is not None:
                continue

            # ---------- [3] 서킷 브레이커 (§6-2) --------------------------
            if eq <= peak * 0.80:
                halted_at = today
                for tk in list(positions):
                    pending_sells.append((tk, "halt"))
                alerts.append((today, "-", "§6-2 고점 대비 −20% — 전량 청산 및 운용 중단"))
                continue
            if eq <= month_anchor_equity * 0.90:
                month_blocked = True

            view = panel.view_at(today)
            rej: list[rules.Rejection] | None = [] if self.collect_rejections else None
            # §5-2의 "유니버스 상위 20%"는 §1을 통과한 집합 기준이다.
            # 청산 판정에서도 쓰므로 진입 판정보다 먼저 계산한다.
            uni = rules.universe(view, cfg, self.store, rej)

            # ---------- [4] 내일 신호: 청산 우선 ---------------------------
            for tk, pos in positions.items():
                j = ti[tk]
                c = float(panel.close[t, j])
                if np.isnan(c):
                    continue
                pos.highest_close = max(pos.highest_close, c)

                atr_now = ind.atr_wilder(
                    view.highs(tk), view.lows(tk), view.closes(tk), cfg.atr_n
                )
                if cfg.use_rich_trail and not pos.rich:
                    r = rules.pbr_rank(view, tk, uni)
                    if r is not None and r >= cfg.rich_rank:
                        pos.rich = True     # 단방향. 되돌리지 않는다 (§5-2)

                if pos.rich and cfg.sell_immediately_when_rich:
                    pending_sells.append((tk, "rich_sell"))
                    continue

                pos.trailing_stop = max(
                    pos.trailing_stop,
                    rules.effective_stop(pos.stop_price, pos.highest_close, atr_now,
                                         pos.rich, cfg),
                )
                why = rules.exit_reason(c, pos.trailing_stop, t - pos.entry_index,
                                        pos.entry_price, cfg)
                if why is not None:
                    pending_sells.append(
                        (tk, "trail" if pos.trailing_stop > pos.stop_price else why)
                    )
                # §6-2는 "손절가와 **무관하게** 알림"이다. 매도가 걸렸을 때
                # 침묵하면 안 된다 — 갭으로 손절을 건너뛴 경우가 바로
                # 사람이 봐야 하는 상황이고, 그때는 항상 매도도 함께 걸린다.
                if c <= pos.entry_price * 0.75:
                    alerts.append((today, tk, "§6-2 단일 종목 −25% — 사람이 확인할 것"))

            # ---------- [4] 내일 신호: 진입 -------------------------------
            # 조기 return 대신 slots=0으로 막는다. 아래 거부 사유 집계를
            # 건너뛰면 "왜 거래가 0건인가"를 진단할 수 없게 된다.
            slots = min(
                cfg.max_positions - len(positions) - len(pending_buys),
                rules.entry_slots_left(entry_indices, t, cfg),
            )
            if slots <= 0:
                bump(blocked, "슬롯 없음 / §6-1 속도 제한")
            if month_blocked:
                bump(blocked, "§6-2 월중 −10% 진입 중단")
                slots = 0
            if not rules.market_gate(
                None if self.index_closes is None else self.index_closes[: t + 1], cfg
            ):
                bump(blocked, "§2-1 시장 게이트")
                slots = 0

            selling = {tk for tk, _ in pending_sells}

            cands: list[tuple[float, float, rules.EntryPlan]] = []
            for tk in (uni if slots > 0 else ()):
                if tk in positions or tk in selling:
                    continue
                got = rules.evaluate_entry(view, tk, cfg, rej)
                if got is None:
                    continue
                pullback, atr = got
                c = float(panel.close[t, ti[tk]])
                low20 = ind.rolling_min(view.closes(tk), 20)
                if low20 is None:
                    continue
                sized = rules.size_position(eq, c, atr, low20, cfg)
                if isinstance(sized, str):
                    if rej is not None:
                        rej.append(rules.Rejection(tk, "sizing", sized))
                    continue
                shares, _stop, width = sized
                av = view.avg_value(tk, 20)
                if av is not None:
                    shares = rules.liquidity_cap(shares, c, av, cfg)
                if shares <= 0:
                    continue
                pr = rules.pbr_rank(view, tk, uni)
                cands.append((
                    pr if pr is not None else 1.0,   # §2-3 1순위: 싼 것
                    -pullback,                        # §2-3 2순위: 덜 망가진 것
                    rules.EntryPlan(tk, c, shares, c - width, width, atr, pr, pullback),
                ))

            cands.sort(key=lambda x: (x[0], x[1]))
            sector_count = self._sector_counts(positions, view)
            for _, _, plan in cands:
                if len(pending_buys) >= slots:
                    break
                sec = view.sector(plan.ticker)
                if sec is not None:
                    if sector_count.get(sec, 0) >= cfg.max_per_sector:
                        bump(blocked, "§6 섹터 한도")
                        continue
                    sector_count[sec] = sector_count.get(sec, 0) + 1
                pending_buys.append(plan)

            if rej:
                for r in rej:
                    bump(rejections, f"{r.stage}: {r.reason}")

        return BacktestResult(
            dates=list(panel.dates), equity=equity, trades=trades,
            rejections=rejections, halted_at=halted_at, alerts=alerts,
            entries_blocked=blocked,
        )

    # -- 보조 ---------------------------------------------------------------

    def _open_price(self, t: int, j: int) -> float | None:
        px = float(self.panel.open[t, j])
        return None if (np.isnan(px) or px <= 0) else px

    def _holdings_value(
        self, positions: dict[str, Position], t: int, ti: dict[str, int],
        *, use_open: bool = False,
    ) -> float:
        arr = self.panel.open if use_open else self.panel.close
        total = 0.0
        for tk, pos in positions.items():
            px = float(arr[t, ti[tk]])
            if np.isnan(px):                     # 거래정지 — 마지막 유효가로 평가
                col = self.panel.close[: t + 1, ti[tk]]
                col = col[~np.isnan(col)]
                px = float(col[-1]) if col.size else pos.entry_price
            total += px * pos.shares
        return total

    @staticmethod
    def _sector_counts(positions: dict[str, Position], view) -> dict[str, int]:
        out: dict[str, int] = {}
        for tk in positions:
            s = view.sector(tk)
            if s is not None:
                out[s] = out.get(s, 0) + 1
        return out
