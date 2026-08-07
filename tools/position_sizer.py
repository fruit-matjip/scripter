"""규칙서 §3(포지션 사이징) / §4(손절) / §6(리스크 한도) 계산기.

docs/trading-rules.md 의 공식을 그대로 구현한다.
규칙서가 바뀌면 이 파일도 같은 커밋에서 바꾼다.

사용:
    python tools/position_sizer.py
"""

from dataclasses import dataclass

# --- 규칙서 §3, §6 파라미터 -------------------------------------------------
RISK_PER_TRADE = 0.005    # 종목당 리스크 = 계좌의 0.5%
MAX_WEIGHT = 0.10         # 종목당 포지션 상한 = 계좌의 10%
ATR_STOP_MULT = 2.5       # 손절폭 하한 = 2.5 x ATR(20)
MAX_STOP_WIDTH = 0.15     # 손절폭 / 진입가 상한. 초과 시 진입 포기
ATR_TRAIL_MULT = 3.0      # 트레일링 K (기본)
ATR_TRAIL_MULT_RICH = 1.5 # 트레일링 K (§5-2 고평가 진입 이후)
MAX_POSITIONS = 12        # 동시 보유 최대 종목 수
MAX_PER_SECTOR = 2        # 동일 섹터 최대 종목 수
MAX_ATR_RATIO = 0.06      # §2-2 G: ATR/종가 상한

# --- 규칙서 §6-1 진입 속도 제한 ---------------------------------------------
MAX_ENTRIES_PER_WEEK = 2
MAX_ENTRIES_PER_MONTH = 3

# --- 규칙서 §7 비용 --------------------------------------------------------
FEE_RATE = 0.00015        # 위탁수수료 (편도)
TAX_RATE = 0.0015         # 증권거래세 (매도 시) — 현행 세율 확인 필요
SLIPPAGE = 0.0010         # 슬리피지 (편도)


@dataclass
class Sizing:
    price: int
    atr: float
    low_20: int
    stop_width: float
    stop_price: float
    shares: int
    position_value: int
    weight: float
    risk_amount: int
    capped: bool
    rejected: str | None


def stop_width(price: int, atr: float, low_20: int) -> float:
    """§3-1: 손절폭 = max(2.5 x ATR(20), 진입가 - 최근 20일 최저 종가)."""
    return max(ATR_STOP_MULT * atr, float(price - low_20))


def size_position(equity: int, price: int, atr: float, low_20: int) -> Sizing:
    """§3-1 공식. 수량은 내림, 금액은 원 단위."""
    width = stop_width(price, atr, low_20)
    stop_price = price - width
    atr_ratio = atr / price

    def reject(reason: str) -> Sizing:
        return Sizing(price, atr, low_20, width, stop_price, 0, 0, 0.0, 0, False, reason)

    # §2-2 G
    if atr_ratio >= MAX_ATR_RATIO:
        return reject(f"변동성 초과 (ATR/종가 {atr_ratio:.1%} >= {MAX_ATR_RATIO:.0%})")

    # §3-1 손절폭 상한
    if width / price > MAX_STOP_WIDTH:
        return reject(f"손절폭 초과 ({width / price:.1%} > {MAX_STOP_WIDTH:.0%})")

    risk_budget = equity * RISK_PER_TRADE
    shares = int(risk_budget // width)

    # §3-1 상한: 포지션 금액 <= 계좌 x 10%
    max_shares = int((equity * MAX_WEIGHT) // price)
    capped = shares > max_shares
    if capped:
        shares = max_shares

    if shares == 0:
        return reject("수량 0주 (주가 대비 자금 부족)")

    position_value = shares * price
    return Sizing(
        price=price,
        atr=atr,
        low_20=low_20,
        stop_width=width,
        stop_price=stop_price,
        shares=shares,
        position_value=position_value,
        weight=position_value / equity,
        risk_amount=round(shares * width),
        capped=capped,
        rejected=None,
    )


def trailing_stop(highest_close: float, atr_now: float, richly_valued: bool) -> float:
    """§5-1/§5-2: 트레일링 손절가. 고평가 진입 이후에는 K를 1.5로 조인다."""
    k = ATR_TRAIL_MULT_RICH if richly_valued else ATR_TRAIL_MULT
    return highest_close - k * atr_now


def round_trip_cost(position_value: int) -> int:
    """§7 왕복 비용. 매수(수수료+슬리피지) + 매도(수수료+세금+슬리피지)."""
    buy = position_value * (FEE_RATE + SLIPPAGE)
    sell = position_value * (FEE_RATE + TAX_RATE + SLIPPAGE)
    return round(buy + sell)


def annual_cost_ratio(avg_hold_months: float) -> tuple[float, float]:
    """§7: 평균 보유 기간 -> (연 회전율, 연 비용률)."""
    turnover = 12.0 / avg_hold_months
    round_trip = 2 * (FEE_RATE + SLIPPAGE) + TAX_RATE
    return turnover, turnover * round_trip


def worst_case_loss(equity: int) -> tuple[int, float]:
    """§6: 12종목 전부 손절 시 손실."""
    loss = equity * RISK_PER_TRADE * MAX_POSITIONS
    return round(loss), RISK_PER_TRADE * MAX_POSITIONS


def _fmt(n: float) -> str:
    return f"{round(n):,}"


def main() -> None:
    equity = 30_000_000

    print(f"계좌 평가액       {_fmt(equity)}원")
    print(f"종목당 리스크     {_fmt(equity * RISK_PER_TRADE)}원  (계좌의 {RISK_PER_TRADE:.1%})")
    print(f"종목당 금액 상한  {_fmt(equity * MAX_WEIGHT)}원  (계좌의 {MAX_WEIGHT:.0%})")
    print(f"손절폭            max({ATR_STOP_MULT} x ATR, 진입가 - 20일 최저), 상한 {MAX_STOP_WIDTH:.0%}")
    print()

    # (이름, 진입가, ATR(20), 20일 최저 종가) — 규칙서 §3-2 표와 동일
    cases = [
        ("ATR이 넓다", 50_000, 1_500.0, 47_000),
        ("저점이 멀다", 20_000, 1_000.0, 17_200),
        ("상한 적용", 100_000, 1_500.0, 96_000),
        ("손절폭 초과", 40_000, 2_200.0, 33_000),
        ("변동성 초과", 15_000, 950.0, 14_200),
    ]

    header = (f"{'케이스':<12}{'진입가':>9}{'ATR':>8}{'ATR%':>7}{'20일최저':>10}"
              f"{'손절폭':>9}{'폭%':>7}{'손절가':>10}{'수량':>7}{'포지션':>12}{'비중':>7}{'실리스크':>10}")
    print(header)
    print("-" * len(header))

    for name, price, atr, low in cases:
        s = size_position(equity, price, atr, low)
        base = (f"{name:<12}{price:>9,}{atr:>8,.0f}{atr / price:>6.1%}{low:>10,}"
                f"{s.stop_width:>9,.0f}{s.stop_width / price:>6.1%}")
        if s.rejected:
            print(f"{base}   -> {s.rejected}")
            continue
        flag = " *" if s.capped else ""
        print(
            f"{base}{s.stop_price:>10,.0f}{s.shares:>7,}{s.position_value:>12,}"
            f"{s.weight:>6.1%}{s.risk_amount:>10,}{flag}"
        )

    print("\n  * = §3-1 10% 상한이 적용되어 수량이 축소됨 (실리스크가 0.5% 미만으로 내려감)")

    loss, pct = worst_case_loss(equity)
    print(f"\n§6 최악의 단일 라운드 손실 ({MAX_POSITIONS}종목 동시 손절): -{_fmt(loss)}원 ({pct:.1%})")
    print(f"§6 동일 섹터 최대 {MAX_PER_SECTOR}종목")
    print(f"§6-1 진입 속도: 주 {MAX_ENTRIES_PER_WEEK}종목 / 월 {MAX_ENTRIES_PER_MONTH}종목")

    print("\n§5 트레일링 손절가 예시 (최고종가 60,000 / 현재 ATR 1,800)")
    for label, rich in (("기본 K=3.0", False), ("고평가 진입 후 K=1.5", True)):
        print(f"  {label:<22} {trailing_stop(60_000, 1_800.0, rich):>10,.0f}원")

    print("\n§7 왕복 거래비용")
    for name, price, atr, low in cases[:3]:
        s = size_position(equity, price, atr, low)
        if s.shares:
            cost = round_trip_cost(s.position_value)
            print(f"  포지션 {s.position_value:>11,}원  ->  비용 {cost:>7,}원  ({cost / s.position_value:.3%})")

    print("\n§7 회전율별 연 비용")
    for label, months in (("설계 균형점 (월 1.5종목)", 8.0), ("진입 상한 (월 3종목)", 4.0), ("v0.1 추세추종 참고", 3.0)):
        turnover, cost = annual_cost_ratio(months)
        print(f"  {label:<26} 평균보유 {months:>4.1f}개월  회전율 {turnover:>6.0%}  연비용 {cost:>6.2%}")


if __name__ == "__main__":
    main()
