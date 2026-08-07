"""규칙서 §3(포지션 사이징) / §4(손절) / §6(리스크 한도) 계산기.

docs/trading-rules.md 의 공식을 그대로 구현한다.
규칙서가 바뀌면 이 파일도 같은 커밋에서 바꾼다.

사용:
    python tools/position_sizer.py
"""

from dataclasses import dataclass

# --- 규칙서 §3, §6 파라미터 -------------------------------------------------
RISK_PER_TRADE = 0.005   # 종목당 리스크 = 계좌의 0.5%
MAX_WEIGHT = 0.10        # 종목당 포지션 상한 = 계좌의 10%
ATR_STOP_MULT = 2.0      # 손절폭 = 2 x ATR(20)
ATR_TRAIL_MULT = 3.0     # 트레일링 = 최고종가 - 3 x ATR(20)
MAX_POSITIONS = 12       # 동시 보유 최대 종목 수
MAX_ATR_RATIO = 0.08     # §2-2 E: ATR/종가 상한

# --- 규칙서 §7 비용 --------------------------------------------------------
FEE_RATE = 0.00015       # 위탁수수료 (편도)
TAX_RATE = 0.0015        # 증권거래세 (매도 시) — 현행 세율 확인 필요
SLIPPAGE = 0.0010        # 슬리피지 (편도)


@dataclass
class Sizing:
    price: int
    atr: float
    stop_price: float
    shares: int
    position_value: int
    weight: float
    risk_amount: int
    capped: bool
    rejected: str | None


def size_position(equity: int, price: int, atr: float) -> Sizing:
    """규칙서 §3-1 공식. 수량은 내림, 금액은 원 단위."""
    atr_ratio = atr / price
    stop_price = price - ATR_STOP_MULT * atr

    if atr_ratio >= MAX_ATR_RATIO:
        return Sizing(price, atr, stop_price, 0, 0, 0.0, 0, False,
                      f"변동성 초과 (ATR/종가 {atr_ratio:.1%} >= {MAX_ATR_RATIO:.0%})")

    risk_budget = equity * RISK_PER_TRADE
    stop_width = ATR_STOP_MULT * atr
    shares = int(risk_budget // stop_width)

    # §3-1 상한: 포지션 금액 <= 계좌 x 10%
    max_shares = int((equity * MAX_WEIGHT) // price)
    capped = shares > max_shares
    if capped:
        shares = max_shares

    if shares == 0:
        return Sizing(price, atr, stop_price, 0, 0, 0.0, 0, capped,
                      "수량 0주 (주가 대비 자금 부족)")

    position_value = shares * price
    return Sizing(
        price=price,
        atr=atr,
        stop_price=stop_price,
        shares=shares,
        position_value=position_value,
        weight=position_value / equity,
        risk_amount=round(shares * stop_width),
        capped=capped,
        rejected=None,
    )


def round_trip_cost(position_value: int) -> int:
    """§7 왕복 비용. 매수(수수료+슬리피지) + 매도(수수료+세금+슬리피지)."""
    buy = position_value * (FEE_RATE + SLIPPAGE)
    sell = position_value * (FEE_RATE + TAX_RATE + SLIPPAGE)
    return round(buy + sell)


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
    print()

    cases = [
        ("보통 변동성", 50_000, 1_500.0),
        ("높은 변동성", 20_000, 1_200.0),
        ("낮은 변동성", 100_000, 1_500.0),
        ("변동성 초과", 15_000, 1_350.0),
    ]

    header = f"{'케이스':<12}{'주가':>9}{'ATR':>8}{'ATR%':>7}{'손절가':>10}{'수량':>7}{'포지션':>12}{'비중':>7}{'실리스크':>10}"
    print(header)
    print("-" * len(header))

    for name, price, atr in cases:
        s = size_position(equity, price, atr)
        if s.rejected:
            print(f"{name:<12}{price:>9,}{atr:>8,.0f}{atr / price:>6.1%}   -> {s.rejected}")
            continue
        flag = " *" if s.capped else ""
        print(
            f"{name:<12}{price:>9,}{atr:>8,.0f}{atr / price:>6.1%}"
            f"{s.stop_price:>10,.0f}{s.shares:>7,}{s.position_value:>12,}"
            f"{s.weight:>6.1%}{s.risk_amount:>10,}{flag}"
        )

    print("\n  * = §3-1 10% 상한이 적용되어 수량이 축소됨 (실리스크가 0.5% 미만으로 내려감)")

    loss, pct = worst_case_loss(equity)
    print(f"\n최악의 단일 라운드 손실 ({MAX_POSITIONS}종목 동시 손절): -{_fmt(loss)}원 ({pct:.1%})")

    print("\n왕복 거래비용 (§7)")
    for _, price, atr in cases[:3]:
        s = size_position(equity, price, atr)
        if s.shares:
            cost = round_trip_cost(s.position_value)
            print(f"  포지션 {s.position_value:>11,}원  ->  비용 {cost:>7,}원  ({cost / s.position_value:.3%})")


if __name__ == "__main__":
    main()
