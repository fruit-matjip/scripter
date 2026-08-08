"""거래비용 모델 — 규칙서 §7.

이 비용을 반영하지 않은 백테스트 결과는 폐기한다 (§7).

⚠️ 증권거래세는 연도별로 바뀐다. 백테스트 기간이 여러 해에 걸치면
   연도별 세율을 적용해야 한다. 현재는 단일 세율만 지원하며,
   그 한계를 결과 리포트에 반드시 명시할 것.
"""

from __future__ import annotations

from dataclasses import dataclass

FEE_RATE = 0.00015     # 위탁수수료 (편도)
TAX_RATE = 0.0015      # 증권거래세 (매도 시) — 현행 세율 확인 필요
SLIPPAGE = 0.0010      # 슬리피지 (편도), 시가 시장가 주문 기준

BUY_COST_RATE = FEE_RATE + SLIPPAGE               # 0.115%
SELL_COST_RATE = FEE_RATE + TAX_RATE + SLIPPAGE   # 0.265%
ROUND_TRIP_RATE = BUY_COST_RATE + SELL_COST_RATE  # 0.380%


@dataclass(frozen=True)
class Fill:
    """체결 결과. 현금 흐름은 비용을 **포함한** 값이다."""

    price: float          # 체결 단가 (슬리피지 반영 전 기준가)
    shares: int
    gross: float          # price * shares
    cost: float           # 수수료 + 세금 + 슬리피지
    cash_delta: float     # 계좌 현금 변화 (매수는 음수)


def buy(price: float, shares: int) -> Fill:
    gross = price * shares
    cost = gross * BUY_COST_RATE
    return Fill(price, shares, gross, cost, -(gross + cost))


def sell(price: float, shares: int) -> Fill:
    gross = price * shares
    cost = gross * SELL_COST_RATE
    return Fill(price, shares, gross, cost, gross - cost)


def annual_cost_ratio(avg_hold_months: float) -> tuple[float, float]:
    """평균 보유 기간 -> (연 회전율, 연 비용률). 규칙서 §7 표 검산용.

    설계 균형점은 평균 8개월 = 회전율 150% = 연 0.57%다.
    실제 회전율이 설계값의 2배를 넘으면 규칙이 의도대로 작동하지 않는 것이다.
    """
    turnover = 12.0 / avg_hold_months
    return turnover, turnover * ROUND_TRIP_RATE
