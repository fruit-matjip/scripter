"""백테스트 실행 하네스 — 규칙서 ③단계.

    python tools/run_backtest.py                      # 합성 데이터 데모
    python tools/run_backtest.py --data data/krx.npz  # 실데이터

⚠️ 합성 데이터 결과는 **전략 성과가 아니다.** 결정론적 톱니라 항상 회복하므로
   승률·수익률에 의미가 없다. 배관이 연결되어 있는지 보는 용도다.

§9-1이 요구하는 비교 실험을 함께 돌린다.
  - §2-1 시장 게이트 유무
  - §5-2 K 조정 3안 (①고정 ②즉시매도 ③K조정)
규칙서 §5-2는 ③이 ①·②보다 낫다는 증거가 없으면 ①로 되돌리라고 요구한다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backtest import metrics                        # noqa: E402
from backtest.data import load_npz                  # noqa: E402
from backtest.engine import Backtester              # noqa: E402
from backtest.rules import RuleConfig               # noqa: E402

VARIANTS = {
    "기준 (§5-2 ③ K조정)": RuleConfig(),
    "§2-1 게이트 없음": RuleConfig(use_market_gate=False),
    "§5-2 ① K 고정 3.0": RuleConfig(use_rich_trail=False),
    "§5-2 ② 고평가 시 즉시매도": RuleConfig(use_rich_trail=True,
                                          sell_immediately_when_rich=True),
}


def load(path: str | None):
    if path:
        panel = load_npz(path)
        idx = np.nanmean(panel.close, axis=1)   # 지수 대용. 실제로는 KOSPI를 넣을 것.
        print(f"실데이터: {len(panel.dates)} 거래일 × {len(panel.tickers)} 종목")
        print("⚠️ 시장 게이트에 KOSPI 대신 유니버스 평균을 쓰고 있다. 실제 지수로 교체할 것.\n")
        return panel, idx
    from tests.synthetic import make_trending_panel

    print("합성 데이터 데모 — 이 수치는 전략 성과가 아니다.\n")
    return make_trending_panel(n_days=1400, n_tickers=9)


def main() -> None:
    p = argparse.ArgumentParser(description="백테스트 실행 (규칙서 ③단계)")
    p.add_argument("--data", help="tools/fetch_data.py가 만든 .npz")
    p.add_argument("--capital", type=float, default=30_000_000.0)
    p.add_argument("--diagnose", action="store_true", help="거부 사유 분포 출력")
    a = p.parse_args()

    panel, idx = load(a.data)

    base = None
    for name, cfg in VARIANTS.items():
        bt = Backtester(panel, cfg, index_closes=idx, initial_capital=a.capital,
                        collect_rejections=a.diagnose and base is None)
        r = bt.run()
        if base is None:
            base = r
        try:
            m = metrics.compute(r)
        except ValueError as e:
            print(f"[{name}] 지표 계산 불가: {e}")
            continue
        print(f"\n### {name}")
        print(m.render())

    if a.diagnose and base is not None:
        print("\n### 진입 차단 사유 (§6 한도·게이트)")
        for k, v in sorted(base.entries_blocked.items(), key=lambda x: -x[1]):
            print(f"  {v:7,}  {k}")
        print("\n### 거부 사유 상위 15 (§1 유니버스 · §2 진입 조건)")
        for k, v in sorted(base.rejections.items(), key=lambda x: -x[1])[:15]:
            print(f"  {v:7,}  {k}")
        if base.alerts:
            print(f"\n### §6-2 알림 {len(base.alerts)}건")
            for d, tk, msg in base.alerts[:10]:
                print(f"  {d}  {tk:<10}{msg}")


if __name__ == "__main__":
    main()
