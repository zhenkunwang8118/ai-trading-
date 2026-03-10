from __future__ import annotations
from dataclasses import dataclass
from typing import Dict
from .events import Bar, RiskAssessment


@dataclass
class Position:
    symbol: str
    quantity: int
    avg_cost: float  # 均价


class RiskManager:
    """每到 1min bar（或秒级bar）时，计算和当前持仓相关的风险，并给出是否应清仓的建议。"""
    def __init__(self, max_drawdown_pct: float = 0.02, hard_stop_price: float = 0.0):
        self.max_drawdown_pct = max_drawdown_pct
        self.hard_stop_price = hard_stop_price

    def assess(self, bar: Bar, positions: Dict[str, Position]) -> RiskAssessment:
        pos = positions.get(bar.symbol)
        if not pos or pos.quantity == 0:
            return RiskAssessment(symbol=bar.symbol, time=bar.time, risk_score=0.0, should_liquidate=False, reason="no_position")

        # 简易风险：当前价相对均价的回撤
        drawdown = 0.0
        if pos.avg_cost > 0:
            drawdown = (pos.avg_cost - bar.close) / pos.avg_cost

        hard_stop_hit = False
        if self.hard_stop_price > 0 and bar.close <= self.hard_stop_price:
            hard_stop_hit = True

        should_liq = hard_stop_hit or (drawdown >= self.max_drawdown_pct and pos.quantity > 0)
        risk_score = max(0.0, min(1.0, drawdown / max(self.max_drawdown_pct, 1e-6)))

        reason = []
        if hard_stop_hit:
            reason.append(f"hit_hard_stop@{self.hard_stop_price}")
        if drawdown >= self.max_drawdown_pct:
            reason.append(f"drawdown {drawdown:.4f} >= threshold {self.max_drawdown_pct:.4f}")
        if not reason:
            reason.append("within_risk_limits")
        return RiskAssessment(symbol=bar.symbol, time=bar.time, risk_score=risk_score, should_liquidate=should_liq, reason=":".join(reason))