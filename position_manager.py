from __future__ import annotations
from typing import Dict, Iterable, Optional
from .risk import Position


class PositionManager:
    def __init__(self):
        self.positions: Dict[str, Position] = {}

    def update_from_ib(self, ib_positions, allowlist: Optional[Iterable[str]] = None) -> None:
        allow = set([s.strip().upper() for s in allowlist]) if allowlist else None
        new_map: Dict[str, Position] = {}
        for p in ib_positions:
            sym = (getattr(p.contract, 'symbol', None) or getattr(p.contract, 'localSymbol', '') or '').strip().upper()
            if allow and sym not in allow:
                # 非白名单直接跳过；如果你想“清理”已存在的旧记录，这里也不加入即可
                continue
            qty = int(p.position)
            avg_cost = float(p.avgCost) if getattr(p, 'avgCost', None) else 0.0
            new_map[sym] = Position(symbol=sym, quantity=qty, avg_cost=avg_cost)
        self.positions = new_map

    def apply_fill(self, symbol: str, fill_qty: int, fill_price: float) -> None:
        pos = self.positions.get(symbol)
        if pos is None:
            # 建仓
            self.positions[symbol] = Position(symbol=symbol, quantity=fill_qty, avg_cost=fill_price)
            return
        new_qty = pos.quantity + fill_qty
        if new_qty == 0:
            self.positions[symbol] = Position(symbol=symbol, quantity=0, avg_cost=0.0)
        elif (pos.quantity > 0 and fill_qty > 0) or (pos.quantity < 0 and fill_qty < 0):
            # 加仓：更新均价
            pos.avg_cost = (pos.avg_cost * abs(pos.quantity) + fill_price * abs(fill_qty)) / abs(new_qty)
            pos.quantity = new_qty
        else:
            # 减仓或反手：简单处理
            pos.quantity = new_qty
            if pos.quantity == 0:
                pos.avg_cost = 0.0