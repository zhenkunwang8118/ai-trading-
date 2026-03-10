from __future__ import annotations
from typing import Optional
from ib_insync import IB, Stock, MarketOrder, LimitOrder, StopOrder, Order, Trade
import time
import uuid


class IBBroker:
    def __init__(self, ib: IB, account: Optional[str] = None, allow_symbols: Optional[list[str]] = None, logger=None):
        self.ib = ib
        self.account = account
        self.allow_symbols = [str(s) for s in (allow_symbols or [])]
        self.logger = logger

    def _validate_symbol(self, symbol: str) -> bool:
        if not isinstance(symbol, str):
            return False
        s = symbol.strip().upper()
        if not s or s in ("TRUE", "FALSE", "NONE"):
            return False
        if self.allow_symbols and s not in [x.strip().upper() for x in self.allow_symbols]:
            return False
        return True

    def _stock(self, symbol: str) -> Stock:
        return Stock(symbol.strip().upper(), 'SMART', 'USD')

    def place_market_order(self, symbol: str, side: str, qty: int) -> Trade:
        if not self._validate_symbol(symbol):
            self.logger and self.logger.warning("Rejected market order: invalid symbol %r", symbol)
            raise ValueError(f"Invalid symbol: {symbol!r}")
        contract = self._stock(symbol)
        order = MarketOrder('BUY' if side.upper() == 'BUY' else 'SELL', qty)
        return self.ib.placeOrder(contract, order)

    def place_limit_order(self, symbol: str, side: str, qty: int, price: float) -> Trade:
        if not self._validate_symbol(symbol):
            self.logger and self.logger.warning("Rejected limit order: invalid symbol %r", symbol)
            raise ValueError(f"Invalid symbol: {symbol!r}")
        contract = self._stock(symbol)
        order = LimitOrder('BUY' if side.upper() == 'BUY' else 'SELL', qty, price)
        return self.ib.placeOrder(contract, order)

    def place_order_with_mode(self, *, symbol: str, side: str, qty: int, ref_price: float,
                              mode: str = "market",
                              tif_market: str = "DAY",
                              tp_pct: float = 0.01, sl_pct: float = 0.005, tif_bracket: str = "DAY",
                              entry_limit_pct: float = 0.0, tif_entry: str = "DAY", tif_exit: str = "DAY") -> dict:
        if not self._validate_symbol(symbol):
            self.logger and self.logger.warning("Rejected order: invalid symbol %r", symbol)
            raise ValueError(f"Invalid symbol: {symbol!r}")

        side = side.upper()
        contract = self._stock(symbol)
        result = {"mode": mode, "symbol": symbol, "qty": qty, "side": side, "orders": []}

        if mode == "market":
            order = MarketOrder('BUY' if side == 'BUY' else 'SELL', qty)
            order.tif = tif_market
            trade = self.ib.placeOrder(contract, order)
            result["orders"].append({"type": "market", "trade": trade})
            return result

        if mode == "limit_bracket":
            entry_price = round(ref_price * (1.0 + entry_limit_pct), 2)
            if side == 'BUY':
                tp_price = round(ref_price * (1.0 + tp_pct), 2)
                sl_price = round(ref_price * (1.0 - sl_pct), 2)
                exit_side = 'SELL'
            else:
                tp_price = round(ref_price * (1.0 - tp_pct), 2)
                sl_price = round(ref_price * (1.0 + sl_pct), 2)
                exit_side = 'BUY'

            entry_order = LimitOrder('BUY' if side == 'BUY' else 'SELL', qty, entry_price)
            entry_order.tif = tif_entry
            entry_trade = self.ib.placeOrder(contract, entry_order)

            oca_group = f"OCA-{symbol}-{int(time.time())}-{uuid.uuid4().hex[:6]}"
            tp_order = LimitOrder(exit_side, qty, tp_price)
            tp_order.ocaGroup = oca_group
            tp_order.ocaType = 1
            tp_order.tif = tif_exit
            sl_order = StopOrder(exit_side, qty, sl_price)
            sl_order.ocaGroup = oca_group
            sl_order.ocaType = 1
            sl_order.tif = tif_exit
            tp_trade = self.ib.placeOrder(contract, tp_order)
            sl_trade = self.ib.placeOrder(contract, sl_order)

            result["orders"] += [
                {"type": "entry_limit", "price": entry_price, "trade": entry_trade},
                {"type": "take_profit", "price": tp_price, "trade": tp_trade},
                {"type": "stop_loss", "price": sl_price, "trade": sl_trade},
            ]
            result |= {"oca_group": oca_group, "tp_pct": tp_pct, "sl_pct": sl_pct, "entry_limit_pct": entry_limit_pct,
                       "ref_price": ref_price}
            return result

        # 默认 bracket：市价开仓 + OCA 退出
        open_order = MarketOrder('BUY' if side == 'BUY' else 'SELL', qty)
        open_order.tif = tif_bracket
        open_trade = self.ib.placeOrder(contract, open_order)
        if side == 'BUY':
            tp_price = round(ref_price * (1.0 + tp_pct), 2)
            sl_price = round(ref_price * (1.0 - sl_pct), 2)
            exit_side = 'SELL'
        else:
            tp_price = round(ref_price * (1.0 - tp_pct), 2)
            sl_price = round(ref_price * (1.0 + sl_pct), 2)
            exit_side = 'BUY'
        oca_group = f"OCA-{symbol}-{int(time.time())}-{uuid.uuid4().hex[:6]}"
        tp_order = LimitOrder(exit_side, qty, tp_price)
        tp_order.ocaGroup = oca_group
        tp_order.ocaType = 1
        tp_order.tif = tif_bracket
        sl_order = StopOrder(exit_side, qty, sl_price)
        sl_order.ocaGroup = oca_group
        sl_order.ocaType = 1
        sl_order.tif = tif_bracket
        tp_trade = self.ib.placeOrder(contract, tp_order)
        sl_trade = self.ib.placeOrder(contract, sl_order)
        result["orders"] += [{"type": "open_market", "trade": open_trade},
                             {"type": "take_profit", "price": tp_price, "trade": tp_trade},
                             {"type": "stop_loss", "price": sl_price, "trade": sl_trade}]
        result |= {"oca_group": oca_group, "tp_pct": tp_pct, "sl_pct": sl_pct, "ref_price": ref_price}
        return result

