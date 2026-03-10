#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import os, json, time, argparse, uuid
from dataclasses import dataclass
from typing import Dict, List, Optional, Literal
from datetime import time as dtime

import numpy as np
import pandas as pd
import pytz
import yaml
from ib_insync import IB, Stock, util

from core.events import Bar, OrderDecision
from core.strategy import DecisionEngine
from core.indicators import compute_indicators
from core.risk import RiskManager, Position

# ================= 配置 =================
@dataclass
class BTConfig:
    symbol: str = "TSLA"
    exchange: str = "SMART"
    currency: str = "USD"
    tz: str = "America/New_York"

    start_date: str = "2024-01-02"
    end_date:   str = "2024-12-31"

    bar_size: str = "1 min"
    what_to_show: str = "TRADES"
    use_rth: bool = True
    chunk_days: int = 10
    raw_dir: Optional[str] = None

    exec_at_next_open: bool = True
    slippage_bps: float = 1.0
    commission_per_share: float = 0.0035
    min_commission: float = 0.35

    initial_cash: float = 100_000.0
    force_liquidate_at_end: bool = False

    outdir: Optional[str] = None

    ib_host: str = "127.0.0.1"
    ib_port: int = 7496
    ib_client_id: int = 9011

# 与 orchestrator.yaml 对齐的下单配置
@dataclass
class OrderCfg:
    mode: Literal["market","bracket","limit_bracket"] = "market"
    tif_market: str = "DAY"
    # bracket & limit_bracket
    take_profit_pct: float = 0.01
    stop_loss_pct: float   = 0.005
    tif_bracket: str = "DAY"
    # limit_bracket 专用
    entry_limit_pct: float = -0.001
    tif_entry: str = "DAY"
    tif_exit: str  = "DAY"

def ny_tz():
    return pytz.timezone("America/New_York")

def ensure_tz_index(idx: pd.Index, tz: str) -> pd.DatetimeIndex:
    di = pd.to_datetime(idx)
    if getattr(di, "tz", None) is None:
        di = di.tz_localize(ny_tz(), nonexistent="shift_forward")
    return di.tz_convert(tz)

def apply_slippage(price: float, side: str, bps: float) -> float:
    if bps <= 0: return float(price)
    return float(price) * (1 + bps/10000.0) if side.upper()=="BUY" else float(price)*(1 - bps/10000.0)

def commission(shares: int, per_share: float, min_comm: float) -> float:
    gross = abs(int(shares)) * float(per_share)
    return float(max(min_comm, gross))

# ======= 时间窗口工具：仅 RTH 交易；数据保留 04:00–20:00 =======
def is_rth(ts: pd.Timestamp) -> bool:
    """09:30–16:00（美东）"""
    t = ts.tz_convert(ny_tz()).timetz().replace(tzinfo=None)
    return (dtime(9,30) <= t <= dtime(16,0))

def next_rth_bar_index(df: pd.DataFrame, start_i: int) -> Optional[int]:
    """从 start_i+1 开始找下一根在 RTH 窗口内的 bar 下标。"""
    for j in range(start_i + 1, len(df)):
        if is_rth(df.index[j]):
            return j
    return None


# =============== 历史数据 ===============
def fetch_hist_ib(cfg: BTConfig) -> pd.DataFrame:
    ib = IB()
    ib.connect(cfg.ib_host, cfg.ib_port, clientId=cfg.ib_client_id, timeout=30)

    contract = Stock(cfg.symbol, cfg.exchange, cfg.currency)
    ib.qualifyContracts(contract)

    tz = ny_tz()
    start_day = pd.Timestamp(cfg.start_date).tz_localize(tz).normalize()
    end_day   = pd.Timestamp(cfg.end_date).tz_localize(tz).normalize()

    # 每天原始数据保存目录
    raw_dir = cfg.raw_dir or f"raw_{cfg.symbol}_{cfg.bar_size.replace(' ','')}_{cfg.what_to_show}"
    os.makedirs(raw_dir, exist_ok=True)

    parts: List[pd.DataFrame] = []

    day = start_day
    while day <= end_day:
        # 用当天的收盘后时刻做 endDateTime（保证能拿到当天 RTH 全部 5s bar）
        day_end = (day + pd.Timedelta(hours=16, minutes=0))  # 16:00 当天
        end_str = day_end.strftime("%Y%m%d %H:%M:%S")

        # 每天一个文件名
        tag = cfg.bar_size.replace(" ", "")
        out_csv = os.path.join(raw_dir, f"{cfg.symbol}_{day.strftime('%Y-%m-%d')}_{tag}.csv")

        # 若已存在就跳过（可选：做缓存）
        if os.path.exists(out_csv):
            df_day = pd.read_csv(out_csv, parse_dates=["date"])
            df_day = df_day.set_index("date")
            df_day.index = ensure_tz_index(df_day.index, cfg.tz)
            parts.append(df_day)
            day += pd.Timedelta(days=1)
            continue

        # 请求 1 天
        bars = ib.reqHistoricalData(
            contract=contract,
            endDateTime=end_str,
            durationStr="1 D",
            barSizeSetting=cfg.bar_size,
            whatToShow=cfg.what_to_show,
            useRTH=True,         # 仅 RTH（09:30–16:00）
            formatDate=1,
            keepUpToDate=False
        )

        if not bars:
            print(f"[WARN] {cfg.symbol} {day.date()} bars empty/timeout")
            day += pd.Timedelta(days=1)
            time.sleep(0.5)
            continue

        df = util.df(bars)
        if df is None or df.empty:
            print(f"[WARN] {cfg.symbol} {day.date()} df empty")
            day += pd.Timedelta(days=1)
            time.sleep(0.5)
            continue

        # 统一列、时区
        df = df.rename(columns=str.lower)[["date", "open", "high", "low", "close", "average", "volume"]]
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        df.index = ensure_tz_index(df.index, cfg.tz)
        df = df.sort_index()

        # 兜底：只留 RTH（因为 useRTH=True 理论上已经是）
        df = df[df.index.map(is_rth)]

        # 每天落盘（把 index 写成 date 列，方便下次读）
        df.reset_index().to_csv(out_csv, index=False)
        print(f"[OK] saved {out_csv} rows={len(df)}")

        parts.append(df)
        day += pd.Timedelta(days=1)

        # 防 pacing
        time.sleep(0.3)

    ib.disconnect()

    if not parts:
        raise RuntimeError("历史数据为空：检查权限/时间范围/RTH/whatToShow/端口。")

    data = pd.concat(parts).sort_index()
    data = data[~data.index.duplicated(keep="first")]
    return data


# =============== 模拟券商（与 IBBroker 同口径） ===============
class SimBroker:
    def __init__(self, cfg: BTConfig, ocfg: OrderCfg):
        self.cfg = cfg
        self.ocfg = ocfg
        self.cash = cfg.initial_cash
        self.pos: Dict[str, Position] = {cfg.symbol: Position(symbol=cfg.symbol, quantity=0, avg_cost=0.0)}
        self.trades: List[dict] = []   # 实际成交
        self.orders: List[dict] = []   # 虚拟订单簿（entry / tp / sl）
        self._active_oca: Dict[str, dict] = {}  # oca_group -> dict(info)

    # —— 下单接口（签名与 IBBroker 对齐）——
    def place_market_order(self, symbol: str, side: str, qty: int):
        oid = f"mkt-{uuid.uuid4().hex[:8]}"
        self.orders.append({"id": oid, "type": "market", "symbol": symbol, "side": side.upper(), "qty": int(qty)})
        return {"orderId": oid}

    def place_limit_order(self, symbol: str, side: str, qty: int, price: float):
        oid = f"lmt-{uuid.uuid4().hex[:8]}"
        self.orders.append({"id": oid, "type": "limit", "symbol": symbol, "side": side.upper(), "qty": int(qty), "price": float(price)})
        return {"orderId": oid}

    def place_order_with_mode(self, *, symbol: str, side: str, qty: int, ref_price: float,
                              mode: str = "market",
                              tif_market: str = "DAY",
                              tp_pct: float = 0.01, sl_pct: float = 0.005, tif_bracket: str = "DAY",
                              entry_limit_pct: float = 0.0, tif_entry: str = "DAY", tif_exit: str = "DAY") -> dict:
        side = side.upper()
        result = {"mode": mode, "symbol": symbol, "qty": qty, "side": side, "orders": []}
        if mode == "market":
            # 记录意图；真实成交在撮合阶段落地
            oid = f"mkt-{uuid.uuid4().hex[:8]}"
            self.orders.append({"id": oid, "type": "market", "symbol": symbol, "side": side, "qty": int(qty), "tif": tif_market})
            result["orders"].append({"type": "market", "id": oid})
            return result

        # 计算价格
        if side == "BUY":
            tp_price = round(ref_price * (1.0 + tp_pct), 2)
            sl_price = round(ref_price * (1.0 - sl_pct), 2)
            entry_price = round(ref_price * (1.0 + entry_limit_pct), 2)
            exit_side = "SELL"
        else:
            tp_price = round(ref_price * (1.0 - tp_pct), 2)
            sl_price = round(ref_price * (1.0 + sl_pct), 2)
            entry_price = round(ref_price * (1.0 + entry_limit_pct), 2)
            exit_side = "BUY"

        oca_group = f"OCA-{symbol}-{uuid.uuid4().hex[:6]}"
        if mode == "limit_bracket":
            # 先挂入场限价，触发后激活 OCA 退出
            oid_entry = f"entry-{uuid.uuid4().hex[:8]}"
            self.orders.append({"id": oid_entry, "type": "entry_limit", "symbol": symbol, "side": side, "qty": int(qty),
                                "price": entry_price, "tif": tif_entry, "oca_group": oca_group, "tp": tp_price, "sl": sl_price, "exit_side": exit_side})
            result["orders"].append({"type": "entry_limit", "id": oid_entry, "price": entry_price})
            return result

        # 默认 bracket：市价入场 + 同时挂出 OCA 退出（激活在撮合成功后）
        oid_open = f"open-{uuid.uuid4().hex[:8]}"
        oid_tp   = f"tp-{uuid.uuid4().hex[:8]}"
        oid_sl   = f"sl-{uuid.uuid4().hex[:8]}"
        self.orders.append({"id": oid_open, "type": "open_market", "symbol": symbol, "side": side, "qty": int(qty), "tif": tif_bracket,
                            "oca_group": oca_group, "tp": tp_price, "sl": sl_price, "exit_side": exit_side})
        self._active_oca[oca_group] = {"symbol": symbol, "qty": int(qty), "tp": tp_price, "sl": sl_price, "exit_side": exit_side, "active": False}
        result["orders"] += [{"type":"open_market","id":oid_open},{"type":"take_profit","price":tp_price,"id":oid_tp},{"type":"stop_loss","price":sl_price,"id":oid_sl}]
        return result

    # —— 撮合内核：在 Backtester 中按 bar 调用 ——
    def _exec_trade(self, when: pd.Timestamp, symbol: str, side: str, qty: int, price: float, reason: str):
        side = side.upper()
        qty = int(qty); price = float(price)
        pos = self.pos[symbol]
        fee = commission(qty, cfg.commission_per_share, cfg.min_commission)
        px = apply_slippage(price, side, cfg.slippage_bps)

        if side == "BUY":
            total_cost = px * qty + fee
            if self.cash >= total_cost and qty > 0:
                old_qty = pos.quantity; old_cost = pos.avg_cost * old_qty
                new_qty = old_qty + qty; new_cost = old_cost + total_cost
                pos.quantity = new_qty
                pos.avg_cost = (new_cost / new_qty) if new_qty > 0 else 0.0
                self.cash -= total_cost
        else:
            sell_qty = min(qty, pos.quantity)
            if sell_qty > 0:
                proceed = px * sell_qty - fee
                self.cash += proceed
                pos.quantity -= sell_qty
                if pos.quantity == 0: pos.avg_cost = 0.0

        self.trades.append({"time": when, "side": side, "shares": qty, "price": px, "fee": fee, "reason": reason})

# =============== 回测引擎（RTH 交易约束 + RTH 下一根撮合） ===============
class Backtester:
    def __init__(self, data: pd.DataFrame, cfg: BTConfig, engine: DecisionEngine, order_cfg: OrderCfg, risk: Optional[RiskManager]=None):
        self.df = data.copy()
        self.cfg = cfg
        self.engine = engine
        self.order_cfg = order_cfg
        self.risk = risk
        self.broker = SimBroker(cfg, order_cfg)

        self.eq_curve: List[dict] = []
        self.risk_events: List[dict] = []
        self.orders_log: List[dict] = []

        self.df["next_open"] = self.df["open"].shift(-1)
        self.lookback = max(2, int(self.engine.cfg.get("macd_expand_min_bars", 1)) + 1)

    def _mk_bar(self, ts: pd.Timestamp, row: pd.Series) -> Bar:
        return Bar(symbol=self.cfg.symbol, time=pd.Timestamp(ts).to_pydatetime(),
                   open=float(row["open"]), high=float(row["high"]), low=float(row["low"]), close=float(row["close"]),
                   average=float(row["average"]), volume=float(row["volume"]), interval="5sec")

    def _log_order(self, **k):
        self.orders_log.append(k)

    def _process_exits_on_bar(self, i: int):
        """处理激活的 OCA 退出触发。规则：同根既触 TP 又触 SL -> 先 SL 后 TP（保守处理）。仅 RTH 检查。"""
        ts = self.df.index[i]
        if not is_rth(ts):
            return

        row = self.df.iloc[i]
        sym = self.cfg.symbol
        pos = self.broker.pos[sym]

        for oca, info in list(self.broker._active_oca.items()):
            if not info.get("active", False):
                continue
            if pos.quantity == 0:
                self.broker._active_oca.pop(oca, None)
                continue

            exit_side = info["exit_side"]; qty = min(info["qty"], abs(pos.quantity))
            tp = float(info["tp"]); sl = float(info["sl"])

            if pos.quantity > 0:
                hit_sl = row["low"]  <= sl
                hit_tp = row["high"] >= tp
            else:
                hit_sl = row["high"] >= sl
                hit_tp = row["low"]  <= tp

            if hit_sl:
                self.broker._exec_trade(ts, sym, exit_side, qty, sl, f"OCA_SL@{sl}")
                self._log_order(time=ts, oca_group=oca, type="stop_loss", price=sl, qty=qty)
                self.broker._active_oca.pop(oca, None)
                continue
            if hit_tp:
                self.broker._exec_trade(ts, sym, exit_side, qty, tp, f"OCA_TP@{tp}")
                self._log_order(time=ts, oca_group=oca, type="take_profit", price=tp, qty=qty)
                self.broker._active_oca.pop(oca, None)
                continue

    def _process_entries_on_bar(self, i: int):
        """处理挂着的入场与 bracket 激活；包含 limit_bracket 入场触发（仅 RTH）。"""
        ts = self.df.index[i]
        if not is_rth(ts):
            return

        row = self.df.iloc[i]
        sym = self.cfg.symbol

        # limit_bracket 入场触发：触达 entry_price 即成交，随后激活 OCA 退出（仅 RTH 检查）
        for ord_obj in list(self.broker.orders):
            if ord_obj["type"] != "entry_limit":
                continue
            if ord_obj.get("filled"):
                continue
            side = ord_obj["side"]
            entry_price = float(ord_obj["price"])
            qty = int(ord_obj["qty"])
            oca_group = ord_obj["oca_group"]
            exit_side = ord_obj["exit_side"]; tp = float(ord_obj["tp"]); sl = float(ord_obj["sl"])

            touched = (row["low"] <= entry_price) if side == "BUY" else (row["high"] >= entry_price)
            if touched:
                self.broker._exec_trade(ts, sym, side, qty, entry_price, f"ENTRY_LIMIT@{entry_price}")
                ord_obj["filled"] = True
                self.broker._active_oca[oca_group] = {"symbol": sym, "qty": qty, "tp": tp, "sl": sl, "exit_side": exit_side, "active": True}
                self._log_order(time=ts, type="entry_limit_fill", price=entry_price, qty=qty, oca_group=oca_group)

    def run(self):
        sym = self.cfg.symbol
        df = self.df

        # warmup
        bootstrap_n = int(self.engine.cfg.get("bootstrap_bars", 0))
        if bootstrap_n > 0 and len(df) > bootstrap_n:
            self.engine.bootstrap_history(sym, df.iloc[:bootstrap_n][["open", "high", "low", "close", "average", "volume"]])

        for i in range(len(df)):
            ts = df.index[i]
            row = df.iloc[i]

            # 权益曲线（全时段都计算市值）
            mtm = float(row["close"])
            equity = self.broker.cash + self.broker.pos[sym].quantity * mtm
            self.eq_curve.append({"time": ts, "close": mtm, "cash": float(self.broker.cash),
                                  "position": int(self.broker.pos[sym].quantity), "equity": float(equity)})

            # 风控（仅在 RTH 执行强平）
            if self.risk is not None:
                risk_res = self.risk.assess(self._mk_bar(ts, row), {sym: self.broker.pos[sym]})
                if getattr(risk_res, "should_liquidate", False):
                    qty_now = abs(self.broker.pos[sym].quantity)
                    if qty_now > 0:
                        side = "SELL" if self.broker.pos[sym].quantity > 0 else "BUY"
                        if self.cfg.exec_at_next_open:
                            j = next_rth_bar_index(df, i)
                            if j is not None:
                                exec_price = float(df.iloc[j]["open"])
                                self.broker._exec_trade(df.index[j], sym, side, qty_now, exec_price, f"risk_liquidation:{risk_res.reason}")
                        else:
                            if is_rth(ts):
                                self.broker._exec_trade(ts, sym, side, qty_now, float(row["close"]), f"risk_liquidation:{risk_res.reason}")
                        self.risk_events.append({"time": ts, "symbol": sym, "reason": risk_res.reason, "risk_score": float(risk_res.risk_score)})
                        self.broker._active_oca.clear()
                        continue

            # 先处理挂着的 limit 入场（可能上一根挂单，这一根 RTH 触发）
            self._process_entries_on_bar(i)

            # 指标（到当前为止子数据；包含 04:00–20:00 的上下文）
            sub_df = df.iloc[:i+1][["open", "high", "low", "close", "average", "volume"]].copy()
            ind = compute_indicators(
                sub_df,
                lookback=self.lookback,
                ma_fast=self.engine.cfg.get("ma_fast", 5),
                ma_slow=self.engine.cfg.get("ma_slow", 20),
                rsi_fast=self.engine.cfg.get("rsi_fast", 6),
                rsi_mid=self.engine.cfg.get("rsi_mid", 12),
                rsi_slow=self.engine.cfg.get("rsi_slow", 14),
                bb_period=self.engine.cfg.get("bb_period", 20),
                bb_std=self.engine.cfg.get("bb_std", 2.0),
                atr_period=self.engine.cfg.get("atr_period", 14),
                macd_fast=self.engine.cfg.get("macd_fast", 12),
                macd_slow=self.engine.cfg.get("macd_slow", 26),
                macd_signal=self.engine.cfg.get("macd_signal", 9),
                kdj_period=self.engine.cfg.get("kdj_period", 9),
                kdj_smooth_k=self.engine.cfg.get("kdj_smooth_k", 3),
                kdj_smooth_d=self.engine.cfg.get("kdj_smooth_d", 3),
                adx_period=self.engine.cfg.get("adx_period", 14),
            )

            # 策略：仅在 RTH 产生交易指令（但指标上下文不限于 RTH）
            decision: OrderDecision = OrderDecision(symbol=sym, action="HOLD", quantity=0, reason="non-RTH")
            if is_rth(ts):
                decision = self.engine.decide(self._mk_bar(ts, row), {sym: self.broker.pos[sym]}, indicators=ind)

            # 下单（记录意图）——撮合在下面执行；若非 RTH，不下单
            if decision.action in ("BUY","SELL") and decision.quantity > 0 and is_rth(ts):
                m = self.order_cfg.mode
                res = self.broker.place_order_with_mode(
                    symbol=sym, side=decision.action, qty=int(decision.quantity), ref_price=row["close"],
                    mode=m,
                    tif_market="DAY",
                    tp_pct=self.order_cfg.take_profit_pct, sl_pct=self.order_cfg.stop_loss_pct, tif_bracket=self.order_cfg.tif_bracket,
                    entry_limit_pct=self.order_cfg.entry_limit_pct, tif_entry=self.order_cfg.tif_entry, tif_exit=self.order_cfg.tif_exit
                )
                self._log_order(time=ts, event="place_order", mode=m, reason=decision.reason, details=res)

                # bracket：T+1（下一根 RTH 开盘）或当根 RTH 收盘
                if m == "bracket":
                    if self.cfg.exec_at_next_open:
                        j = next_rth_bar_index(df, i)
                        if j is not None:
                            open_px = float(df.iloc[j]["open"])
                            self.broker._exec_trade(df.index[j], sym, decision.action, int(decision.quantity), open_px, "OPEN(bracket)")
                            # 激活 OCA
                            for o in self.broker.orders[::-1]:
                                if o.get("type") == "open_market" and "oca_group" in o:
                                    g = o["oca_group"]; info = self.broker._active_oca.get(g)
                                    if info: info["active"] = True
                                    break
                    else:
                        # 当根收盘（仅 RTH）
                        self.broker._exec_trade(ts, sym, decision.action, int(decision.quantity), float(row["close"]), "OPEN(bracket)")
                        for o in self.broker.orders[::-1]:
                            if o.get("type") == "open_market" and "oca_group" in o:
                                g = o["oca_group"]; info = self.broker._active_oca.get(g)
                                if info: info["active"] = True
                                break

                # market：T+1（下一根 RTH 开盘）或当根 RTH 收盘
                if m == "market":
                    if self.cfg.exec_at_next_open:
                        j = next_rth_bar_index(df, i)
                        if j is not None:
                            open_px = float(df.iloc[j]["open"])
                            self.broker._exec_trade(df.index[j], sym, decision.action, int(decision.quantity), open_px, "OPEN(market)")
                    else:
                        self.broker._exec_trade(ts, sym, decision.action, int(decision.quantity), float(row["close"]), "OPEN(market)")

            # 退出触发（OCA，仅 RTH）
            self._process_exits_on_bar(i)

        # 期末强平（通常不用；若开启则仅当根是 RTH 时执行）
        if self.cfg.force_liquidate_at_end and self.broker.pos[sym].quantity != 0:
            last_ts = df.index[-1]
            if is_rth(last_ts):
                last_close = float(df["close"].iloc[-1])
                side = "SELL" if self.broker.pos[sym].quantity > 0 else "BUY"
                self.broker._exec_trade(last_ts, sym, side, abs(self.broker.pos[sym].quantity), last_close, "force close at end")
                self.broker._active_oca.clear()

        return self._report()

    def _report(self):
        eq = pd.DataFrame(self.eq_curve).set_index("time").sort_index()
        daily = eq.copy()
        daily["date"] = daily.index.tz_convert(ny_tz()).date
        daily = daily.groupby("date").agg(open_equity=("equity","first"), close_equity=("equity","last"))
        daily["ret"] = daily["close_equity"].pct_change().fillna(0.0)
        daily["cum_ret"] = (1 + daily["ret"]).cumprod() - 1

        trades_df = pd.DataFrame(self.broker.trades)
        if not trades_df.empty:
            trades_df = trades_df.set_index("time").sort_index()

        risk_df = pd.DataFrame(self.risk_events).set_index("time").sort_index() if self.risk_events else pd.DataFrame()

        orders_df = pd.DataFrame(self.orders_log)
        if not orders_df.empty:
            orders_df = orders_df.set_index("time").sort_index()

        final_eq = float(eq["equity"].iloc[-1])
        summary = {
            "symbol": cfg.symbol,
            "start_date": cfg.start_date,
            "end_date": cfg.end_date,
            "initial_cash": cfg.initial_cash,
            "final_equity": final_eq,
            "total_return_pct": float((final_eq / cfg.initial_cash - 1) * 100.0),
            "trades": int(len(trades_df)) if not trades_df.empty else 0,
            "daily_ret_mean": float(daily["ret"].mean()) if len(daily) else 0.0,
            "daily_ret_std": float(daily["ret"].std()) if len(daily) > 1 else 0.0,
            "max_drawdown_pct": float(self._max_dd(eq["equity"]) * 100.0),
            "sharpe_daily": float(self._sharpe(daily["ret"])) if len(daily) > 1 else 0.0
        }
        return eq, daily, trades_df, risk_df, orders_df, summary

    @staticmethod
    def _max_dd(series: pd.Series) -> float:
        roll_max = series.cummax()
        dd = series / roll_max - 1.0
        return float(dd.min() if len(dd) else 0.0)

    @staticmethod
    def _sharpe(daily_ret: pd.Series, rf: float=0.0) -> float:
        if len(daily_ret) < 2: return 0.0
        excess = daily_ret - rf/252.0
        return float(np.sqrt(252.0) * excess.mean() / (excess.std() + 1e-12))


# ================= 运行入口 =================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml", help="你的同一份 YAML")
    parser.add_argument("--symbol", default=None, help="覆盖 YAML 的 symbols[0]")
    parser.add_argument("--start", default=None, help="YYYY-MM-DD，覆盖回测开始")
    parser.add_argument("--end",   default=None, help="YYYY-MM-DD，覆盖回测结束")
    parser.add_argument("--mode",  choices=["market","bracket","limit_bracket"], default=None,
                        help="覆盖 YAML 的 order.mode")
    parser.add_argument("--closefill", action="store_true", help="同根收盘撮合；默认T+1（下一根 RTH 开盘）")
    args = parser.parse_args()

    # 1) 读 YAML
    with open(args.config, "r", encoding="utf-8") as f:
        cfg_yaml = yaml.safe_load(f)

    # 2) 基本取值
    broker = cfg_yaml.get("broker", {})
    data   = cfg_yaml.get("data", {})
    risk_y = cfg_yaml.get("risk", {})
    strat  = cfg_yaml.get("strategy", {})
    order  = cfg_yaml.get("order", {})
    symbols = cfg_yaml.get("symbols", ["TSLA"])
    symbol = (args.symbol or symbols[0]).strip().upper()

    # 3) 回测范围（你可在这里硬编码，也可在 YAML 里另设 bt.start/end 字段）
    start_date = args.start or "2025-12-26"
    end_date   = args.end   or "2025-12-26"

    # 4) BTConfig
    global cfg
    cfg = BTConfig(
        symbol=symbol,
        ib_host=broker.get("host", "127.0.0.1"),
        ib_port=int(broker.get("port", 7496)),
        ib_client_id=int(broker.get("client_id", 9001)),
        bar_size=data.get("bar_size", "1 min"),
        what_to_show=data.get("what_to_show", "TRADES"),
        use_rth=True,  # 我们在 fetch 时强制抓全时段，随后本地过滤
        start_date=start_date,
        end_date=end_date,
        exec_at_next_open=(not args.closefill),
    )

    # 5) 决策引擎参数（直接用 YAML 的 strategy）
    engine_cfg = dict(strat)  # 拷贝一份，避免引用
    engine = DecisionEngine(base_size=int(engine_cfg.get("base_size", 10)), cfg=engine_cfg)

    # 6) 风控
    risk = RiskManager(
        max_drawdown_pct=float(risk_y.get("max_drawdown_pct", 0.02)),
        hard_stop_price=float(risk_y.get("hard_stop_price", 0.0)),
    )

    # 7) 下单配置（与 YAML 对齐）
    mode = args.mode or order.get("mode", "market")
    bracket = order.get("bracket", {})
    limit_b = order.get("limit_bracket", {})
    order_cfg = OrderCfg(
        mode=mode,
        take_profit_pct=float(bracket.get("take_profit_pct", 0.01)),
        stop_loss_pct=float(bracket.get("stop_loss_pct", 0.005)),
        tif_bracket=str(bracket.get("tif","DAY")),
        entry_limit_pct=float(limit_b.get("entry_limit_pct", -0.001)),
        tif_entry=str(limit_b.get("tif_entry","DAY")),
        tif_exit=str(limit_b.get("tif_exit","DAY")),
    )

    print("[1/3] 拉取历史数据（09:30–16:00）…")
    data_df = fetch_hist_ib(cfg)
    raw_csv = f"hist_{cfg.symbol}_{cfg.start_date}_{cfg.end_date}_5s.csv"
    data_df.to_csv(raw_csv)
    print(f"数据条数: {len(data_df)}; 范围: {data_df.index[0]} ~ {data_df.index[-1]}")

    print("[2/3] 回测（仅 RTH 交易）…")
    bt = Backtester(data_df, cfg, engine, order_cfg, risk=risk)
    eq, daily, trades, risk_df, orders_df, summary = bt.run()

    outdir = f"bt_report_{cfg.symbol}_{cfg.start_date}_{cfg.end_date}_{order_cfg.mode}"
    os.makedirs(outdir, exist_ok=True)

    print("[3/3] 导出报告…")
    eq.to_csv(os.path.join(outdir, "equity_curve.csv"))
    daily.to_csv(os.path.join(outdir, "daily_returns.csv"))
    trades.to_csv(os.path.join(outdir, "trades.csv"))
    risk_df.to_csv(os.path.join(outdir, "risk_events.csv"))
    orders_df.to_csv(os.path.join(outdir, "orders.csv"))
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[OK] 报告目录：{os.path.abspath(outdir)}")


if __name__ == "__main__":
    main()
