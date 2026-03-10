from __future__ import annotations
from typing import Callable, Dict, List
from dataclasses import dataclass
import pandas as pd
from datetime import datetime
from ib_insync import IB, Stock, util
from .events import Bar


@dataclass
class _Sub:
    contract: Stock
    bars: any
    cb: Callable


class IBDataProvider:
    """
    - 使用 reqHistoricalData(keepUpToDate=True) 订阅滚动 1min K 线
    - 自动处理断线重连后的重绑
    - 统一 f-string 日志，logger 缺省时使用 print 兜底
    """
    def __init__(
        self,
        ib: IB,
        bar_size: str,
        duration: str,
        what_to_show: str = "TRADES",
        use_rth: bool = True,
        logger=None,
    ):
        self.ib = ib
        self.bar_size = bar_size
        self.duration = duration
        self.what_to_show = what_to_show
        self.use_rth = use_rth
        self._logger = logger
        self._subs: Dict[str, _Sub] = {}

        # 事件绑定
        self.ib.disconnectedEvent += self._on_disconnected
        self.ib.connectedEvent += self._on_connected
        self.ib.errorEvent += lambda reqId, code, msg, _: self._log(
            "error", f"[IB]{code} req={reqId}: {msg}"
        )

    # ---------- 公共接口 ----------
    def subscribe_1min(self, symbols: List[str], on_bar: Callable[[Bar], None]) -> None:
        """
        订阅“滚动历史K线”（1min 例）：ib_insync 会通过 BarDataList.updateEvent 推新 bar。
        """
        for sym in map(self._norm_sym, symbols):
            contract = self._mk_contract(sym)

            # 先取消旧监听（避免重复回调）
            self._clear_update_event(sym)
            bars = self._req_hist(contract)
            cb = self._mk_update_cb(sym, on_bar, emit_intra_bar=False)  # False=每分钟一次；True=每5s刷新
            bars.updateEvent += cb

            self._subs[sym] = _Sub(contract=contract, bars=bars, cb=cb)

    # 预留：秒级接口占位
    def subscribe_seconds_interface(self, symbols, on_bar):
        pass

    def get_historical_bars(self, symbol: str,
                            duration: str = "1 D",
                            bar_size: str = "1 min",
                            what_to_show: str = None,
                            use_rth: bool = None) -> pd.DataFrame:
        """
        拉取历史K线数据（阻塞式），返回 DataFrame：
        index=time, columns=open/high/low/close/volume

        参数：
            symbol: 股票代码
            duration: 历史范围，如 "1 D", "5 D", "1 W", "1 M"
            bar_size: Bar 粒度，如 "1 min", "5 mins", "1 day"
            what_to_show: 可选覆盖全局设置 ("TRADES" / "MIDPOINT")
            use_rth: 是否只看常规交易时段（默认取 self.use_rth）
        """
        s = str(symbol).strip().upper()
        contract = self._mk_contract(s)
        what = what_to_show or self.what_to_show
        rth = self.use_rth if use_rth is None else use_rth

        try:
            bars = self.ib.reqHistoricalData(
                contract,
                endDateTime="",
                durationStr=duration,
                barSizeSetting=bar_size,
                whatToShow=what,
                useRTH=rth,
                formatDate=1,
                keepUpToDate=False  # ⭐ 历史拉取模式（一次性）
            )
        except Exception as e:
            self._log("error", f"[DATA] get historical bars({s}) failed: {e}")
            return pd.DataFrame()

        if not bars:
            self._log("warning", f"[DATA] get historical bars({s}) returned empty")
            return pd.DataFrame()

        df = util.df(bars)  # ib_insync 自带转换
        # 格式清理：统一列名
        df = df.rename(columns=str.lower)
        df['symbol'] = s
        df = df[['date', 'open', 'high', 'low', 'close', 'volume']]
        df = df.rename(columns={'date': 'time'})
        df.set_index('time', inplace=True)

        self._log("info", f"[DATA] fetched {len(df)} bars for {s} in {bar_size}")
        return df

    # ---------- 内部工具 ----------
    @staticmethod
    def _norm_sym(sym: str) -> str:
        return str(sym).strip().upper()

    def _log(self, level: str, msg: str) -> None:
        logger = self._logger
        if logger is None:
            print(f"[{level.upper()}] {msg}")
            return
        method = getattr(logger, level.lower(), None) or getattr(logger, "warning", None)
        (method or print)(msg)

    def _mk_contract(self, sym: str) -> Stock:
        c = Stock(sym, "SMART", "USD")
        try:
            self.ib.qualifyContracts(c)
        except Exception as e:
            self._log("warning", f"[DATA] qualifyContracts({sym}) failed: {e}")
        return c

    def _req_hist(self, contract: Stock):
        return self.ib.reqHistoricalData(
            contract,
            endDateTime="",
            durationStr=self.duration,       # 如 "2 D"
            barSizeSetting=self.bar_size,    # 如 "1 min"
            whatToShow=self.what_to_show,    # TRADES / MIDPOINT ...
            useRTH=self.use_rth,
            formatDate=1,
            keepUpToDate=True,               # ⭐ 滚动更新
        )

    def _mk_update_cb(self, sym, on_bar, emit_intra_bar: bool = False):
        def _on_update(barlist, hasNewBar):
            if not barlist:
                return
            # 仅在收盘触发
            if not emit_intra_bar and not hasNewBar:
                return

            # 收盘用上一根；盘中用当前最后一根
            idx = -2 if (hasNewBar and not emit_intra_bar and len(barlist) >= 2) else -1
            last = barlist[idx]
            when = last.date if isinstance(last.date, datetime) else util.parseIBDatetime(last.date)
            on_bar(Bar(
                symbol=sym, time=when,
                open=last.open, high=last.high, low=last.low, close=last.close,
                volume=last.volume, interval="1min",
            ))

        return _on_update

    def _clear_update_event(self, sym: str):
        sub = self._subs.get(sym)
        if sub and getattr(sub, "bars", None):
            try:
                sub.bars.updateEvent.clear()
            except Exception:
                pass

    # ---------- 连接事件 ----------
    def _on_disconnected(self):
        self._log("warning", "[IB] disconnected")

    def _on_connected(self):
        self._log("info", "[IB] reconnected; re-subscribing HMDS streams")
        if not self._subs:
            return

        # 清旧监听，逐一重绑
        items = list(self._subs.items())
        for sym, sub in items:
            self._clear_update_event(sym)

        for sym, sub in items:
            try:
                bars = self._req_hist(sub.contract)
                bars.updateEvent += sub.cb
                self._subs[sym] = _Sub(contract=sub.contract, bars=bars, cb=sub.cb)
                self.ib.sleep(0.2)  # 略微错峰
                self._log("info", f"[IB] re-subscribed {sym}")
            except Exception as e:
                self._log("error", f"[IB] rebind {sym} failed: {e}")
