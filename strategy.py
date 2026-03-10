from __future__ import annotations
from typing import Dict, Optional
import numpy as np
import pandas as pd
import math
from .events import Bar, OrderDecision
from .risk import Position


def is_diff_local_max_confirmed(diff, left=8, right=8):
    """
    判断 DIF 是否形成确认的局部高点
    """
    # 只要有 None / NaN，直接 False
    for v in diff:
        if v is None:
            return False
        if isinstance(v, float) and math.isnan(v):
            return False
    if len(diff) < left + right + 1:
        return False

    peak = diff[-right-1]
    left_vals = diff[-right-left-1:-right-1]
    right_vals = diff[-right:]

    return all(peak > x for x in left_vals) and all(peak > x for x in right_vals)


def is_diff_local_min_confirmed(diff, left=8, right=8):
    """
    判断 DIF 是否形成确认的局部低点
    """
    # 只要有 None / NaN，直接 False
    for v in diff:
        if v is None:
            return False
        if isinstance(v, float) and math.isnan(v):
            return False
    if len(diff) < left + right + 1:
        return False

    trough = diff[-right-1]
    left_vals = diff[-right-left-1:-right-1]
    right_vals = diff[-right:]

    return all(trough < x for x in left_vals) and all(trough < x for x in right_vals)


class DecisionEngine:
    """
    调用方式：
        decision = strategy.decide(bar, positions, indicators=ind_now)

    共振逻辑：
        MACD：DIF>DEA且0轴上方，柱状图正值放大
        KDJ：K>D且处于20以下金叉
        VOL：当前成交量 > 上一根 * 1.2 且价格上涨
        RSI：RSI(14)上穿50，RSI(6)>RSI(12)
        满足四项 = BUY；反向四项 = SELL

    变更点：
        - 新增 _buy_quantity()：统一计算买入数量
        - 有持仓则不再加仓：若 long_qty > 0，则买入数量恒为 0
        - 收盘一定清仓（EOD 强制执行）
    """

    def __init__(self, base_size: int = 10, cfg: Optional[dict] = None):
        self.base_size = base_size
        self.cfg = cfg or {}
        self.history: dict[str, pd.DataFrame] = {}
        self.state = {}  # per-symbol confirm & cooldown

    # ---------------- 内部工具 ----------------
    def _get_state(self, symbol: str):
        if symbol not in self.state:
            self.state[symbol] = {
                "confirm_buy": 0,
                "confirm_sell": 0,
                "cooldown": 0,
                "seen_rsi_floor": False,  # 是否曾见 RSI5 < floor（默认30）
                "seen_rsi_ceiling": False,
                "entry_price": None,
                "risk_R": None,  # 入场时确定的 R = entry - stop
            }
        return self.state[symbol]

    @staticmethod
    def _as_float(x):
        try:
            f = float(x)
            return f if np.isfinite(f) else None
        except Exception:
            return None

    @staticmethod
    def _all_not_none(*args) -> bool:
        return all(a is not None for a in args)

    @staticmethod
    def _last2(ind: Dict[str, list], key: str):
        seq = ind.get(key)
        if not isinstance(seq, list) or len(seq) < 2:
            return None, None
        return DecisionEngine._as_float(seq[-1]), DecisionEngine._as_float(seq[-2])

    @staticmethod
    def _tail(ind: Dict[str, list], key: str, n: int):
        seq = ind.get(key)
        if not isinstance(seq, list) or len(seq) < n:
            return None
        return [DecisionEngine._as_float(v) for v in seq[-n:]]

    @staticmethod
    def _increasing(seq) -> bool:
        """严格递增（每对都可比较且 b>a）。"""
        if not isinstance(seq, list) or len(seq) < 2:
            return False
        return all(
            (a is not None and b is not None and b > a)
            for a, b in zip(seq[:-1], seq[1:])
        )

    @staticmethod
    def _decreasing(seq) -> bool:
        """严格递减（每对都可比较且 b<a）。"""
        if not isinstance(seq, list) or len(seq) < 2:
            return False
        return all(
            (a is not None and b is not None and b < a)
            for a, b in zip(seq[:-1], seq[1:])
        )

    @staticmethod
    def _g(d: Dict, key: str):
        v = d.get(key)
        if v is None:
            return None
        try:
            v = float(v)
        except Exception:
            return None
        if np.isnan(v) or np.isinf(v):
            return None
        return v

    def bootstrap_history(self, symbol: str, df: "pd.DataFrame") -> None:
        if df is None:
            return
        if not isinstance(df, pd.DataFrame) or df.empty:
            return
        if "time" in df.columns and df.index.name != "time":
            df = df.set_index("time")
        self.history[str(symbol)] = df.copy()

    def update_history(self, bar: "Bar") -> None:
        sym = bar.symbol
        max_bars = int(self.cfg.get("max_history_bars", 500))
        df = self.history.get(sym)
        if df is None or df.empty:
            df = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
            df.index.name = "time"
        ts = pd.Timestamp(bar.time)
        df.loc[ts] = [bar.open, bar.high, bar.low, bar.close, bar.volume]
        df = df[~df.index.duplicated(keep="last")].sort_index()
        if len(df) > max_bars:
            df = df.iloc[-max_bars:].copy()
        self.history[sym] = df

    # ---------------- 统一买入量计算 ----------------
    def _buy_quantity(self, symbol: str, long_qty: int) -> int:
        if long_qty > 0:
            return 0
        return int(self.base_size)

    # ---------------- 主逻辑 ----------------

    # =========================
    # 主入口：统一调用接口
    # =========================
    def decide(self, bar, positions, indicators=None):
        strategy_type = self.cfg.get("strategy_type", "4_factor").lower()

        if strategy_type == "vwap_rsi":
            return self.decide_vwap_rsi(bar, positions, indicators)
        elif strategy_type == "4_factor":
            return self.decide_test(bar, positions, indicators)
        else:
            raise ValueError(f"Unknown strategy_type: {strategy_type}")
        # return self.decide_test(bar, positions, indicators)

    # =========================
    # 四指标共振
    # =========================
    def decide_4_factor(self, bar: Bar, positions: Dict[str, Position],
               indicators: Optional[Dict[str, list]] = None) -> OrderDecision:
        """
        四指标共振（基于序列指标、无 _seq 键）：
          - MACD：本根金叉/死叉 + 0轴过滤 + 柱状图连续放大/加深(可设N根)
          - KDJ：来自极值区的金/死叉（上一根在<20或>80，本根发生交叉）
          - VOL：放量 + 价格同向
          - RSI：RSI6跨越50 + RSI6/RSI12交叉
        触发：连续满足 min_confirm_bars 根；成交后 cooldown_bars 冷却。
        收盘：强制清仓 + 冷却。
        """
        symbol = bar.symbol
        bt = bar.time
        ind = indicators or {}
        st = self._get_state(symbol)

        # === 参数 ===
        vol_up_ratio = float(self.cfg.get("vol_up_ratio", 1.2))
        min_confirm = int(self.cfg.get("min_confirm_bars", 1))
        cooldown_bars = int(self.cfg.get("cooldown_bars", 2))

        kdj_period = int(self.cfg.get("kdj_period", 9))
        kdj_smooth_k = int(self.cfg.get("kdj_smooth_k", 3))
        kdj_smooth_d = int(self.cfg.get("kdj_smooth_d", 3))
        kdj_oversold = float(self.cfg.get("kdj_oversold", 20.0))
        kdj_overbought = float(self.cfg.get("kdj_overbought", 80.0))

        macd_fast = int(self.cfg.get("macd_fast", 12))
        macd_slow = int(self.cfg.get("macd_slow", 26))
        macd_signal = int(self.cfg.get("macd_signal", 9))
        macd_expand_min_bars = int(self.cfg.get("macd_expand_min_bars", 1))  # 柱状图连续放大/加深根数

        # === EOD（强制启用 & 必清仓） ===
        eod_time_str = self.cfg.get("eod_time", "15:57")  # 美东
        eod_lock_minutes = int(self.cfg.get("eod_lock_minutes", 5))
        eod_cooldown_after_flatten = int(self.cfg.get("eod_cooldown_after_flatten", 3))

        try:
            hh, mm = map(int, eod_time_str.split(":"))
            eod_ts = bt.replace(hour=hh, minute=mm, second=0, microsecond=0)
            lock_start = eod_ts - pd.Timedelta(minutes=eod_lock_minutes)
            in_lock = (bt >= lock_start) and (bt < eod_ts)   # 锁单窗口：禁止开新仓
            reached_eod = (bt >= eod_ts)                     # 到点或已过点：必清仓
        except Exception:
            in_lock = False
            reached_eod = False

        # === 读取指标（序列 -> 当前/上一根）===
        dif_now, dif_prev = self._last2(ind, f"macd_{macd_fast}_{macd_slow}")
        dea_now, dea_prev = self._last2(ind, f"macd_signal_{macd_signal}")
        hist_now, hist_prev = self._last2(ind, "macd_hist")

        k_key = f"kdj_k_{kdj_period}_{kdj_smooth_k}_{kdj_smooth_d}"
        d_key = f"kdj_d_{kdj_period}_{kdj_smooth_k}_{kdj_smooth_d}"
        k_now, k_prev = self._last2(ind, k_key)
        d_now, d_prev = self._last2(ind, d_key)

        rsi6_now, rsi6_prev = self._last2(ind, "rsi6")
        rsi12_now, rsi12_prev = self._last2(ind, "rsi12")
        rsi24_now, rsi24_prev = self._last2(ind, "rsi24")

        close_now, close_prev = self._last2(ind, "close")
        volume_now, volume_prev = self._last2(ind, "volume")

        # === MACD 柱状图连续放大/加深 ===
        hist_tail_len = max(macd_expand_min_bars + 1, 2)
        hist_tail = self._tail(ind, "macd_hist", hist_tail_len)
        macd_hist_up = (
            hist_now is not None and hist_prev is not None and hist_now > hist_prev
        ) if macd_expand_min_bars <= 1 else self._increasing(hist_tail)
        macd_hist_dn = (
            hist_now is not None and hist_prev is not None and hist_now < hist_prev
        ) if macd_expand_min_bars <= 1 else self._decreasing(hist_tail)

        # === 四指标逻辑 ===
        macd_long = (
            self._all_not_none(dif_now, dea_now, hist_now, dif_prev, dea_prev, hist_prev) and
            dif_prev <= dea_prev and dif_now > dea_now and  # 注意：不同时间点，不可链式比较
            dif_now > 0 and dea_now > 0 and
            macd_hist_up and hist_now > 0
        )
        macd_short = (
            self._all_not_none(dif_now, dea_now, hist_now, dif_prev, dea_prev, hist_prev) and
            dif_prev >= dea_prev and dif_now < dea_now and
            dif_now < 0 and dea_now < 0 and
            macd_hist_dn and hist_now < 0
        )

        kdj_long = (
            self._all_not_none(k_prev, d_prev, k_now, d_now) and
            k_prev <= d_prev and k_now > d_now and
            k_prev < kdj_oversold and d_prev < kdj_oversold
        )
        kdj_short = (
            self._all_not_none(k_prev, d_prev, k_now, d_now) and
            k_prev >= d_prev and k_now < d_now and
            k_prev > kdj_overbought and d_prev > kdj_overbought
        )

        vol_long = (
            self._all_not_none(volume_now, volume_prev, close_now, close_prev) and
            volume_now > volume_prev * vol_up_ratio and
            close_now > close_prev
        )
        vol_short = (
            self._all_not_none(volume_now, volume_prev, close_now, close_prev) and
            volume_now > volume_prev * vol_up_ratio and
            close_now < close_prev
        )

        rsi_long = (
            self._all_not_none(rsi24_prev, rsi24_now, rsi6_prev, rsi6_now, rsi12_prev, rsi12_now) and
            rsi24_prev <= 50 < rsi24_now and
            rsi6_prev <= rsi12_prev and rsi6_now > rsi12_now
        )
        rsi_short = (
            self._all_not_none(rsi24_prev, rsi24_now, rsi6_prev, rsi6_now, rsi12_prev, rsi12_now) and
            rsi24_prev >= 50 > rsi24_now and
            rsi6_prev >= rsi12_prev and rsi6_now < rsi12_now
        )

        # print(macd_long, kdj_long, vol_long, rsi_long)
        # print(macd_short, kdj_short, vol_short, rsi_short)

        # long_ok = macd_long and kdj_long and vol_long and rsi_long
        # short_ok = macd_short and kdj_short and vol_short and rsi_short

        long_ok = macd_long and vol_long
        short_ok = macd_short and vol_short

        # === 冷却/确认 ===
        if st["cooldown"] > 0:
            st["cooldown"] -= 1

        # 锁单窗口内禁止“开新仓”确认累加（平仓确认不受限）
        if long_ok and st["cooldown"] == 0 and not in_lock:
            st["confirm_buy"] += 1
        else:
            st["confirm_buy"] = 0

        if short_ok and st["cooldown"] == 0:
            st["confirm_sell"] += 1
        else:
            st["confirm_sell"] = 0

        # === 持仓 ===
        pos = positions.get(symbol)
        long_qty = getattr(pos, "quantity", 0) if pos else 0

        # === 维护历史 ===
        self.update_history(bar)

        # === 到点平仓（最高优先级，必执行） ===
        if reached_eod:
            st["confirm_buy"] = 0
            st["confirm_sell"] = 0
            st["cooldown"] = max(st["cooldown"], eod_cooldown_after_flatten)
            if long_qty > 0:
                return OrderDecision(symbol=symbol, action="SELL", quantity=int(long_qty),
                                     reason=f"EOD flatten @ {eod_time_str}")
            # 无仓也进入冷却，防止误开仓
            return OrderDecision(symbol=symbol, action="HOLD", quantity=0,
                                 reason=f"EOD lock after {eod_time_str}")

        # === 常规信号 ===
        base_size = int(self.base_size)
        if st["confirm_buy"] >= min_confirm and st["cooldown"] == 0 and not in_lock:
            qty = self._buy_quantity(symbol, long_qty)
            if qty > 0:
                st["cooldown"] = cooldown_bars
                st["confirm_buy"] = 0
                st["confirm_sell"] = 0
                return OrderDecision(symbol=symbol, action="BUY", quantity=qty, reason="四指标共振 BUY")
            else:
                return OrderDecision(symbol=symbol, action="HOLD", quantity=0, reason="already_have_long_no_add")

        if st["confirm_sell"] >= min_confirm and st["cooldown"] == 0:
            if long_qty > 0:
                qty = min(base_size, int(long_qty))
                st["cooldown"] = cooldown_bars
                st["confirm_buy"] = 0
                st["confirm_sell"] = 0
                return OrderDecision(symbol=symbol, action="SELL", quantity=qty, reason="四指标共振 SELL")
            else:
                return OrderDecision(symbol=symbol, action="HOLD", quantity=0, reason="no_long_position_to_sell")

        if in_lock:
            return OrderDecision(symbol=symbol, action="HOLD", quantity=0,
                                 reason=f"EOD lock window ({eod_lock_minutes}m)")

        return OrderDecision(
            symbol=symbol, action="HOLD", quantity=0,
            reason=f"waiting (buy_c={st['confirm_buy']}, sell_c={st['confirm_sell']}, cd={st['cooldown']})"
        )

    # =========================
    # VWAP + RSI(5)
    # =========================
    def decide_vwap_rsi(self, bar: Bar, positions: Dict[str, Position],
               indicators: Optional[Dict[str, list]] = None) -> OrderDecision:
        """
        返回：
            OrderDecision(symbol, action in ["BUY","SELL","HOLD"], quantity, reason)
        """
        symbol = bar.symbol
        bt = bar.time
        ind = indicators or {}
        st = self._get_state(symbol)

        # === 参数 ===
        # 入场/出场参数
        rsi_floor = float(self.cfg.get("rsi_entry_floor", 30.0))   # 曾经跌破
        rsi_cross = float(self.cfg.get("rsi_entry_cross", 40.0))   # 本根上穿
        rsi_exit  = float(self.cfg.get("rsi_exit", 70.0))          # 超买退出

        stop_vwap_pct = float(self.cfg.get("stop_vwap_pct", 0.005))  # VWAP 下0.5%
        rr = float(self.cfg.get("rr", 2.0))                           # 2R 止盈

        # 交易节奏参数
        min_confirm = int(self.cfg.get("min_confirm_bars", 1))
        cooldown_bars = int(self.cfg.get("cooldown_bars", 2))

        # EOD（强制启用）
        eod_time_str = self.cfg.get("eod_time", "15:57")  # 美东
        eod_lock_minutes = int(self.cfg.get("eod_lock_minutes", 5))
        eod_cooldown_after_flatten = int(self.cfg.get("eod_cooldown_after_flatten", 3))

        # === 读取指标 ===
        rsi5_now, rsi5_prev = self._last2(ind, "rsi5")
        close_now, close_prev = self._last2(ind, "close")
        yday_vwap_now, _ = self._last2(ind, "yday_vwap")  # 昨日整日VWAP（当日内常数）
        day_vwap_now, day_vwap_prev = self._last2(ind, "day_vwap")  # 仍用于止损

        # === EOD 锁单/清仓窗口 ===
        try:
            hh, mm = map(int, eod_time_str.split(":"))
            eod_ts = bt.replace(hour=hh, minute=mm, second=0, microsecond=0)
            lock_start = eod_ts - pd.Timedelta(minutes=eod_lock_minutes)
            in_lock = (bt >= lock_start) and (bt < eod_ts)   # 锁单窗口：禁止开新仓
            reached_eod = (bt >= eod_ts)                     # 到点：必清仓
        except Exception:
            in_lock = False
            reached_eod = False

        # === 持仓 ===
        pos = positions.get(symbol)
        long_qty = getattr(pos, "quantity", 0) if pos else 0

        # === 计算入场信号（本根判断） ===
        # 1) RSI(5)：先曾 <30（上下文），本根上穿40
        if rsi5_now is not None and rsi5_now < rsi_floor:
            st["seen_rsi_floor"] = True

        entry_cross_rsi = (
            self._all_not_none(rsi5_prev, rsi5_now) and
            rsi5_prev < rsi_cross <= rsi5_now
        )
        # 2) 方向过滤：当日价高于“昨日VWAP”
        price_above_yday_vwap = (
                self._all_not_none(close_now, yday_vwap_now) and
                close_now > yday_vwap_now
        )

        # 3) 反转确认：当日 价/VWAP 金叉
        entry_cross_vwap = (
                self._all_not_none(close_prev, close_now, day_vwap_prev, day_vwap_now) and
                (close_prev <= day_vwap_prev) and (close_now > day_vwap_now)
        )

        long_ok = st["seen_rsi_floor"] and entry_cross_rsi and entry_cross_vwap

        # === 冷却衰减 ===
        if st["cooldown"] > 0:
            st["cooldown"] -= 1

        # === 锁单窗口内不累加买入确认 ===
        if long_ok and st["cooldown"] == 0 and not in_lock:
            st["confirm_buy"] += 1
        else:
            st["confirm_buy"] = 0

        # === 维护历史缓冲 ===
        self.update_history(bar)

        # === 到点平仓（最高优先级） ===
        if reached_eod:
            st["confirm_buy"] = 0
            st["cooldown"] = max(st["cooldown"], eod_cooldown_after_flatten)
            if long_qty > 0:
                # EOD 强平
                # 重置入场上下文：允许次日重新观察“曾经<30”
                st["seen_rsi_floor"] = False
                st["entry_price"] = None
                st["risk_R"] = None
                return OrderDecision(symbol=symbol, action="SELL", quantity=int(long_qty),
                                     reason=f"EOD flatten @ {eod_time_str}")
            return OrderDecision(symbol=symbol, action="HOLD", quantity=0,
                                 reason=f"EOD lock after {eod_time_str}")

        # === 出场检查（有仓才检查） ===
        if long_qty > 0 and self._all_not_none(close_now, day_vwap_now):
            # 动态止损：VWAP 下方百分比（默认 0.5%）
            stop = day_vwap_now * (1 - stop_vwap_pct)

            # 入场 R（兜底：如缺失，用当前价-止损代替）
            R = st["risk_R"]
            if R is None or not np.isfinite(R):
                entry = st["entry_price"] if st["entry_price"] is not None else close_now
                R = max(entry - stop, 0.01)

            # 止盈：2~3R（由 cfg['rr'] 控制，默认 2.0；需要 3R 就在 yaml 里设 rr: 3.0）
            take = (st["entry_price"] or close_now) + rr * R

            # 指标出场：RSI ≥ 70
            rsi_exit_hit = (rsi5_now is not None and rsi5_now >= rsi_exit)
            # 价位出场
            hit_stop = (close_now <= stop)
            hit_take = (close_now >= take)

            if rsi_exit_hit or hit_stop or hit_take:
                st["seen_rsi_floor"] = False
                st["entry_price"] = None
                st["risk_R"] = None
                st["cooldown"] = cooldown_bars
                return OrderDecision(
                    symbol=symbol, action="SELL", quantity=int(long_qty),
                    reason=("rsi_exit" if rsi_exit_hit else ("take_profit" if hit_take else "stop_loss"))
                )

        # === 入场执行 ===
        if st["confirm_buy"] >= min_confirm and st["cooldown"] == 0 and not in_lock:
            qty = self._buy_quantity(symbol, long_qty)
            if qty > 0 and self._all_not_none(close_now, day_vwap_now):
                entry = close_now
                stop = day_vwap_now * (1 - stop_vwap_pct)
                R = max(entry - stop, 0.01)
                st["entry_price"] = entry
                st["risk_R"] = R
                st["seen_rsi_floor"] = False  # 入场后重置，避免连续触发
                st["cooldown"] = cooldown_bars
                st["confirm_buy"] = 0
                return OrderDecision(
                    symbol=symbol, action="BUY", quantity=int(qty),
                    reason="RSI反弹 + 价>昨日VWAP + 当日VWAP金叉"
                )
            else:
                st["confirm_buy"] = 0
                return OrderDecision(symbol=symbol, action="HOLD", quantity=0,
                                     reason="already_have_long_or_invalid")

        # === 锁单提示 ===
        if in_lock:
            return OrderDecision(symbol=symbol, action="HOLD", quantity=0,
                                 reason=f"EOD lock window ({eod_lock_minutes}m)")

        # 空仓且无信号
        return OrderDecision(
            symbol=symbol, action="HOLD", quantity=0,
            reason=f"waiting (buy_c={st['confirm_buy']}, cd={st['cooldown']})"
        )

# =========================
    # test
    # =========================
    def decide_test(self, bar: Bar, positions: Dict[str, Position],
               indicators: Optional[Dict[str, list]] = None) -> OrderDecision:
        """
        四指标共振（基于序列指标、无 _seq 键）：
          - MACD：本根金叉/死叉 + 0轴过滤 + 柱状图连续放大/加深(可设N根)
          - KDJ：来自极值区的金/死叉（上一根在<20或>80，本根发生交叉）
          - VOL：放量 + 价格同向
          - RSI：RSI6跨越50 + RSI6/RSI12交叉
        触发：连续满足 min_confirm_bars 根；成交后 cooldown_bars 冷却。
        收盘：强制清仓 + 冷却。
        """
        symbol = bar.symbol
        bt = bar.time
        ind = indicators or {}
        st = self._get_state(symbol)

        # === 参数 ===

        # 入场/出场参数
        rsi_floor = float(self.cfg.get("rsi_entry_floor", 30.0))   # 曾经跌破
        rsi_cross = float(self.cfg.get("rsi_entry_cross", 40.0))   # 本根上穿
        rsi_exit  = float(self.cfg.get("rsi_exit", 70.0))          # 超买退出

        vol_up_ratio = float(self.cfg.get("vol_up_ratio", 1.2))
        min_confirm = int(self.cfg.get("min_confirm_bars", 1))
        cooldown_bars = int(self.cfg.get("cooldown_bars", 2))

        kdj_period = int(self.cfg.get("kdj_period", 9))
        kdj_smooth_k = int(self.cfg.get("kdj_smooth_k", 3))
        kdj_smooth_d = int(self.cfg.get("kdj_smooth_d", 3))
        kdj_oversold = float(self.cfg.get("kdj_oversold", 20.0))
        kdj_overbought = float(self.cfg.get("kdj_overbought", 80.0))

        macd_fast = int(self.cfg.get("macd_fast", 12))
        macd_slow = int(self.cfg.get("macd_slow", 26))
        macd_signal = int(self.cfg.get("macd_signal", 9))
        macd_expand_min_bars = int(self.cfg.get("macd_expand_min_bars", 1))  # 柱状图连续放大/加深根数

        # === EOD（强制启用 & 必清仓） ===
        eod_time_str = self.cfg.get("eod_time", "15:57")  # 美东
        eod_lock_minutes = int(self.cfg.get("eod_lock_minutes", 5))
        eod_cooldown_after_flatten = int(self.cfg.get("eod_cooldown_after_flatten", 3))

        try:
            hh, mm = map(int, eod_time_str.split(":"))
            eod_ts = bt.replace(hour=hh, minute=mm, second=0, microsecond=0)
            lock_start = eod_ts - pd.Timedelta(minutes=eod_lock_minutes)
            in_lock = (bt >= lock_start) and (bt < eod_ts)   # 锁单窗口：禁止开新仓
            reached_eod = (bt >= eod_ts)                     # 到点或已过点：必清仓
        except Exception:
            in_lock = False
            reached_eod = False

        # === 读取指标（序列 -> 当前/上一根）===
        dif_now, dif_prev = self._last2(ind, f"macd_{macd_fast}_{macd_slow}")
        dea_now, dea_prev = self._last2(ind, f"macd_signal_{macd_signal}")
        hist_now, hist_prev = self._last2(ind, "macd_hist")

        diff_key = f"macd_{macd_fast}_{macd_slow}"
        diff_tail_len = int(self.cfg.get("diff_extrema_tail", 20))  # 你也可以设成 4~10
        diff_tail_len = max(diff_tail_len, 4)
        diff_tail = self._tail(ind, diff_key, diff_tail_len)
        diff_local_top = is_diff_local_max_confirmed(diff_tail)
        diff_local_bottom = is_diff_local_min_confirmed(diff_tail)

        k_key = f"kdj_k_{kdj_period}_{kdj_smooth_k}_{kdj_smooth_d}"
        d_key = f"kdj_d_{kdj_period}_{kdj_smooth_k}_{kdj_smooth_d}"
        k_now, k_prev = self._last2(ind, k_key)
        d_now, d_prev = self._last2(ind, d_key)

        rsi6_now, rsi6_prev = self._last2(ind, "rsi6")
        rsi12_now, rsi12_prev = self._last2(ind, "rsi12")
        rsi24_now, rsi24_prev = self._last2(ind, "rsi24")

        close_now, close_prev = self._last2(ind, "close")
        volume_now, volume_prev = self._last2(ind, "volume")

        # === MACD 柱状图连续放大/加深 ===
        hist_tail_len = max(macd_expand_min_bars + 1, 2)
        hist_tail = self._tail(ind, "macd_hist", hist_tail_len)

        macd_hist_up = (
            hist_now is not None and hist_prev is not None and hist_now > hist_prev
        ) if macd_expand_min_bars <= 1 else self._increasing(hist_tail)
        macd_hist_dn = (
            hist_now is not None and hist_prev is not None and hist_now < hist_prev
        ) if macd_expand_min_bars <= 1 else self._decreasing(hist_tail)

        if rsi6_now is not None and rsi6_now < rsi_floor:
            st["seen_rsi_floor"] = True
        if rsi6_now is not None and rsi6_now > rsi_exit:
            st["seen_rsi_ceiling"] = True
        # if rsi6_now is not None and rsi6_now > 50 and st["seen_rsi_floor"]:
        #     st["seen_rsi_floor"] = False

        direct_rsi6 = False
        if rsi6_now is not None and rsi6_now < 30 and (bt.hour ==3 and 30<=bt.minute <35):
            direct_rsi6 = True

        # === 四指标逻辑 ===
        macd_long = (
            self._all_not_none(dif_now, dea_now, hist_now, dif_prev, dea_prev, hist_prev) and
            dif_prev <= dea_prev and dif_now > dea_now
        )
        macd_short = (
            self._all_not_none(dif_now, dea_now, hist_now, dif_prev, dea_prev, hist_prev) and
            dif_prev >= dea_prev and dif_now < dea_now
        )

        kdj_long = (
            self._all_not_none(k_prev, d_prev, k_now, d_now) and
            k_prev <= d_prev and k_now > d_now and
            k_prev < kdj_oversold and d_prev < kdj_oversold
        )
        kdj_short = (
            self._all_not_none(k_prev, d_prev, k_now, d_now) and
            k_prev >= d_prev and k_now < d_now and
            k_prev > kdj_overbought and d_prev > kdj_overbought
        )

        vol_long = (
            self._all_not_none(volume_now, volume_prev, close_now, close_prev) and
            volume_now > volume_prev * vol_up_ratio and
            close_now > close_prev
        )
        vol_short = (
            self._all_not_none(volume_now, volume_prev, close_now, close_prev) and
            volume_now > volume_prev * vol_up_ratio and
            close_now < close_prev
        )

        rsi_long = (
            self._all_not_none(rsi24_prev, rsi24_now, rsi6_prev, rsi6_now, rsi12_prev, rsi12_now) and
            rsi24_prev <= 50 < rsi24_now and
            rsi6_prev <= rsi12_prev and rsi6_now > rsi12_now
        )
        rsi_short = (
            self._all_not_none(rsi24_prev, rsi24_now, rsi6_prev, rsi6_now, rsi12_prev, rsi12_now) and
            rsi24_prev >= 50 > rsi24_now and
            rsi6_prev >= rsi12_prev and rsi6_now < rsi12_now
        )
        # print(macd_long, kdj_long, vol_long, rsi_long)
        # print(macd_short, kdj_short, vol_short, rsi_short)

        # long_ok = macd_long and kdj_long and vol_long and rsi_long
        # short_ok = macd_short and kdj_short and vol_short and rsi_short

        long_ok = diff_local_bottom
        short_ok = diff_local_top

        # === 冷却/确认 ===
        if st["cooldown"] > 0:
            st["cooldown"] -= 1

        # 锁单窗口内禁止“开新仓”确认累加（平仓确认不受限）
        if long_ok and st["cooldown"] == 0 and not in_lock:
            st["confirm_buy"] += 1
        else:
            st["confirm_buy"] = 0

        if short_ok and st["cooldown"] == 0:
            st["confirm_sell"] += 1
        else:
            st["confirm_sell"] = 0

        # === 持仓 ===
        pos = positions.get(symbol)
        long_qty = getattr(pos, "quantity", 0) if pos else 0

        # === 维护历史 ===
        self.update_history(bar)

        # === 到点平仓（最高优先级，必执行） ===
        if reached_eod:
            st["confirm_buy"] = 0
            st["confirm_sell"] = 0
            st["seen_rsi_floor"] = False
            st["seen_rsi_ceiling"] = False
            st["cooldown"] = max(st["cooldown"], eod_cooldown_after_flatten)
            if long_qty > 0:
                return OrderDecision(symbol=symbol, action="SELL", quantity=int(long_qty),
                                     reason=f"EOD flatten @ {eod_time_str}")
            # 无仓也进入冷却，防止误开仓
            return OrderDecision(symbol=symbol, action="HOLD", quantity=0,
                                 reason=f"EOD lock after {eod_time_str}")

        # === 常规信号 ===
        base_size = int(self.base_size)
        if st["confirm_buy"] >= min_confirm and st["cooldown"] == 0 and not in_lock:
            qty = self._buy_quantity(symbol, long_qty)
            if qty > 0:
                st["cooldown"] = cooldown_bars
                st["seen_rsi_floor"] = False
                st["seen_rsi_ceiling"] = False
                st["confirm_buy"] = 0
                st["confirm_sell"] = 0
                return OrderDecision(symbol=symbol, action="BUY", quantity=qty, reason="四指标共振 BUY")
            else:
                return OrderDecision(symbol=symbol, action="HOLD", quantity=0, reason="already_have_long_no_add")

        if st["confirm_sell"] >= min_confirm and st["cooldown"] == 0:
            if long_qty > 0:
                qty = min(base_size, int(long_qty))
                st["seen_rsi_floor"] = False
                st["seen_rsi_ceiling"] = False
                st["cooldown"] = cooldown_bars
                st["confirm_buy"] = 0
                st["confirm_sell"] = 0
                return OrderDecision(symbol=symbol, action="SELL", quantity=qty, reason="四指标共振 SELL")
            else:
                return OrderDecision(symbol=symbol, action="HOLD", quantity=0, reason="no_long_position_to_sell")

        if in_lock:
            return OrderDecision(symbol=symbol, action="HOLD", quantity=0,
                                 reason=f"EOD lock window ({eod_lock_minutes}m)")

        return OrderDecision(
            symbol=symbol, action="HOLD", quantity=0,
            reason=f"waiting (buy_c={st['confirm_buy']}, sell_c={st['confirm_sell']}, cd={st['cooldown']})"
        )
