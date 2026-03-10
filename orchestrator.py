
from __future__ import annotations
from typing import List, Dict
from ib_insync import IB
import yaml, logging, os, sys
import pandas as pd
from datetime import datetime

from core.data_provider_ibkr import IBDataProvider
from core.broker_ibkr import IBBroker
from core.position_manager import PositionManager
from core.risk import RiskManager, Position
from core.strategy import DecisionEngine
from core.events import Bar
from core.transport import Publisher
from core.indicators import compute_indicators


class ColoredFormatter(logging.Formatter):
    COLORS = {logging.DEBUG:"\033[37m", logging.INFO:"\033[36m", logging.WARNING:"\033[33m", logging.ERROR:"\033[31m", logging.CRITICAL:"\033[41m"}
    RESET = "\033[0m"

    def __init__(self, fmt, use_color=True):
        super().__init__(fmt)
        self.use_color = use_color

    def format(self, record):
        msg = super().format(record)
        if self.use_color:
            color = self.COLORS.get(record.levelno, "")
            if color: msg = f"{color}{msg}{self.RESET}"
        return msg


class Orchestrator:
    def _setup_logging(self, log_cfg: dict):
        level_name = str(log_cfg.get('level', 'INFO')).upper()
        level = getattr(logging, level_name, logging.INFO)
        fmt = '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
        handlers = []
        use_color = bool(log_cfg.get('color', True))
        if log_cfg.get('to_console', True):
            ch = logging.StreamHandler(sys.stdout)
            ch.setFormatter(ColoredFormatter(fmt, use_color=use_color))
            handlers.append(ch)
        if log_cfg.get('to_file', True):
            os.makedirs(os.path.dirname(log_cfg.get('file_path', 'logs/trader.log')), exist_ok=True)
            fh = logging.FileHandler(log_cfg.get('file_path', 'logs/trader.log'), encoding='utf-8')
            fh.setFormatter(logging.Formatter(fmt))
            handlers.append(fh)
        logging.basicConfig(level=level, handlers=handlers)

    def __init__(self, config_path: str):
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        self.ib = IB()
        self.host = cfg['broker']['host']
        self.port = cfg['broker']['port']
        self.client_id = cfg['broker']['client_id']
        self.account = cfg['broker'].get('account') or None
        self.timeout = cfg['broker'].get('connect_timeout_sec', 10)
        self.ib.connect(self.host, self.port, clientId=self.client_id, timeout=self.timeout)

        log_cfg = cfg.get('logging', {})
        self._setup_logging(log_cfg)
        self.logger = logging.getLogger('orchestrator')
        self.logger.info('Connecting to IBKR at %s:%s (clientId=%s)', self.host, self.port, self.client_id)

        # 规范化并生成白名单
        self.symbols: list[str] = [str(s).strip().upper() for s in cfg['symbols']]
        self.broker = IBBroker(self.ib, account=self.account, allow_symbols=self.symbols, logger=self.logger)
        self.pos_mgr = PositionManager()
        self.risk_mgr = RiskManager(max_drawdown_pct=cfg['risk']['max_drawdown_pct'], hard_stop_price=cfg['risk'].get('hard_stop_price', 0.0))
        self.strategy_cfg = cfg.get('strategy', {})
        self.strategy = DecisionEngine(base_size=self.strategy_cfg.get('base_size', 10), cfg=self.strategy_cfg)
        self.publisher = Publisher(endpoint=cfg['transport']['endpoint'], enabled=cfg['transport']['enable_publisher'], to_stdout=cfg['transport'].get('to_stdout', True))

        data_cfg = cfg['data']
        self.data = IBDataProvider(self.ib, bar_size=data_cfg['bar_size'], duration=data_cfg['duration'], what_to_show=data_cfg['what_to_show'], use_rth=data_cfg['use_rth'])
        self.symbols: List[str] = cfg['symbols']

        self.order_cfg = cfg.get('order', {"mode": "market",
                                           "market": {"tif": "DAY"},
                                           "bracket": {"take_profit_pct": 0.01, "stop_loss_pct": 0.005, "tif": "DAY"},
                                           "limit_bracket": {"entry_limit_pct": -0.001, "take_profit_pct": 0.01, "stop_loss_pct": 0.005, "tif_entry": "DAY", "tif_exit": "DAY"}})

        self.refresh_positions()
        self._bar_count = 0
        self.indicators_map: Dict[str, dict] = {}
        self._register_passive_sync_listeners()

    def _get_order_config(self):
        return self.order_cfg

    def _register_passive_sync_listeners(self):
        """注册IBKR账户、订单、持仓等被动同步事件的回调。"""
        self.ib.execDetailsEvent += self._on_exec_details
        self.ib.orderStatusEvent += self._on_order_status
        self.ib.positionEvent += self._on_position
        import logging
        logging.getLogger("ib_insync.wrapper").setLevel(logging.DEBUG)
        try:
            self.ib.reqPositions()
        except Exception as e:
            self.logger.warning("reqPositions failed: %s", e)

    def _on_exec_details(self, trade, fill):
        try:
            symbol = getattr(fill.contract, "symbol", None) or getattr(fill.contract, "localSymbol", "")
            side = getattr(fill.execution, "side", "").upper()
            shares = int(getattr(fill.execution, "shares", 0))
            price = float(getattr(fill.execution, "price", 0.0))
            qty = shares if side == "BOT" else -shares
            self.pos_mgr.apply_fill(symbol, qty, price)
            self.publisher.publish_event("fill", {"symbol": symbol, "qty": qty, "price": price, "side": side})
            self.logger.info("[FILL] %s %s %+d @ %.2f", symbol, side, qty, price)
        except Exception as e:
            self.logger.error("on_exec_details error: %s", e)

    def _on_order_status(self, trade):
        try:
            contract = getattr(trade, "contract", None)
            symbol = getattr(contract, "symbol", "") if contract else ""
            os = trade.orderStatus
            self.publisher.publish_event("order_status", {"symbol": symbol, "status": os.status, "filled": os.filled, "remaining": os.remaining})
            self.logger.info("[ORDER_STATUS] %s %s filled=%s remaining=%s", symbol, os.status, os.filled, os.remaining)
        except Exception as e:
            self.logger.error("on_order_status error: %s", e)

    def _on_position(self, *args):
        try:
            if len(args) == 1:
                p = args[0]
                contract = getattr(p, "contract", None)
                position = getattr(p, "position", 0)
                avgCost = getattr(p, "avgCost", 0.0)
            elif len(args) >= 4:
                _, contract, position, avgCost = args[:4]
            else:
                self.logger.warning("positionEvent unexpected args: %r", args)
                return

            symbol = (getattr(contract, "symbol", None) or getattr(contract, "localSymbol", "") or "").strip().upper()

            # >>> 过滤规则开始 <<<
            if symbol not in self.symbols:
                # # 非白名单：如果是 0 清零，直接丢弃；如果非 0，提示但仍丢弃（避免误纳）
                # if float(position) == 0.0:
                #     self.logger.info("[POSITION] drop non-allowlisted zero-pos: %s", symbol)
                # else:
                #     self.logger.warning("[POSITION] drop non-allowlisted pos: %s qty=%s avg=%s", symbol, position,
                #                         avgCost)
                return
            # >>> 过滤规则结束 <<<

            from core.risk import Position as PosCls
            self.pos_mgr.positions[symbol] = PosCls(symbol=symbol, quantity=int(position),
                                                    avg_cost=float(avgCost or 0.0))

            # 仅对白名单标的发布
            self.publisher.publish_event("position",
                                         {"symbol": symbol, "qty": int(position), "avg_cost": float(avgCost or 0.0)})
            self.logger.info("[POSITION] %s qty=%d avg=%.2f", symbol, int(position), float(avgCost or 0.0))
        except Exception as e:
            self.logger.error("on_position error: %s", e)

    def refresh_positions(self):
        ib_positions = self.ib.positions()
        self.pos_mgr.update_from_ib(ib_positions, allowlist=self.symbols)

    def on_bar(self, bar: Bar):
        # 先把当前 bar 追加到临时 df，用于计算最新指标
        hist = self.strategy.history.get(bar.symbol)
        if hist is not None and not hist.empty:
            df_tmp = hist.copy()
            df_tmp.loc[bar.time] = [bar.open, bar.high, bar.low, bar.close, bar.volume]
        else:
            df_tmp = pd.DataFrame([{"time": bar.time, "open": bar.open, "high": bar.high, "low": bar.low, "close": bar.close, "volume": bar.volume}]).set_index("time")

        ind_now = compute_indicators(
            df_tmp,
            ma_fast=self.strategy_cfg.get('ma_fast', 5),
            ma_slow=self.strategy_cfg.get('ma_slow', 20),
            rsi_fast=self.strategy_cfg.get('rsi_fast', 6),
            rsi_mid=self.strategy_cfg.get('rsi_mid', 12),
            rsi_slow=self.strategy_cfg.get('rsi_slow', 14),
            bb_period=self.strategy_cfg.get('bb_period', 20),
            bb_std=self.strategy_cfg.get('bb_std', 2.0),
            atr_period=self.strategy_cfg.get('atr_period', 14),
            macd_fast=self.strategy_cfg.get('macd_fast', 12),
            macd_slow=self.strategy_cfg.get('macd_slow', 26),
            macd_signal=self.strategy_cfg.get('macd_signal', 9),
            kdj_period=self.strategy_cfg.get('kdj_period', 9),
            kdj_smooth_k=self.strategy_cfg.get('kdj_smooth_k', 3),
            kdj_smooth_d=self.strategy_cfg.get('kdj_smooth_d', 3),
            adx_period=self.strategy_cfg.get('adx_period', 14),
        )
        self.indicators_map[bar.symbol] = ind_now

        # 打印 bar
        self.logger.info("[BAR] %s %s %.2f/%.2f/%.2f/%.2f v=%s", bar.time, bar.symbol, bar.open, bar.high, bar.low, bar.close, int(bar.volume))

        # 风控
        risk = self.risk_mgr.assess(bar, self.pos_mgr.positions)
        self.publisher.publish_event("risk", {"symbol": risk.symbol, "time": str(risk.time), "risk_score": risk.risk_score, "should_liquidate": risk.should_liquidate, "reason": risk.reason})
        self.logger.info("[RISK] %s score=%.3f liq=%s reason=%s", bar.symbol, risk.risk_score, risk.should_liquidate, risk.reason)

        if risk.should_liquidate:
            pos = self.pos_mgr.positions.get(bar.symbol)
            if pos and pos.quantity != 0:
                side = 'SELL' if pos.quantity > 0 else 'BUY'
                _ = self.broker.place_market_order(bar.symbol, side=side, qty=abs(pos.quantity))
                self.publisher.publish_event("order", {"symbol": bar.symbol, "action": side, "qty": abs(pos.quantity), "reason": f"risk_liquidation:{risk.reason}"})
                try:
                    self.refresh_positions()
                except Exception:
                    pass
                return

        # 决策（传入最新指标）
        decision = self.strategy.decide(bar, self.pos_mgr.positions, indicators=ind_now)
        self.publisher.publish_event("decision", {"symbol": decision.symbol, "action": decision.action, "quantity": decision.quantity, "reason": decision.reason})
        self.logger.info("[DECISION] %s %s x%d (%s)", decision.symbol, decision.action, decision.quantity, decision.reason)

        if decision.action in ("BUY", "SELL") and decision.quantity > 0:
            oc = self._get_order_config()
            _ = self.broker.place_order_with_mode(symbol=bar.symbol, side=decision.action, qty=decision.quantity, ref_price=bar.close,
                                                  mode=oc["mode"], tif_market=oc["market"]["tif"],
                                                  tp_pct=oc["bracket"]["take_profit_pct"], sl_pct=oc["bracket"]["stop_loss_pct"], tif_bracket=oc["bracket"]["tif"],
                                                  entry_limit_pct=oc.get("limit_bracket", {}).get("entry_limit_pct", 0.0),
                                                  tif_entry=oc.get("limit_bracket", {}).get("tif_entry", "DAY"),
                                                  tif_exit=oc.get("limit_bracket", {}).get("tif_exit", "DAY"))
            self.publisher.publish_event("order", {"symbol": bar.symbol, "action": decision.action, "qty": decision.quantity, "reason": decision.reason, "order_mode": oc["mode"]})
            self.logger.info("[ORDER] %s %s x%d mode=%s", bar.symbol, decision.action, decision.quantity, oc['mode'])
            try:
                self.refresh_positions()
            except Exception:
                pass

    def run(self):
        for sym in self.symbols:
            df = self.data.get_historical_bars(sym, duration="2 D", bar_size="1 min", use_rth=False)
            if not df.empty:
                self.strategy.bootstrap_history(sym, df)
        self.logger.info('Subscribing 1min bars for symbols: %s', ', '.join(self.symbols))
        self.data.subscribe_1min(self.symbols, self.on_bar)
        self.ib.run()
