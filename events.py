from dataclasses import dataclass
from typing import Optional, Literal
from datetime import datetime


@dataclass
class Bar:
    symbol: str
    time: datetime
    open: float
    high: float
    low: float
    close: float
    average: float
    volume: float
    interval: Literal["1min", "sec", "5sec"] = "1min"

@dataclass
class RiskAssessment:
    symbol: str
    time: datetime
    risk_score: float
    should_liquidate: bool
    reason: str = ""

@dataclass
class OrderDecision:
    symbol: str
    action: Literal["BUY","SELL","HOLD"]
    quantity: int
    reason: str = ""