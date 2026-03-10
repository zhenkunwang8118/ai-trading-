import pandas as pd
import numpy as np


# ---------- 通用工具 ----------
def _last_n(series: pd.Series | None, n: int) -> list[float | None]:
    """取末尾 n 个（最旧→最新），不足前端补 None；NaN/Inf -> None。"""
    if series is None or not isinstance(series, pd.Series) or series.empty:
        return [None] * n
    values = series.tail(n).tolist()
    if len(values) < n:
        values = [None] * (n - len(values)) + values
    out: list[float | None] = []
    for v in values:
        try:
            fv = float(v)
            out.append(fv if np.isfinite(fv) else None)
        except Exception:
            out.append(None)
    return out


def _ensure_time_index_sorted(df: pd.DataFrame) -> pd.DataFrame:
    """确保以时间为索引并升序排序。"""
    if "time" in df.columns and df.index.name != "time":
        df = df.set_index("time")
    if not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index)
        except Exception:
            pass
    return df.sort_index()


# ---------- 基础/指标函数：返回完整 Series ----------
def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window).mean()


def _vwap(close: pd.Series, volume: pd.Series | None) -> pd.Series:
    if volume is None or volume.empty:
        return pd.Series([np.nan] * len(close), index=close.index)
    cumv = volume.cumsum()
    return (close * volume).cumsum() / (cumv + 1e-12)


def _intraday_vwap(
    close: pd.Series,
    volume: pd.Series | None,
    high: pd.Series | None = None,
    low: pd.Series | None = None,
    use_typical_price: bool = True,
) -> pd.Series:
    """
    日内 VWAP：每个交易日独立计算 ∑(p*v)/∑v
    """
    if volume is None or volume.empty:
        return pd.Series([np.nan] * len(close), index=close.index)

    # 价格：优先用典型价 (H+L+C)/3，否则用收盘价
    if use_typical_price and high is not None and low is not None:
        p = (high + low + close) / 3.0
    else:
        p = close

    day = pd.Index(close.index.date, name="day")

    pv = (p * volume).astype(float)
    v = volume.fillna(0).astype(float)

    cum_pv = pv.groupby(day).cumsum()
    cum_v  = v.groupby(day).cumsum()

    vwap = cum_pv / (cum_v.replace(0, np.nan) + 1e-12)
    vwap.index = close.index
    return vwap


def _yesterday_vwap(close: pd.Series,
                    volume: pd.Series,
                    high: pd.Series | None = None,
                    low: pd.Series | None = None) -> pd.Series:
    """
    生成“昨日整日 VWAP”的逐分钟序列：
    - 对每个交易日D，求出 D 的整日VWAP（= 当日最后一根 intraday_vwap）。
    - 将它 shift(1) 作为“昨日VWAP”，并赋值给 D 当天所有分钟。
    """
    vwap = _intraday_vwap(close, volume, high, low)
    day = pd.Index(close.index.date, name="day")

    # 每日“收盘 VWAP”（即当日最后一根的 intraday_vwap）
    final_by_day = vwap.groupby(day).agg(lambda s: s.iloc[-1])  # index: day

    # 昨日 VWAP（按“日”对齐后，再映射回逐分钟）
    yday_by_day = final_by_day.shift(1)  # 昨天的整日VWAP
    # 映射：为当日内每根bar赋值相同的“昨日VWAP”
    yday_map = yday_by_day.to_dict()
    yday_seq = pd.Series([yday_map.get(d, np.nan) for d in day], index=close.index, name="yday_vwap")
    return yday_seq

def _rsi(close: pd.Series, period: int) -> pd.Series:
    if len(close) < period + 1:
        return pd.Series([np.nan] * len(close), index=close.index)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs = avg_gain / (avg_loss + 1e-12)
    return 100 - 100 / (1 + rs)


def _atr(high: pd.Series | None, low: pd.Series | None, close: pd.Series, period: int) -> pd.Series:
    if high is None or low is None or len(close) < period + 1:
        return pd.Series([np.nan] * len(close), index=close.index)
    pc = close.shift(1)
    tr = pd.concat([high - low, (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/period, min_periods=period, adjust=False).mean()


def _bbands(close: pd.Series, period: int, std: float):
    if len(close) < period:
        nan = pd.Series([np.nan] * len(close), index=close.index)
        return nan, nan, nan
    mid = close.rolling(period).mean()
    dev = close.rolling(period).std(ddof=0)
    up = mid + std * dev
    lo = mid - std * dev
    return mid, up, lo


def _macd(close: pd.Series, fast: int, slow: int, signal: int):
    if len(close) < slow + signal:
        nan = pd.Series([np.nan] * len(close), index=close.index)
        return nan, nan, nan
    ema_fast = _ema(close, fast)
    ema_slow = _ema(close, slow)
    dif = ema_fast - ema_slow
    dea = dif.ewm(span=signal, adjust=False).mean()
    hist = dif - dea
    return dif, dea, hist


def _kdj(high: pd.Series | None, low: pd.Series | None, close: pd.Series,
         period: int, smooth_k: int, smooth_d: int):
    if high is None or low is None or len(close) < period + smooth_k + smooth_d:
        nan = pd.Series([np.nan] * len(close), index=close.index)
        return nan, nan, nan
    low_min  = low.rolling(period, min_periods=period).min()
    high_max = high.rolling(period, min_periods=period).max()
    rsv = (close - low_min) / (high_max - low_min + 1e-12) * 100
    k = rsv.ewm(alpha=1/smooth_k, adjust=False).mean()
    d = k.ewm(alpha=1/smooth_d, adjust=False).mean()
    j = 3 * k - 2 * d
    return k, d, j


def _adx(high: pd.Series | None, low: pd.Series | None, close: pd.Series, period: int):
    if high is None or low is None or len(close) < period + 1:
        nan = pd.Series([np.nan] * len(close), index=close.index)
        return nan, nan, nan
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm  = ((up_move > down_move) & (up_move > 0)).astype(float) * up_move
    minus_dm = ((down_move > up_move) & (down_move > 0)).astype(float) * down_move
    pc = close.shift(1)
    tr = pd.concat([high - low, (high - pc).abs(), (low - pc).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    plus_di  = 100 * (plus_dm.ewm(alpha=1/period, min_periods=period, adjust=False).mean() / (atr + 1e-12))
    minus_di = 100 * (minus_dm.ewm(alpha=1/period, min_periods=period, adjust=False).mean() / (atr + 1e-12))
    dx = 100 * (plus_di - minus_di).abs() / ((plus_di + minus_di) + 1e-12)
    adx = dx.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    return adx, plus_di, minus_di


# ---------- 汇总：只在 return 前做一次截取 ----------
def compute_indicators(
    df: pd.DataFrame, *,
    lookback: int = 2,
    ma_fast: int = 5, ma_slow: int = 20,
    rsi_sfast: int = 5, rsi_fast: int = 6, rsi_mid: int = 12, rsi_slow: int = 24,
    bb_period: int = 20, bb_std: float = 2.0,
    atr_period: int = 14,
    macd_fast: int = 12, macd_slow: int = 26, macd_signal: int = 9,
    kdj_period: int = 9, kdj_smooth_k: int = 3, kdj_smooth_d: int = 3,
    adx_period: int = 14
) -> dict[str, list[float | None]]:
    if df is None or df.empty:
        return {}

    df = _ensure_time_index_sorted(df)

    close  = df["close"].astype(float)
    high   = df["high"].astype(float)   if "high" in df.columns else None
    low    = df["low"].astype(float)    if "low"  in df.columns else None
    volume = df["volume"].astype(float) if "volume" in df.columns else None

    # 1) 计算“完整序列”指标并存入 series_map
    series_map: dict[str, pd.Series] = {}
    series_map[f"ma{ma_fast}"] = _sma(close, ma_fast)
    series_map[f"ma{ma_slow}"] = _sma(close, ma_slow)

    series_map["vwap"] = _vwap(close, volume)
    series_map["day_vwap"] = _intraday_vwap(close, volume, high, low)
    series_map["yday_vwap"] = _yesterday_vwap(close, volume, high, low)

    series_map[f"rsi{rsi_sfast}"] = _rsi(close, rsi_sfast)
    series_map[f"rsi{rsi_fast}"] = _rsi(close, rsi_fast)
    series_map[f"rsi{rsi_mid}"]  = _rsi(close, rsi_mid)
    series_map[f"rsi{rsi_slow}"] = _rsi(close, rsi_slow)

    series_map[f"atr{atr_period}"] = _atr(high, low, close, atr_period)

    bb_mid, bb_up, bb_lo = _bbands(close, bb_period, bb_std)
    series_map[f"bb_mid_{bb_period}_{bb_std}"]   = bb_mid
    series_map[f"bb_upper_{bb_period}_{bb_std}"] = bb_up
    series_map[f"bb_lower_{bb_period}_{bb_std}"] = bb_lo

    macd_dif, macd_dea, macd_hist = _macd(close, macd_fast, macd_slow, macd_signal)
    series_map[f"macd_{macd_fast}_{macd_slow}"] = macd_dif
    series_map[f"macd_signal_{macd_signal}"]    = macd_dea
    series_map["macd_hist"]                     = macd_hist

    k, d, j = _kdj(high, low, close, kdj_period, kdj_smooth_k, kdj_smooth_d)
    kdj_base = f"{kdj_period}_{kdj_smooth_k}_{kdj_smooth_d}"
    series_map[f"kdj_k_{kdj_base}"] = k
    series_map[f"kdj_d_{kdj_base}"] = d
    series_map[f"kdj_j_{kdj_base}"] = j

    adx, plus_di, minus_di = _adx(high, low, close, adx_period)
    series_map[f"adx_{adx_period}"]      = adx
    series_map[f"plus_di_{adx_period}"]  = plus_di
    series_map[f"minus_di_{adx_period}"] = minus_di

    # 基础价量也放进去（保持同样规则）
    series_map["close"]  = close
    series_map["volume"] = volume if volume is not None else pd.Series([np.nan] * len(close), index=close.index)

    # 2) 统一“只在 return 前”做一次截取和转列表
    out: dict[str, list[float | None]] = {}
    for key, ser in series_map.items():
        out[key] = _last_n(ser, lookback)

    return out
