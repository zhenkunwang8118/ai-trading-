#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import json
import argparse
from typing import Optional, List

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# =========================
# Helpers: IO & detection
# =========================
def find_file(indir: str, base_name: str, exts=(".csv", ".xlsx", ".xls")) -> Optional[str]:
    """
    在 indir 下按 base_name.* 和不区分大小写的方式自动匹配文件。
    base_name 可以不含扩展名，比如 'equity_curve' / 'daily_returns'
    """
    # 直接命中（带后缀）
    direct = os.path.join(indir, base_name)
    if os.path.isfile(direct):
        return direct

    # 去掉用户可能传的扩展
    stem = os.path.splitext(base_name)[0].lower()

    candidates = []
    for fn in os.listdir(indir):
        fpath = os.path.join(indir, fn)
        if not os.path.isfile(fpath):
            continue
        name, ext = os.path.splitext(fn)
        if ext.lower() in exts and name.lower() == stem:
            candidates.append(fpath)
    if candidates:
        # 优先 csv
        csvs = [p for p in candidates if p.lower().endswith(".csv")]
        return csvs[0] if csvs else candidates[0]

    # 宽松搜索：前缀/包含匹配
    for fn in os.listdir(indir):
        fpath = os.path.join(indir, fn)
        if not os.path.isfile(fpath):
            continue
        name, ext = os.path.splitext(fn)
        if ext.lower() in exts and (stem in name.lower()):
            return fpath
    return None

def read_table(path: str, sheet: Optional[str] = None) -> pd.DataFrame:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        return pd.read_csv(path)
    elif ext in (".xlsx", ".xls"):
        return pd.read_excel(path, sheet_name=sheet or 0)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

def detect_datetime_col(df: pd.DataFrame, candidates: List[str] = None) -> Optional[str]:
    if candidates is None:
        candidates = ["time", "datetime", "date", "timestamp", "bar_time", "trade_date"]
    lower = {c.lower(): c for c in df.columns}
    for k in candidates:
        if k in lower:
            return lower[k]
    for c in df.columns:
        try:
            parsed = pd.to_datetime(df[c], errors="coerce")
            if parsed.notna().sum() >= max(3, int(len(df)*0.6)):
                return c
        except Exception:
            pass
    return None

def detect_return_col(df: pd.DataFrame) -> Optional[str]:
    candidates = ["return", "ret", "daily_ret", "rtn", "pnl_pct"]
    lower = {c.lower(): c for c in df.columns}
    for k in candidates:
        if k in lower:
            return lower[k]
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]):
            return c
    return None

def ensure_datetime_index(df: pd.DataFrame, dt_col: str) -> pd.DataFrame:
    df = df.copy()
    df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce")
    df = df.dropna(subset=[dt_col]).sort_values(dt_col).set_index(dt_col)
    return df

# =========================
# Metrics
# =========================
def sharpe(returns: pd.Series, periods_per_year=252, rf=0.0) -> float:
    r = pd.to_numeric(returns, errors="coerce").dropna()
    if r.empty:
        return float("nan")
    ex = r - rf / periods_per_year
    mu = ex.mean()
    sd = ex.std(ddof=1)
    if sd == 0 or np.isnan(sd):
        return float("nan")
    return float(np.sqrt(periods_per_year) * mu / sd)

def max_drawdown(equity: pd.Series) -> float:
    eq = pd.to_numeric(equity, errors="coerce").dropna()
    if eq.empty:
        return float("nan")
    rm = eq.cummax()
    dd = eq / rm - 1.0
    return float(dd.min())

# =========================
# Plot helpers
# =========================
def _grid(ax):
    ax.grid(True, linestyle="--", alpha=0.5)

def _pct_fmt():
    return FuncFormatter(lambda y, _: f"{y*100:.1f}%")

def annotate_metrics(ax, equity: pd.Series, daily_ret: pd.Series, rf: float):
    total_ret = np.nan
    if len(equity) > 1:
        total_ret = equity.iloc[-1] / equity.iloc[0] - 1.0
    mdd = max_drawdown(equity)
    shp = sharpe(daily_ret, periods_per_year=252, rf=rf)

    lines = []
    if not np.isnan(total_ret): lines.append(f"Total Return: {total_ret:.2%}")
    if not np.isnan(shp):       lines.append(f"Sharpe (ann 252): {shp:.2f}")
    if not np.isnan(mdd):       lines.append(f"Max DD: {mdd:.2%}")
    note = " | ".join(lines) if lines else ""

    if note:
        ax.text(0.0, -0.18, note, transform=ax.transAxes,
                fontsize=10, va="top")

# =========================
# Main plotting
# =========================
def plot_equity(equity: pd.Series, out: str, daily_ret: pd.Series, rf: float):
    fig = plt.figure(figsize=(9, 4))
    ax = fig.gca()
    ax.plot(equity.index, equity.values)
    ax.set_title("Equity Curve")
    ax.set_xlabel("Date")
    ax.set_ylabel("Equity / Net Value")
    _grid(ax)
    annotate_metrics(ax, equity, daily_ret, rf)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)

def plot_daily_returns(ret: pd.Series, out: str, equity_for_metrics: pd.Series, rf: float):
    fig = plt.figure(figsize=(9, 4))
    ax = fig.gca()
    ax.plot(ret.index, ret.values)
    ax.set_title("Daily Returns")
    ax.set_xlabel("Date")
    ax.set_ylabel("Return")
    ax.yaxis.set_major_formatter(_pct_fmt())
    _grid(ax)
    annotate_metrics(ax, equity_for_metrics, ret, rf)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)

def plot_drawdown(equity: pd.Series, out: str):
    roll_max = equity.cummax()
    dd = equity / roll_max - 1.0
    fig = plt.figure(figsize=(9, 4))
    ax = fig.gca()
    ax.plot(dd.index, dd.values)
    ax.set_title("Drawdown")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(_pct_fmt())
    _grid(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)

def plot_return_hist(ret: pd.Series, out: str, bins: int = 40):
    fig = plt.figure(figsize=(7, 4))
    ax = fig.gca()
    ax.hist(ret.values, bins=bins)
    ax.set_title("Return Distribution")
    ax.set_xlabel("Return")
    ax.set_ylabel("Frequency")
    _grid(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)

def plot_monthly_bar_colored(ret: pd.Series, out: str):
    monthly = ret.resample("M").apply(lambda x: (1 + x).prod() - 1.0)
    colors = ["tab:red" if v < 0 else "tab:green" for v in monthly.values]
    fig = plt.figure(figsize=(9, 4))
    ax = fig.gca()
    ax.bar(range(len(monthly)), monthly.values, color=colors)  # 红/绿着色
    ax.set_title("Monthly Returns")
    ax.set_ylabel("Return")
    ax.set_xlabel("Month")
    ax.set_xticks(range(len(monthly)))
    ax.set_xticklabels([idx.strftime("%Y-%m") for idx in monthly.index], rotation=45, ha="right")
    ax.yaxis.set_major_formatter(_pct_fmt())
    _grid(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)

def plot_rolling_ann_vol(ret: pd.Series, out: str, window: int = 60):
    roll = pd.Series(ret, copy=True).rolling(window).std(ddof=1) * np.sqrt(252)
    fig = plt.figure(figsize=(9, 4))
    ax = fig.gca()
    ax.plot(roll.index, roll.values)
    ax.set_title(f"Rolling Annualized Volatility ({window}D)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Ann. Volatility")
    ax.yaxis.set_major_formatter(_pct_fmt())
    _grid(ax)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)

# =========================
# Runner
# =========================
def main(args):
    indir = os.path.abspath(args.indir)
    outdir = os.path.abspath(args.indir or os.path.join(indir, "figs"))
    os.makedirs(outdir, exist_ok=True)

    # 自动定位文件
    equity_path = find_file(indir, args.equity_name)
    daily_path  = find_file(indir, args.daily_name)
    summary_path = find_file(indir, "summary.json", exts=(".json",))

    if not equity_path:
        raise FileNotFoundError(f"Cannot find equity file by base name '{args.equity_name}' in {indir}")
    if not daily_path:
        raise FileNotFoundError(f"Cannot find daily returns file by base name '{args.daily_name}' in {indir}")

    # --- Equity ---
    df_eq = read_table(equity_path, sheet=args.equity_sheet)
    dt_eq = detect_datetime_col(df_eq)
    if not dt_eq:
        raise ValueError("Cannot find time column in equity file.")
    if "equity" not in df_eq.columns:
        raise ValueError("Equity file must contain column 'equity'.")
    df_eq = ensure_datetime_index(df_eq, dt_eq)
    equity = pd.to_numeric(df_eq["equity"], errors="coerce").dropna()

    # --- Daily returns ---
    df_dy = read_table(daily_path, sheet=args.daily_sheet)
    dt_dy = detect_datetime_col(df_dy)
    if not dt_dy:
        raise ValueError("Cannot find date/time column in daily returns file.")
    df_dy = ensure_datetime_index(df_dy, dt_dy)
    ret_col = detect_return_col(df_dy)
    if not ret_col:
        raise ValueError("Cannot find a numeric return column in daily returns file.")
    daily_ret = pd.to_numeric(df_dy[ret_col], errors="coerce").dropna()

    # --- Optional summary (print)
    if summary_path and os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
        print("=== Summary (from file) ===")
        for k, v in summary.items():
            print(f"{k}: {v}")

    # --- Metrics to console
    try:
        total_ret = equity.iloc[-1] / equity.iloc[0] - 1.0 if len(equity) > 1 else np.nan
        ann_sharpe = sharpe(daily_ret, rf=args.rf)
        mdd = max_drawdown(equity)
        print("\n=== Computed Metrics ===")
        print(f"Total Return: {total_ret:.2%}")
        print(f"Max Drawdown: {mdd:.2%}")
        print(f"Sharpe (annualized 252): {ann_sharpe:.2f}")
    except Exception as e:
        print("Metric compute warning:", e)

    # --- Plots
    plot_equity(equity, os.path.join(outdir, "equity_curve.png"), daily_ret, rf=args.rf)
    plot_daily_returns(daily_ret, os.path.join(outdir, "daily_returns.png"), equity, rf=args.rf)
    plot_drawdown(equity, os.path.join(outdir, "drawdown.png"))
    plot_return_hist(daily_ret, os.path.join(outdir, "return_hist.png"))
    plot_monthly_bar_colored(daily_ret, os.path.join(outdir, "monthly_returns.png"))
    plot_rolling_ann_vol(daily_ret, os.path.join(outdir, "rolling_ann_vol_60d.png"), window=args.rollwin)

    print(f"\nSaved figures to: {outdir}")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Plot backtest figures from a folder (auto-detect files).")
    p.add_argument("--indir", required=True,
                   help="Folder containing equity_curve.*, daily_returns.*, (optional) summary.json")
    p.add_argument("--equity-name", default="equity_curve", help="Base name of equity file (no need for extension)")
    p.add_argument("--daily-name", default="daily_returns",
                   help="Base name of daily returns file (no need for extension)")
    p.add_argument("--equity-sheet", default=None, help="Excel sheet for equity file")
    p.add_argument("--daily-sheet", default=None, help="Excel sheet for daily file")
    p.add_argument("--rf", type=float, default=0.0, help="Risk-free annual rate (e.g., 0.02 for 2%)")
    p.add_argument("--rollwin", type=int, default=60, help="Rolling window (days) for annualized volatility")
    args = p.parse_args()
    main(args)
