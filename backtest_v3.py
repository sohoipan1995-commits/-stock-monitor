"""Walk-forward signal evaluation for scoring_v3.py.

Usage:
    python3 backtest_v3.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import yfinance as yf

from scoring_v3 import score_stock_v3

DEFAULT_UNIVERSE = ["AAPL", "MSFT", "NVDA", "META", "AMZN", "GOOGL", "TSLA", "AVGO", "0700.HK", "9988.HK"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower().strip() for c in df.columns]
    return df[["open", "high", "low", "close", "volume"]].dropna()


def evaluate_ticker(ticker: str, df: pd.DataFrame, bench: pd.Series | None, step: int = 5, horizon: int = 20) -> list[dict]:
    records: list[dict] = []
    market = "HK" if ticker.endswith(".HK") else "US"
    if len(df) < 280:
        return records

    for idx in range(255, len(df) - horizon, step):
        window = df.iloc[: idx + 1]
        bench_win = bench.loc[: window.index[-1]] if bench is not None else None
        res = score_stock_v3(window, regime="bull_pullback", benchmark_close=bench_win, market=market)
        if res.action not in ("可小量試倉", "觀察"):
            continue

        future = df.iloc[idx + 1 : idx + 1 + horizon]
        entry = res.price
        fwd_ret = float((future["close"].iloc[-1] / entry - 1.0) * 100.0)
        hit_stop = bool((future["low"] <= res.stop_price).any())
        hit_target = bool((future["high"] >= res.target_price).any())
        max_dd = float((future["low"].min() / entry - 1.0) * 100.0)
        records.append({
            "ticker": ticker,
            "date": str(window.index[-1].date()),
            "action": res.action,
            "score": res.total_score,
            "fwd_20d_ret": round(fwd_ret, 2),
            "max_20d_dd": round(max_dd, 2),
            "hit_stop": hit_stop,
            "hit_target_2r": hit_target,
        })
    return records


def main():
    spx = _clean(yf.download("^GSPC", period="3y", auto_adjust=True, progress=False))["close"]
    hsi = _clean(yf.download("^HSI", period="3y", auto_adjust=True, progress=False))["close"]

    all_rows: list[dict] = []
    for tk in DEFAULT_UNIVERSE:
        try:
            df = _clean(yf.download(tk, period="3y", auto_adjust=True, progress=False))
            bench = hsi if tk.endswith(".HK") else spx
            all_rows.extend(evaluate_ticker(tk, df, bench))
        except Exception as e:
            print(f"Skip {tk}: {e}")

    if not all_rows:
        print("No signals generated.")
        return

    res_df = pd.DataFrame(all_rows)
    for act, grp in res_df.groupby("action"):
        print(f"\n=== {act} (N={len(grp)}) ===")
        print(f"  20D 平均報酬: {grp['fwd_20d_ret'].mean():+.2f}% | 中位數: {grp['fwd_20d_ret'].median():+.2f}%")
        print(f"  20D 勝率 (>0%): {(grp['fwd_20d_ret'] > 0).mean()*100:.1f}%")
        print(f"  觸及 2R 目標率: {grp['hit_target_2r'].mean()*100:.1f}% | 觸及 ATR 止損率: {grp['hit_stop'].mean()*100:.1f}%")
        print(f"  平均最大浮虧: {grp['max_20d_dd'].mean():.2f}%")


if __name__ == "__main__":
    main()
