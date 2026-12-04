"""Walk-forward chronological signal evaluation & V3 empirical calibration.

Usage:
    python3 backtest_v3.py
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from scoring_v3 import score_stock_v3

DEFAULT_UNIVERSE = ["AAPL", "MSFT", "NVDA", "META", "AMZN", "GOOGL", "TSLA", "AVGO", "0700.HK", "9988.HK"]


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower().strip() for c in df.columns]
    needed = ["open", "high", "low", "close", "volume"]
    if not all(c in df.columns for c in needed):
        return pd.DataFrame()
    return df[needed].dropna()


def simulate_trade_path(
    future_df: pd.DataFrame,
    action: str,
    trigger_price: float,
    stop_price: float,
    target_price: float,
    market: str = "US",
) -> dict[str, Any] | None:
    """
    真實時序逐日模擬 (消除收市價前視誤差 + 判斷止損/止盈先後順序 + 扣除雙邊交易摩擦與港股印花稅)：
    - 可小量試倉 / 觀察：於信號隔日開市價 (Next Open) 入場
    - 等待突破：於未來 5 日內首次觸及 trigger_price 入場 (取 max(Open, Trigger))；5 日未觸發則不成交
    - 雙邊摩擦成本：美股 0.08% (滑價+佣金)，港股 0.28% (雙邊印花稅0.2%+佣金+價差)
    """
    if future_df is None or len(future_df) < 2:
        return None

    friction_pct = 0.28 if market == "HK" else 0.08
    entry_idx = None
    entry_price = np.nan

    if action in ("可小量試倉", "觀察"):
        entry_idx = 0
        entry_price = float(future_df["open"].iloc[0])
    elif action == "等待突破":
        wait_bars = min(5, len(future_df))
        for i in range(wait_bars):
            if float(future_df["high"].iloc[i]) >= trigger_price:
                entry_idx = i
                entry_price = max(float(future_df["open"].iloc[i]), trigger_price)
                break
        if entry_idx is None:
            return None
    else:
        return None

    if np.isnan(entry_price) or entry_price <= 0:
        return None

    # 若隔日開市已直接跌穿原定止損，代表開盤跳空放棄入場或立即停損
    init_risk = entry_price - stop_price
    if init_risk <= 0:
        return None

    exit_price = float(future_df["close"].iloc[-1])
    exit_reason = "20日到期平倉"
    holding_days = len(future_df) - entry_idx
    min_low = entry_price

    for j in range(entry_idx, len(future_df)):
        bar_o = float(future_df["open"].iloc[j])
        bar_h = float(future_df["high"].iloc[j])
        bar_l = float(future_df["low"].iloc[j])
        min_low = min(min_low, bar_l)

        # 保守時序原則：同日若同時觸及止損與止盈，除非開盤已高開突破目標價，否則優先判定先觸及止損
        if j > entry_idx and bar_o <= stop_price:
            exit_price = bar_o  # 跳空跌穿止損，按真實開盤價滑價出場
            exit_reason = "跳空穿止損"
            holding_days = j - entry_idx + 1
            break
        if bar_o >= target_price:
            exit_price = bar_o
            exit_reason = "跳空達標2R"
            holding_days = j - entry_idx + 1
            break
        if bar_l <= stop_price:
            exit_price = stop_price
            exit_reason = "ATR止損出場"
            holding_days = j - entry_idx + 1
            break
        if bar_h >= target_price:
            exit_price = target_price
            exit_reason = "觸及2R止盈"
            holding_days = j - entry_idx + 1
            break

    gross_ret_pct = (exit_price / entry_price - 1.0) * 100.0
    net_ret_pct = gross_ret_pct - friction_pct
    net_pnl_per_share = entry_price * (net_ret_pct / 100.0)
    realized_r = net_pnl_per_share / init_risk
    max_mae_pct = (min_low / entry_price - 1.0) * 100.0

    return {
        "entry_price": round(entry_price, 3),
        "exit_price": round(exit_price, 3),
        "exit_reason": exit_reason,
        "holding_days": int(holding_days),
        "net_ret_pct": round(float(net_ret_pct), 2),
        "realized_r": round(float(realized_r), 2),
        "max_dd_pct": round(float(max_mae_pct), 2),
        "win": bool(net_ret_pct > 0),
    }


def evaluate_ticker(
    ticker: str,
    df: pd.DataFrame,
    bench: pd.Series | None,
    step: int = 5,
    horizon: int = 20,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    market = "HK" if ticker.endswith(".HK") else "US"
    if df is None or len(df) < 275:
        return records

    for idx in range(252, len(df) - horizon, step):
        window = df.iloc[: idx + 1]
        bench_win = bench.loc[: window.index[-1]] if bench is not None and not bench.empty else None
        res = score_stock_v3(window, regime="bull_pullback", benchmark_close=bench_win, market=market)
        if res.action not in ("可小量試倉", "觀察", "等待突破"):
            continue

        future = df.iloc[idx + 1 : idx + 1 + horizon]
        sim = simulate_trade_path(
            future,
            action=res.action,
            trigger_price=res.trigger_price,
            stop_price=res.stop_price,
            target_price=res.target_price,
            market=market,
        )
        if sim is None:
            continue

        records.append({
            "ticker": ticker,
            "date": str(pd.Timestamp(window.index[-1]).date()),
            "action": res.action,
            "score": res.total_score,
            **sim,
        })
    return records


def summarize_v3_calibration(trades_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """將 Walk-Forward 實測交易按分數段彙整為『真實歷史勝率與期望 R 值』查找表。"""
    buckets = [
        ("50_59", "V3 50–59 (基礎觀察區)", 50.0, 59.99),
        ("60_69", "V3 60–69 (中強確認區)", 60.0, 69.99),
        ("70_plus", "V3 70+ (高共振試倉區)", 70.0, 100.01),
    ]
    out: dict[str, dict[str, Any]] = {}
    if trades_df is None or trades_df.empty:
        return out

    for key, label, lo, hi in buckets:
        sub = trades_df[(trades_df["score"] >= lo) & (trades_df["score"] <= hi)]
        n = len(sub)
        if n == 0:
            out[key] = {"label": label, "n": 0, "win_rate": None, "avg_ret": None, "avg_r": None, "target_rate": None}
            continue
        out[key] = {
            "label": label,
            "n": int(n),
            "win_rate": round(float(sub["win"].mean() * 100.0), 1),
            "avg_ret": round(float(sub["net_ret_pct"].mean()), 2),
            "avg_r": round(float(sub["realized_r"].mean()), 2),
            "target_rate": round(float(sub["exit_reason"].isin(["觸及2R止盈", "跳空達標2R"]).mean() * 100.0), 1),
            "stop_rate": round(float(sub["exit_reason"].isin(["ATR止損出場", "跳空穿止損"]).mean() * 100.0), 1),
        }
    return out


def lookup_empirical_v3_winrate(score: float, cal_map: dict[str, dict[str, Any]] | None) -> str:
    """根據分數查找實證扣費後勝率與期望 R 倍數描述。"""
    if not cal_map or score < 50:
        return "未達統計門檻"
    key = "70_plus" if score >= 70 else ("60_69" if score >= 60 else "50_59")
    info = cal_map.get(key)
    if not info or not info.get("n") or info["n"] < 5 or info.get("win_rate") is None:
        return "樣本累積中"
    return f"實證勝率 {info['win_rate']:.0f}% ({info['avg_r']:+.2f}R, N={info['n']})"


def evaluate_watchlist_walkforward(
    data_map: dict[str, pd.DataFrame | None],
    benchmark_df: pd.DataFrame | None,
    step: int = 5,
    horizon: int = 20,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """直接利用記憶體內已載入之 OHLCV 批次評估 Walk-Forward 表現 (零額外網路請求)。"""
    bench = None
    if benchmark_df is not None and not benchmark_df.empty and "close" in benchmark_df.columns:
        col = benchmark_df["close"]
        bench = col.iloc[:, 0] if isinstance(col, pd.DataFrame) else col

    all_rows: list[dict[str, Any]] = []
    for tk, df in data_map.items():
        if df is not None and len(df) >= 275:
            all_rows.extend(evaluate_ticker(tk, df, bench, step=step, horizon=horizon))

    trades_df = pd.DataFrame(all_rows) if all_rows else pd.DataFrame()
    cal_map = summarize_v3_calibration(trades_df)
    return trades_df, cal_map


def main():
    spx = _clean(yf.download("^GSPC", period="3y", auto_adjust=True, progress=False)).get("close")
    hsi = _clean(yf.download("^HSI", period="3y", auto_adjust=True, progress=False)).get("close")

    all_rows: list[dict[str, Any]] = []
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
        print(f"\n=== {act} (N={len(grp)}, 已扣雙邊摩擦/印花稅) ===")
        print(f"  淨報酬平均: {grp['net_ret_pct'].mean():+.2f}% | 期望倍數: {grp['realized_r'].mean():+.2f}R")
        print(f"  實盤淨勝率 (>0%): {grp['win'].mean()*100:.1f}%")
        print(f"  出場分佈: {grp['exit_reason'].value_counts().to_dict()}")
        print(f"  平均最大浮虧 (MAE): {grp['max_dd_pct'].mean():.2f}%")

    print("\n=== V3 分數段校準表 ===")
    for k, v in summarize_v3_calibration(res_df).items():
        print(f"  {v['label']}: {v}")


if __name__ == "__main__":
    main()
