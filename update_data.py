"""GitHub Actions 執行此腳本：批量抓取最新數據、預計算 V3 勝率校準與財報日，並自動維護自我學習預測覆盤帳本 (prediction_log.jsonl)。"""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf

from backtest_v3 import evaluate_watchlist_walkforward
from crash_risk import build_macro_panel, compute_historical_risk_series, forecast_drawdown_risk
from scoring_v3 import DEFAULT_STOCK_NAMES, get_board_lot, score_stock_v3

HK = [
    "9988.HK", "0700.HK", "0124.HK", "3690.HK", "1810.HK", "0388.HK",
    "0005.HK", "0939.HK", "1398.HK", "3988.HK", "0066.HK", "0003.HK",
    "0002.HK", "0016.HK", "0883.HK", "2318.HK", "1299.HK", "0001.HK",
    "0175.HK", "0027.HK", "2628.HK", "0011.HK", "0688.HK", "9618.HK",
    "0981.HK", "9999.HK", "2382.HK", "0291.HK", "1211.HK", "0267.HK",
    "2688.HK", "0762.HK", "3033.HK", "2800.HK",
]
US = [
    "NFLX", "NVDA", "GOOGL", "MSFT", "META", "MU", "TSM", "SPCX", "AVGO",
    "TSLA", "AAPL", "AMD", "AMZN", "ORCL", "PLTR", "UNH", "PDD",
    "ASML", "QCOM", "INTC", "AMAT", "LRCX", "JPM", "BAC", "GS", "MS",
    "BRK-B", "COST", "WMT", "HD", "JNJ", "PFE", "XOM", "NEE", "UBER",
    "LITE", "CLX", "CRM", "MSTR", "LLY", "PYPL",
]
MACRO = {
    "VIX": "^VIX", "VIX3M": "^VIX3M", "VVIX": "^VVIX",
    "SPX": "^GSPC", "HSI": "^HSI", "NDX": "^NDX",
    "DXY": "DX-Y.NYB", "US10Y": "^TNX", "IRX": "^IRX",
    "USDJPY": "JPY=X", "HYG": "HYG", "IEF": "IEF",
    "SKEW": "^SKEW", "RSP": "RSP", "SOXX": "SOXX", "BTC": "BTC-USD",
}


def calc_rsi(s: pd.Series, p: int = 14) -> pd.Series:
    d = s.diff()
    g = d.clip(lower=0).ewm(alpha=1 / p, adjust=False).mean()
    l = (-d.clip(upper=0)).ewm(alpha=1 / p, adjust=False).mean()
    return 100 - (100 / (1 + g / l.replace(0, np.nan)))


def _clean_df(df: pd.DataFrame | None) -> pd.DataFrame | None:
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower().strip() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()].copy()
    needed = ["open", "high", "low", "close", "volume"]
    if not all(c in df.columns for c in needed):
        return None
    df = df[needed].sort_index().dropna(subset=["open", "high", "low", "close"])
    df = df[df["close"] > 0]
    return df if not df.empty else None


def batch_download(tickers: list[str], period: str = "2y") -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    try:
        raw = yf.download(
            tickers, period=period, interval="1d",
            group_by="ticker", auto_adjust=True, progress=False, threads=4, timeout=20,
        )
        if raw is not None and not raw.empty:
            lvl0 = raw.columns.get_level_values(0)
            for tk in tickers:
                if tk in lvl0:
                    cleaned = _clean_df(raw[tk].copy())
                    if cleaned is not None:
                        out[tk] = cleaned
    except Exception as e:
        print(f"Batch download warning: {e}")

    for tk in tickers:
        if tk not in out:
            try:
                sub = _clean_df(yf.Ticker(tk).history(period=period, interval="1d", auto_adjust=True))
                if sub is not None:
                    out[tk] = sub
            except Exception:
                pass
    return out


def fetch_light_fundamental(tk: str) -> dict:
    res = {
        "ticker": tk,
        "name": DEFAULT_STOCK_NAMES.get(tk, tk),
        "pe": None,
        "board_lot": get_board_lot(tk),
        "earnings_date": None,
        "days_to_earnings": None,
    }
    try:
        t_obj = yf.Ticker(tk)
        cal = t_obj.calendar
        if isinstance(cal, dict) and cal.get("Earnings Date"):
            ed_list = cal["Earnings Date"]
            ed = ed_list[0] if isinstance(ed_list, list) and ed_list else ed_list
            if isinstance(ed, (date, datetime)):
                ed_d = ed.date() if isinstance(ed, datetime) else ed
                diff = (ed_d - datetime.now(timezone.utc).date()).days
                if -2 <= diff <= 180:
                    res["earnings_date"] = ed_d.isoformat()
                    res["days_to_earnings"] = int(diff)
    except Exception:
        pass
    try:
        info = yf.Ticker(tk).info or {}
        if info.get("shortName") or info.get("longName"):
            res["name"] = DEFAULT_STOCK_NAMES.get(tk) or info.get("shortName") or info.get("longName")
        pe_val = info.get("trailingPE") or info.get("forwardPE")
        if pe_val is not None and not pd.isna(pe_val) and float(pe_val) > 0:
            res["pe"] = round(float(pe_val), 1)
    except Exception:
        pass
    return res


def update_prediction_ledger(
    hist_df: pd.DataFrame,
    stock_dfs: dict[str, pd.DataFrame],
    ledger_path: str = "data/prediction_log.jsonl",
) -> None:
    """維護並自動回填『自我學習預測覆盤帳本』：記錄每日風險預測與信號，並在20個交易日後自動驗證真實回撤。"""
    if hist_df is None or hist_df.empty:
        return

    existing: dict[str, dict] = {}
    if os.path.exists(ledger_path):
        with open(ledger_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        obj = json.loads(line)
                        existing[obj["date"]] = obj
                    except Exception:
                        pass

    spx_s = hist_df["SPX"].dropna() if "SPX" in hist_df else pd.Series(dtype=float)
    hsi_s = hist_df["HSI"].dropna() if "HSI" in hist_df else pd.Series(dtype=float)

    # 若帳本尚無歷史紀錄，建立過去一年每 15 個交易日之嚴格無前視誤差 Walk-Forward 種子紀錄供即時驗證展示
    if len(existing) < 5 and len(hist_df) > 100:
        seed_indices = list(range(max(60, len(hist_df) - 240), len(hist_df) - 22, 15))
        for idx in seed_indices:
            sub_hist = hist_df.iloc[: idx + 1]
            dt_str = str(pd.Timestamp(sub_hist.index[-1]).date())
            if dt_str in existing:
                continue
            u_sc = float(sub_hist["us_score"].iloc[-1])
            h_sc = float(sub_hist["hk_score"].iloc[-1])
            u_fc = forecast_drawdown_risk(u_sc, sub_hist["us_score"], sub_hist.get("SPX"), horizon=20)
            h_fc = forecast_drawdown_risk(h_sc, sub_hist["hk_score"], sub_hist.get("HSI"), horizon=20)
            existing[dt_str] = {
                "date": dt_str,
                "source": "walk_forward_seed",
                "us_score": round(u_sc, 1),
                "hk_score": round(h_sc, 1),
                "us_prob_5": u_fc["prob_pullback_5"],
                "hk_prob_5": h_fc["prob_pullback_5"],
                "us_pred_median_dd": u_fc["expected_median_dd"],
                "hk_pred_median_dd": h_fc["expected_median_dd"],
                "spx_close": round(float(sub_hist["SPX"].iloc[-1]), 2) if "SPX" in sub_hist and not pd.isna(sub_hist["SPX"].iloc[-1]) else None,
                "hsi_close": round(float(sub_hist["HSI"].iloc[-1]), 2) if "HSI" in sub_hist and not pd.isna(sub_hist["HSI"].iloc[-1]) else None,
                "actual_spx_20d_dd": None,
                "actual_hsi_20d_dd": None,
                "top_v3_signals": [],
            }

    # 寫入今日最新即時預測紀錄
    latest_dt = str(pd.Timestamp(hist_df.index[-1]).date())
    u_sc_now = float(hist_df["us_score"].iloc[-1])
    h_sc_now = float(hist_df["hk_score"].iloc[-1])
    u_fc_now = forecast_drawdown_risk(u_sc_now, hist_df["us_score"], hist_df.get("SPX"), horizon=20)
    h_fc_now = forecast_drawdown_risk(h_sc_now, hist_df["hk_score"], hist_df.get("HSI"), horizon=20)

    top_sigs = []
    for tk, df in stock_dfs.items():
        if df is None or len(df) < 252:
            continue
        mkt = "HK" if tk.endswith(".HK") else "US"
        bench = hsi_s if mkt == "HK" else spx_s
        v3 = score_stock_v3(df, regime="bull_pullback", benchmark_close=bench, market=mkt)
        if v3.action in ("可小量試倉", "觀察") and v3.total_score >= 55:
            top_sigs.append({
                "ticker": tk,
                "action": v3.action,
                "score": v3.total_score,
                "price": v3.price,
                "stop": v3.stop_price,
                "target": v3.target_price,
            })
    top_sigs = sorted(top_sigs, key=lambda x: x["score"], reverse=True)[:8]

    existing[latest_dt] = {
        "date": latest_dt,
        "source": "live_daily",
        "us_score": round(u_sc_now, 1),
        "hk_score": round(h_sc_now, 1),
        "us_prob_5": u_fc_now["prob_pullback_5"],
        "hk_prob_5": h_fc_now["prob_pullback_5"],
        "us_pred_median_dd": u_fc_now["expected_median_dd"],
        "hk_pred_median_dd": h_fc_now["expected_median_dd"],
        "spx_close": round(float(spx_s.iloc[-1]), 2) if not spx_s.empty else None,
        "hsi_close": round(float(hsi_s.iloc[-1]), 2) if not hsi_s.empty else None,
        "actual_spx_20d_dd": existing.get(latest_dt, {}).get("actual_spx_20d_dd"),
        "actual_hsi_20d_dd": existing.get(latest_dt, {}).get("actual_hsi_20d_dd"),
        "top_v3_signals": top_sigs,
    }

    # 自動回填所有已滿 20 個交易日的歷史預測真實結果
    for dt_str, rec in existing.items():
        ts = pd.Timestamp(dt_str)
        if rec.get("actual_spx_20d_dd") is None and not spx_s.empty:
            after_spx = spx_s[spx_s.index > ts]
            base_spx = spx_s[spx_s.index <= ts]
            if len(after_spx) >= 20 and not base_spx.empty:
                b_val = float(base_spx.iloc[-1])
                min_20 = float(after_spx.iloc[:20].min())
                rec["actual_spx_20d_dd"] = round(min(0.0, (min_20 / b_val - 1.0) * 100.0), 2)
        if rec.get("actual_hsi_20d_dd") is None and not hsi_s.empty:
            after_hsi = hsi_s[hsi_s.index > ts]
            base_hsi = hsi_s[hsi_s.index <= ts]
            if len(after_hsi) >= 20 and not base_hsi.empty:
                b_val = float(base_hsi.iloc[-1])
                min_20 = float(after_hsi.iloc[:20].min())
                rec["actual_hsi_20d_dd"] = round(min(0.0, (min_20 / b_val - 1.0) * 100.0), 2)

    sorted_recs = [existing[k] for k in sorted(existing.keys())]
    with open(ledger_path, "w", encoding="utf-8") as f:
        for r in sorted_recs[-120:]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"✅ prediction_log.jsonl updated ({len(sorted_recs)} entries)")


def main():
    os.makedirs("data", exist_ok=True)
    now_iso = datetime.now(timezone.utc).isoformat()

    # 1. 批量下載宏觀資產
    macro_raw = batch_download(list(MACRO.values()), period="2y")
    macro_by_key = {k: macro_raw.get(tk) for k, tk in MACRO.items()}
    macro_out = {}
    for name, df in macro_by_key.items():
        if df is None or len(df) < 2:
            continue
        c = float(df["close"].iloc[-1])
        p = float(df["close"].iloc[-2])
        hi = float(df["high"].max())
        lo = float(df["low"].min())
        macro_out[name] = {
            "val": round(c, 3),
            "chg": round((c - p) / p * 100, 2),
            "pct": round((c - lo) / (hi - lo) * 100, 1) if hi != lo else 50.0,
        }

    with open("data/macro.json", "w", encoding="utf-8") as f:
        json.dump({"updated": now_iso, "data": macro_out}, f, indent=2, ensure_ascii=False)
    print(f"✅ macro.json saved ({len(macro_out)} series)")

    # 2. 批量下載全關注名單股票 (2年歷史供 V3 評分與 Walk-Forward 勝率校準)
    all_stocks = HK + US
    stock_dfs = batch_download(all_stocks, period="2y")
    stock_out = {}
    for tk, df in stock_dfs.items():
        if len(df) < 60:
            continue
        close = df["close"]
        rsi_v = float(calc_rsi(close).iloc[-1])
        hi52 = float(df["high"].iloc[-252:].max())
        lo52 = float(df["low"].iloc[-252:].min())
        cv = float(close.iloc[-1])
        pv = float(close.iloc[-2])
        vol20 = float(df["volume"].rolling(20).mean().iloc[-1])
        vol_r = float(df["volume"].iloc[-1]) / vol20 if vol20 > 0 else 1.0
        stock_out[tk] = {
            "close": round(cv, 3),
            "chg1d": round((cv - pv) / pv * 100, 2),
            "hi52": round(hi52, 3),
            "lo52": round(lo52, 3),
            "rsi": round(rsi_v, 1),
            "vol_ratio": round(vol_r, 2),
            "from_high_pct": round((cv - hi52) / hi52 * 100, 1),
        }

    with open("data/stocks.json", "w", encoding="utf-8") as f:
        json.dump({"updated": now_iso, "data": stock_out}, f, indent=2, ensure_ascii=False)
    print(f"✅ stocks.json saved ({len(stock_out)} tickers)")

    # 3. 併發抓取基本面 PE 與財報日期快取 + 預計算美港股 V3 實證勝率查找表
    fund_map = {}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(fetch_light_fundamental, tk): tk for tk in all_stocks}
        for fut in as_completed(futs):
            info = fut.result()
            fund_map[info["ticker"]] = info

    us_dfs = {tk: stock_dfs.get(tk) for tk in US if tk in stock_dfs}
    hk_dfs = {tk: stock_dfs.get(tk) for tk in HK if tk in stock_dfs}
    _, us_cal = evaluate_watchlist_walkforward(us_dfs, macro_by_key.get("SPX"), step=5, horizon=20)
    _, hk_cal = evaluate_watchlist_walkforward(hk_dfs, macro_by_key.get("HSI"), step=5, horizon=20)

    with open("data/fundamentals.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "updated": now_iso,
                "fundamentals": fund_map,
                "v3_calibration": {"US": us_cal, "HK": hk_cal},
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"✅ fundamentals.json & V3 calibration saved ({len(fund_map)} tickers)")

    # 4. 更新自我學習預測覆盤帳本
    panel = build_macro_panel(macro_by_key)
    hist_df = compute_historical_risk_series(panel)
    update_prediction_ledger(hist_df, stock_dfs)


if __name__ == "__main__":
    main()
