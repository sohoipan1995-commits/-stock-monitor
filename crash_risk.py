from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _extract_close(df: pd.DataFrame | None) -> pd.Series | None:
    if df is None or df.empty:
        return None
    if "close" in df.columns:
        col = df["close"]
    elif "Close" in df.columns:
        col = df["Close"]
    else:
        return None
    if isinstance(col, pd.DataFrame):
        col = col.iloc[:, 0]
    s = pd.to_numeric(col, errors="coerce").dropna()
    if s.empty:
        return None
    idx = pd.to_datetime(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def _normalize_yield(s: pd.Series) -> pd.Series:
    if s.empty:
        return s
    return s.where(s <= 20, s / 10.0)


def build_macro_panel(macro_by_key: dict[str, pd.DataFrame | None]) -> pd.DataFrame:
    """將各宏觀資產收市價對齊為統一交易日序列 (往前填充最多3日以對齊美港假期與加密貨幣日曆差異)。"""
    series_map: dict[str, pd.Series] = {}
    equity_keys = [k for k in ("SPX", "HSI", "NDX", "VIX") if k in macro_by_key]

    for key, df in macro_by_key.items():
        s = _extract_close(df)
        if s is not None and not s.empty:
            if key in ("US10Y", "IRX"):
                s = _normalize_yield(s)
            series_map[key] = s

    if not series_map:
        return pd.DataFrame()

    panel = pd.DataFrame(series_map).sort_index()
    # 若包含 7x24 交易的 BTC，將時間軸對齊至股票/宏觀交易日，避免週末空值干擾移動視窗
    if equity_keys:
        valid_bday_idx = panel[equity_keys].dropna(how="all").index
        if len(valid_bday_idx) > 20:
            panel = panel.reindex(valid_bday_idx)
    panel = panel.ffill(limit=3)
    return panel


def _forward_max_drawdown(close: pd.Series, horizon: int = 20) -> pd.Series:
    """計算未來 horizon 個交易日內的最大回撤 (%)，負值代表下跌幅度。"""
    vals = close.to_numpy(dtype=float)
    n = len(vals)
    dd = np.full(n, np.nan)
    for i in range(n - horizon):
        base = vals[i]
        if np.isnan(base) or base <= 0:
            continue
        future_min = np.nanmin(vals[i + 1 : i + 1 + horizon])
        if not np.isnan(future_min):
            dd[i] = min(0.0, (future_min / base - 1.0) * 100.0)
    return pd.Series(dd, index=close.index)


def _rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    mask = ~(np.isnan(x) | np.isnan(y))
    if np.sum(mask) < 35:
        return np.nan
    xv, yv = x[mask], y[mask]
    if np.std(xv) < 1e-9 or np.std(yv) < 1e-9:
        return 0.0
    rx = pd.Series(xv).rank().to_numpy(dtype=float)
    ry = pd.Series(yv).rank().to_numpy(dtype=float)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = np.sqrt(np.sum(rx * rx) * np.sum(ry * ry))
    return float(np.sum(rx * ry) / denom) if denom > 0 else 0.0


def _causal_rolling_weights(
    comp_df: pd.DataFrame,
    stress_signals: dict[str, pd.Series],
    target_close: pd.Series | None,
    horizon: int = 20,
    lookback: int = 180,
    recalc_step: int = 5,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """
    嚴格無前視誤差 (Out-of-Sample Walk-Forward) 之滾動 Spearman IC 自適應權重學習器：
    在交易日 t，僅使用 [t - lookback - horizon, t - horizon] 區間內「已完全揭曉未來20日真實最大回撤」的樣本，
    計算各風險因子的真實預測力 IC 與高壓命中率，並透過貝葉斯收縮自動更新權重倍率 (0.65x ~ 1.45x)。
    """
    weights = pd.DataFrame(1.0, index=comp_df.index, columns=comp_df.columns)
    latest_stats: dict[str, dict[str, float]] = {}

    if target_close is None or len(target_close) < horizon + 50:
        for col in comp_df.columns:
            latest_stats[col] = {"ic": np.nan, "hit_rate": np.nan, "mult": 1.0, "samples": 0}
        return weights, latest_stats

    dd_mag = (-_forward_max_drawdown(target_close, horizon=horizon)).reindex(comp_df.index).to_numpy(dtype=float)
    n = len(comp_df)

    last_mults = {col: 1.0 for col in comp_df.columns}
    sig_arrays = {col: stress_signals[col].reindex(comp_df.index).to_numpy(dtype=float) for col in comp_df.columns if col in stress_signals}

    for i in range(horizon + 45, n, recalc_step):
        end_idx = i - horizon  # 確保 [end_idx, end_idx + horizon] <= i，100% 無未來函數
        start_idx = max(0, end_idx - lookback)
        y_win = dd_mag[start_idx:end_idx]

        for col in comp_df.columns:
            if col not in sig_arrays:
                continue
            x_win = sig_arrays[col][start_idx:end_idx]
            mask = ~(np.isnan(x_win) | np.isnan(y_win))
            cnt = int(np.sum(mask))
            if cnt < 35:
                continue
            ic = _rank_corr(x_win, y_win)
            if np.isnan(ic):
                continue
            # 貝葉斯收縮映射：樣本越充足越信任實證 IC，避免短期噪音過度擬合
            shrink = cnt / (cnt + 60.0)
            raw_mult = 1.0 + np.clip(ic * 1.65, -0.42, 0.52)
            mult = float(np.clip(1.0 + shrink * (raw_mult - 1.0), 0.65, 1.45))
            last_mults[col] = mult

            # 記錄最新一輪完整評估統計供 UI 展示
            q75 = np.nanpercentile(x_win[mask], 75)
            high_stress_mask = mask & (x_win >= q75)
            hit_rate = float(np.mean(y_win[high_stress_mask] >= 4.0) * 100.0) if np.sum(high_stress_mask) >= 5 else np.nan
            latest_stats[col] = {
                "ic": round(ic, 3),
                "hit_rate": round(hit_rate, 1) if not np.isnan(hit_rate) else np.nan,
                "mult": round(mult, 2),
                "samples": cnt,
            }

        fill_end = min(n, i + recalc_step)
        for col, m_val in last_mults.items():
            weights.iloc[i:fill_end, weights.columns.get_loc(col)] = m_val

    for col in comp_df.columns:
        if col not in latest_stats:
            latest_stats[col] = {"ic": np.nan, "hit_rate": np.nan, "mult": 1.0, "samples": 0}

    return weights, latest_stats


def compute_historical_risk_series(panel: pd.DataFrame) -> pd.DataFrame:
    """
    計算每日歷史美股/港股大跌風險評分 (0-100)、內部寬度/曲線斜率/半導體領先指標，
    並透過嚴格無前視誤差之 Rolling IC 自我學習引擎動態校準因子權重。
    """
    if panel is None or panel.empty:
        return pd.DataFrame()

    out = pd.DataFrame(index=panel.index)
    us_comps = pd.DataFrame(0.0, index=panel.index, columns=[
        "US10Y", "VIX", "VIX_TERM", "VVIX", "CREDIT", "USDJPY", "SPX_TREND", "BREADTH", "YC_STEEP", "SOXX_LEAD", "TAIL_LIQ",
    ])
    us_signals: dict[str, pd.Series] = {}

    # 1. 10Y 美債孳息率 (水平 + 20日急升速度)
    if "US10Y" in panel:
        y10 = panel["US10Y"]
        y10_chg20 = y10.diff(20)
        pts_lvl = np.select([y10 >= 5.15, y10 >= 4.85, y10 >= 4.50], [18.0, 12.0, 5.0], default=0.0)
        pts_vel = np.select([y10_chg20 >= 0.40, y10_chg20 >= 0.25], [7.0, 4.0], default=0.0)
        us_comps["US10Y"] = pts_lvl + pts_vel
        us_signals["US10Y"] = y10 + y10_chg20.fillna(0) * 2.0
        out["US10Y"] = y10
        out["US10Y_chg20"] = y10_chg20

    # 2. VIX 恐慌指數
    if "VIX" in panel:
        vix = panel["VIX"]
        us_comps["VIX"] = np.select([vix >= 30, vix >= 25, vix >= 20], [20.0, 14.0, 7.0], default=0.0)
        us_signals["VIX"] = vix
        out["VIX"] = vix

    # 3. VIX / VIX3M 期限結構倒掛
    if "VIX" in panel and "VIX3M" in panel:
        ratio = panel["VIX"] / panel["VIX3M"].replace(0, np.nan)
        us_comps["VIX_TERM"] = np.select([ratio >= 1.05, ratio >= 1.00, ratio >= 0.94], [15.0, 11.0, 5.0], default=0.0)
        us_signals["VIX_TERM"] = ratio
        out["VIX_RATIO"] = ratio

    # 4. VVIX 尾端波動率
    if "VVIX" in panel:
        vvix = panel["VVIX"]
        us_comps["VVIX"] = np.select([vvix >= 115, vvix >= 102], [9.0, 4.0], default=0.0)
        us_signals["VVIX"] = vvix
        out["VVIX"] = vvix

    # 5. HYG/IEF 20日信用利差代理 (負值越大越危險 -> 信號取負號對齊正向壓力)
    if "HYG" in panel and "IEF" in panel:
        credit_20d = ((panel["HYG"] / panel["HYG"].shift(20)) / (panel["IEF"] / panel["IEF"].shift(20)) - 1.0) * 100.0
        us_comps["CREDIT"] = np.select([credit_20d <= -3.0, credit_20d <= -2.0, credit_20d <= -1.0], [15.0, 10.0, 5.0], default=0.0)
        us_signals["CREDIT"] = -credit_20d
        out["CREDIT_20D"] = credit_20d

    # 6. USD/JPY 干預紅線 + 10日急跌 (日圓套息拆倉)
    if "USDJPY" in panel:
        jpy = panel["USDJPY"]
        jpy_chg10 = (jpy / jpy.shift(10) - 1.0) * 100.0
        pts_jpy = np.where(jpy >= 160.0, 8.0, np.where(jpy >= 156.0, 4.0, 0.0))
        pts_unwind = np.where(jpy_chg10 <= -3.0, 10.0, np.where(jpy_chg10 <= -2.0, 5.0, 0.0))
        us_comps["USDJPY"] = np.maximum(pts_jpy, pts_unwind)
        us_signals["USDJPY"] = np.maximum((jpy - 150.0).clip(lower=0), (-jpy_chg10 * 3.0).clip(lower=0))
        out["USDJPY"] = jpy
        out["USDJPY_chg10"] = jpy_chg10

    # 7. SPX 跌破 200 天牛熊線 / 50 天線
    if "SPX" in panel:
        spx = panel["SPX"]
        ma200 = spx.rolling(200, min_periods=120).mean()
        ma50 = spx.rolling(50, min_periods=30).mean()
        us_comps["SPX_TREND"] = np.where(spx < ma200, 11.0, np.where(spx < ma50, 5.0, 0.0))
        us_signals["SPX_TREND"] = -(spx / ma200 - 1.0) * 100.0
        out["SPX"] = spx
        out["SPX_MA200"] = ma200

    # 8. 市場寬度背離 (RSP 等權重標普 vs SPX 市值權重 20日相對強弱)
    if "RSP" in panel and "SPX" in panel:
        breadth_20d = ((panel["RSP"] / panel["RSP"].shift(20)) / (panel["SPX"] / panel["SPX"].shift(20)) - 1.0) * 100.0
        spx_near_hi = panel["SPX"] >= panel["SPX"].rolling(60, min_periods=20).max() * 0.96
        # 指數高檔但等權重顯著跑輸 = 權重股掩護個股派發 (Hindenburg 式寬度撕裂)
        us_comps["BREADTH"] = np.select(
            [breadth_20d <= -3.5, (breadth_20d <= -2.0) & spx_near_hi, breadth_20d <= -2.0],
            [11.0, 8.0, 4.0],
            default=0.0,
        )
        us_signals["BREADTH"] = -breadth_20d
        out["BREADTH_20D"] = breadth_20d

    # 9. 殖利率曲線斜率與急速陡峭化 (10Y - 3M IRX)
    if "US10Y" in panel and "IRX" in panel:
        yc_spread = panel["US10Y"] - panel["IRX"]
        yc_chg20 = yc_spread.diff(20)
        # 衰退前夕常見曲線從倒掛急速陡峭化 (Bull/Bear Steepening >= +35bps / 20D)
        us_comps["YC_STEEP"] = np.select(
            [yc_chg20 >= 0.45, yc_chg20 >= 0.30, yc_spread <= -0.75],
            [9.0, 5.0, 4.0],
            default=0.0,
        )
        us_signals["YC_STEEP"] = yc_chg20.abs()
        out["YC_SPREAD"] = yc_spread
        out["YC_CHG20"] = yc_chg20

    # 10. 半導體/AI 領軍動能失速 (SOXX vs SPX 20D)
    if "SOXX" in panel and "SPX" in panel:
        soxx_rel20 = ((panel["SOXX"] / panel["SOXX"].shift(20)) / (panel["SPX"] / panel["SPX"].shift(20)) - 1.0) * 100.0
        us_comps["SOXX_LEAD"] = np.select([soxx_rel20 <= -7.0, soxx_rel20 <= -4.5], [8.0, 4.0], default=0.0)
        us_signals["SOXX_LEAD"] = -soxx_rel20
        out["SOXX_REL20"] = soxx_rel20

    # 11. 尾端對沖 SKEW + 全球邊際流動性金絲雀 BTC
    tail_pts = pd.Series(0.0, index=panel.index)
    tail_sig = pd.Series(0.0, index=panel.index)
    if "SKEW" in panel:
        skew = panel["SKEW"]
        tail_pts += np.where(skew >= 150, 4.0, np.where(skew >= 142, 2.0, 0.0))
        tail_sig += (skew - 135.0).clip(lower=0)
        out["SKEW"] = skew
    if "BTC" in panel:
        btc_20d = (panel["BTC"] / panel["BTC"].shift(20) - 1.0) * 100.0
        tail_pts += np.where(btc_20d <= -18.0, 5.0, np.where(btc_20d <= -12.0, 3.0, 0.0))
        tail_sig += (-btc_20d).clip(lower=0)
        out["BTC_20D"] = btc_20d
    us_comps["TAIL_LIQ"] = tail_pts
    us_signals["TAIL_LIQ"] = tail_sig

    if "NDX" in panel:
        out["NDX"] = panel["NDX"]

    # 規則原始美股風險分 vs 滾動 IC 自我學習校準美股風險分
    out["raw_us_score"] = (10.0 + us_comps.sum(axis=1)).clip(0, 100).round(1)
    us_weights, us_learn_stats = _causal_rolling_weights(
        us_comps, us_signals, panel.get("SPX"), horizon=20, lookback=180, recalc_step=5,
    )
    out["us_score"] = (10.0 + (us_comps * us_weights).sum(axis=1)).clip(0, 100).round(1)
    out["us_learn_delta"] = (out["us_score"] - out["raw_us_score"]).round(1)

    # 港股風險評分組件與自我學習權重校準
    hk_comps = pd.DataFrame(0.0, index=panel.index, columns=["HK_VOL", "HSI_TREND", "DXY_LIQ"])
    hk_signals: dict[str, pd.Series] = {}

    if "VHSI" in panel and panel["VHSI"].notna().any():
        vhsi = panel["VHSI"]
        hk_comps["HK_VOL"] = np.select([vhsi >= 28, vhsi >= 24, vhsi >= 20], [24.0, 16.0, 8.0], default=0.0)
        hk_signals["HK_VOL"] = vhsi
        out["VHSI"] = vhsi
    elif "HSI" in panel:
        hsi_rv20 = panel["HSI"].pct_change().rolling(20).std() * np.sqrt(252.0) * 100.0
        hk_comps["HK_VOL"] = np.select([hsi_rv20 >= 28, hsi_rv20 >= 24, hsi_rv20 >= 20], [22.0, 14.0, 7.0], default=0.0)
        hk_signals["HK_VOL"] = hsi_rv20
        out["HSI_RV20"] = hsi_rv20

    if "HSI" in panel:
        hsi = panel["HSI"]
        hsi_ma200 = hsi.rolling(200, min_periods=120).mean()
        hsi_ma50 = hsi.rolling(50, min_periods=30).mean()
        hk_comps["HSI_TREND"] = np.where(hsi < hsi_ma200, 18.0, np.where(hsi < hsi_ma50, 8.0, 0.0))
        hk_signals["HSI_TREND"] = -(hsi / hsi_ma200 - 1.0) * 100.0
        out["HSI"] = hsi
        out["HSI_MA200"] = hsi_ma200

    if "DXY" in panel:
        dxy = panel["DXY"]
        dxy_chg20 = (dxy / dxy.shift(20) - 1.0) * 100.0
        hk_comps["DXY_LIQ"] = np.where(dxy >= 106.0, 10.0, np.where(dxy >= 104.0, 5.0, 0.0)) + np.where(dxy_chg20 >= 2.5, 5.0, 0.0)
        hk_signals["DXY_LIQ"] = dxy + dxy_chg20.fillna(0)
        out["DXY"] = dxy
        out["DXY_chg20"] = dxy_chg20

    out["raw_hk_score"] = (out["raw_us_score"] * 0.48 + hk_comps.sum(axis=1)).clip(0, 100).round(1)
    hk_weights, hk_learn_stats = _causal_rolling_weights(
        hk_comps, hk_signals, panel.get("HSI"), horizon=20, lookback=180, recalc_step=5,
    )
    out["hk_score"] = (out["us_score"] * 0.48 + (hk_comps * hk_weights).sum(axis=1)).clip(0, 100).round(1)
    out["hk_learn_delta"] = (out["hk_score"] - out["raw_hk_score"]).round(1)

    out.attrs["us_learn_stats"] = us_learn_stats
    out.attrs["hk_learn_stats"] = hk_learn_stats
    return out


def build_learning_report(hist_df: pd.DataFrame) -> list[dict[str, Any]]:
    """匯出跨資產因子滾動 IC 自我學習權重報告，供前端『自我學習中心』透明展示。"""
    if hist_df is None or hist_df.empty:
        return []

    us_stats = hist_df.attrs.get("us_learn_stats", {})
    hk_stats = hist_df.attrs.get("hk_learn_stats", {})

    meta = [
        ("US10Y", "美股", "10Y 美債水平與急升速度", us_stats),
        ("VIX", "美股", "VIX 恐慌隱含波動率", us_stats),
        ("VIX_TERM", "美股", "VIX / VIX3M 期限倒掛比", us_stats),
        ("VVIX", "美股", "VVIX 尾端期權隱波", us_stats),
        ("CREDIT", "美股", "HYG/IEF 高收益信用利差", us_stats),
        ("BREADTH", "美股", "RSP/SPX 市場內部寬度背離", us_stats),
        ("YC_STEEP", "美股", "10Y-3M 殖利率曲線陡峭化", us_stats),
        ("SOXX_LEAD", "美股", "SOXX 半導體領軍相對強弱", us_stats),
        ("USDJPY", "美股", "USD/JPY 套息交易拆倉壓力", us_stats),
        ("SPX_TREND", "美股", "SPX 200天牛熊趨勢偏離", us_stats),
        ("TAIL_LIQ", "全球", "SKEW 尾端對沖 + BTC 邊際流動性", us_stats),
        ("HK_VOL", "港股", "恒指波動率 (VHSI / 20D RV)", hk_stats),
        ("HSI_TREND", "港股", "恒指 200天牛熊趨勢偏離", hk_stats),
        ("DXY_LIQ", "港股", "DXY 強美元外資流動性壓制", hk_stats),
    ]

    rows: list[dict[str, Any]] = []
    for key, mkt, label, st_dict in meta:
        info = st_dict.get(key, {})
        ic = info.get("ic", np.nan)
        mult = info.get("mult", 1.0)
        hit = info.get("hit_rate", np.nan)
        samples = info.get("samples", 0)

        if mult >= 1.12:
            badge = "🔥 強效自動加權"
            desc = "近 180 日對未來 20D 回撤具顯著領先正相關，系統已自動放大其風險權重"
        elif mult <= 0.90:
            badge = "❄️ 噪音自動降權"
            desc = "近期信號出現鈍化或假陽性偏多，系統已透過貝葉斯收縮自動調降權重"
        else:
            badge = "⚖️ 穩健標準權重"
            desc = "預測力符合長期基準先驗，維持標準風險權重配置"

        rows.append({
            "目標市場": mkt,
            "風險因子模組": label,
            "驗證樣本(日)": samples,
            "180日預測IC": f"{ic:+.3f}" if not np.isnan(ic) else "暖機中",
            "高壓命中率(跌≥4%)": f"{hit:.1f}%" if not np.isnan(hit) else "—",
            "自適應權重倍率": f"{mult:.2f}x",
            "自我學習狀態": badge,
            "實證校準解讀": desc,
        })
    return rows


def compute_risk_calibration_table(
    score_series: pd.Series,
    index_close: pd.Series | None,
    horizon: int = 20,
) -> pd.DataFrame:
    """統計不同風險分數區間在歷史上的『真實回撤發生率與真實平均回撤深度』，驗證模型校準度。"""
    if index_close is None or score_series is None or score_series.empty or len(index_close) < horizon + 30:
        return pd.DataFrame()

    aligned = pd.DataFrame({"score": score_series, "close": index_close}).dropna()
    aligned["fwd_dd"] = _forward_max_drawdown(aligned["close"], horizon=horizon)
    valid = aligned.dropna(subset=["fwd_dd"])
    if valid.empty:
        return pd.DataFrame()

    buckets = [
        ("🟢 0–39 低風險常態", 0.0, 39.99),
        ("🟡 40–59 中度警戒", 40.0, 59.99),
        ("🟠 60–74 中高警戒", 60.0, 74.99),
        ("🔴 75–100 極高危預警", 75.0, 100.01),
    ]
    rows = []
    for name, lo, hi in buckets:
        sub = valid[(valid["score"] >= lo) & (valid["score"] <= hi)]
        cnt = len(sub)
        if cnt == 0:
            rows.append({
                "風險分數區間": name,
                "歷史出現日數": 0,
                "實際回調≥5%比率": "—",
                "實際大跌≥10%比率": "—",
                "實際中位數最大回撤": "—",
                "實際平均最大回撤": "—",
            })
        else:
            dds = sub["fwd_dd"].to_numpy(dtype=float)
            rows.append({
                "風險分數區間": name,
                "歷史出現日數": cnt,
                "實際回調≥5%比率": f"{np.mean(dds <= -5.0) * 100:.1f}%",
                "實際大跌≥10%比率": f"{np.mean(dds <= -10.0) * 100:.1f}%",
                "實際中位數最大回撤": f"{np.median(dds):.2f}%",
                "實際平均最大回撤": f"{np.mean(dds):.2f}%",
            })
    return pd.DataFrame(rows)


def forecast_drawdown_risk(
    score: float,
    score_series: pd.Series,
    index_close: pd.Series | None,
    horizon: int = 20,
) -> dict[str, Any]:
    """
    結合「歷史同風險區間實證回撤分佈」與「結構化基礎先驗模型」，
    預測未來 20 個交易日股市回調 >=5% / >=10% 機率與潛在回調深度區間。
    """
    prior_prob_5 = float(100.0 / (1.0 + np.exp(-(score - 48.0) / 11.0)))
    prior_prob_10 = float(100.0 / (1.0 + np.exp(-(score - 68.0) / 10.0)))
    prior_median_dd = -1.5 - (score / 100.0) * 7.5
    prior_p75_dd = -3.0 - (score / 100.0) * 13.0

    sample_count = 0
    emp_prob_5 = np.nan
    emp_prob_10 = np.nan
    emp_median_dd = np.nan
    emp_p75_dd = np.nan
    emp_worst_dd = np.nan

    if index_close is not None and len(index_close) > horizon + 30 and not score_series.empty:
        aligned = pd.DataFrame({"score": score_series, "close": index_close}).dropna()
        if len(aligned) > horizon + 20:
            aligned["fwd_dd"] = _forward_max_drawdown(aligned["close"], horizon=horizon)
            valid = aligned.dropna(subset=["fwd_dd"])

            matched = valid[(valid["score"] >= score - 12) & (valid["score"] <= score + 12)]
            if len(matched) < 15:
                matched = valid[(valid["score"] >= score - 18) & (valid["score"] <= score + 18)]

            sample_count = int(len(matched))
            if sample_count >= 10:
                dds = matched["fwd_dd"].to_numpy(dtype=float)
                emp_prob_5 = float(np.mean(dds <= -5.0) * 100.0)
                emp_prob_10 = float(np.mean(dds <= -10.0) * 100.0)
                emp_median_dd = float(np.percentile(dds, 50))
                emp_p75_dd = float(np.percentile(dds, 25))
                emp_worst_dd = float(np.min(dds))

    if sample_count >= 10:
        w_emp = min(0.75, sample_count / 60.0)
        prob_5 = w_emp * emp_prob_5 + (1.0 - w_emp) * prior_prob_5
        prob_10 = w_emp * emp_prob_10 + (1.0 - w_emp) * prior_prob_10
        median_dd = w_emp * emp_median_dd + (1.0 - w_emp) * prior_median_dd
        p75_dd = w_emp * emp_p75_dd + (1.0 - w_emp) * prior_p75_dd
        calibration_note = f"歷史相似風險區間 ({sample_count} 個交易日) 實證校準 + Rolling IC 自適應加權"
    else:
        prob_5, prob_10 = prior_prob_5, prior_prob_10
        median_dd, p75_dd = prior_median_dd, prior_prior_p75 if False else prior_p75_dd
        calibration_note = "結構化跨資產壓力先驗模型 (歷史極端樣本不足)"

    p75_dd = min(p75_dd, median_dd - 1.0)

    if score >= 75:
        stance = "🛑 極端防禦：建議總倉位壓縮至 ≤30%，暫停左側撈底，配置現金/短期國債或指數對沖"
    elif score >= 60:
        stance = "🟠 謹慎防守：建議總倉位 ≤55%，嚴格執行止損，僅小注參與 V3 右側強確認標的"
    elif score >= 40:
        stance = "🟡 中性警戒：控制單筆風險 ≤1%，保留 25-30% 現金應對宏觀事件波動"
    else:
        stance = "🟢 常態進攻：系統性崩盤風險偏低，可依 V3 評分與 TSPR 支持位正常分注佈局"

    return {
        "prob_pullback_5": round(float(np.clip(prob_5, 1.0, 95.0)), 1),
        "prob_pullback_10": round(float(np.clip(prob_10, 0.5, 85.0)), 1),
        "expected_median_dd": round(float(median_dd), 1),
        "expected_stress_dd": round(float(p75_dd), 1),
        "historical_worst_dd": round(float(emp_worst_dd), 1) if not np.isnan(emp_worst_dd) else None,
        "sample_count": sample_count,
        "calibration_note": calibration_note,
        "stance": stance,
    }


def build_factor_impact_rows(hist_df: pd.DataFrame) -> list[dict[str, Any]]:
    """
    拆解每個核心宏觀與市場內部結構因子的當前數值、近期變化、自適應學習倍率、風險貢獻與傳導機制。
    """
    if hist_df is None or hist_df.empty:
        return []

    last = hist_df.iloc[-1]
    us_stats = hist_df.attrs.get("us_learn_stats", {})
    hk_stats = hist_df.attrs.get("hk_learn_stats", {})
    rows: list[dict[str, Any]] = []

    def _chg(col: str, days: int = 5) -> float:
        if col not in hist_df or len(hist_df) <= days:
            return np.nan
        prev = hist_df[col].iloc[-1 - days]
        curr = hist_df[col].iloc[-1]
        if pd.isna(prev) or pd.isna(curr) or prev == 0:
            return np.nan
        return float((curr / prev - 1.0) * 100.0)

    def _mult_tag(st_map: dict, key: str, raw_pts: float) -> tuple[float, str]:
        m = float(st_map.get(key, {}).get("mult", 1.0))
        adj = round(raw_pts * m, 1)
        return adj, f"+{adj:.1f} 分 ({m:.2f}x)"

    # 1. US10Y
    if "US10Y" in hist_df and not pd.isna(last.get("US10Y")):
        v = float(last["US10Y"])
        c20 = float(last.get("US10Y_chg20", np.nan))
        pts = (18 if v >= 5.15 else (12 if v >= 4.85 else (5 if v >= 4.50 else 0))) + (
            7 if (not np.isnan(c20) and c20 >= 0.40) else (4 if (not np.isnan(c20) and c20 >= 0.25) else 0)
        )
        adj, contrib = _mult_tag(us_stats, "US10Y", pts)
        rows.append({
            "核心因子": "10Y 美債孳息率",
            "最新數值": f"{v:.2f}%",
            "近期變化": f"20日 {c20:+.2f}%" if not np.isnan(c20) else "—",
            "學習後貢獻": contrib,
            "狀態": "🔴 高危" if adj >= 15 else ("🟠 警戒" if adj >= 5 else "🟢 正常"),
            "對股市的傳導機制與影響": "無風險折現率基準。突破 4.85%-5.15% 或 20 日急升 ≥25bps 時，直接壓縮科技股估值並觸發股債雙殺。",
        })

    # 2. 10Y-3M 殖利率曲線斜率
    if "YC_SPREAD" in hist_df and not pd.isna(last.get("YC_SPREAD")):
        v = float(last["YC_SPREAD"])
        c20 = float(last.get("YC_CHG20", np.nan))
        pts = 9 if (not np.isnan(c20) and c20 >= 0.45) else (5 if (not np.isnan(c20) and c20 >= 0.30) else (4 if v <= -0.75 else 0))
        adj, contrib = _mult_tag(us_stats, "YC_STEEP", pts)
        rows.append({
            "核心因子": "10Y-3M 美債殖利率曲線",
            "最新數值": f"{v:+.2f}%",
            "近期變化": f"20日斜率 {c20:+.2f}%" if not np.isnan(c20) else "—",
            "學習後貢獻": contrib,
            "狀態": "🔴 急速陡峭化" if (not np.isnan(c20) and c20 >= 0.30) else ("🟡 深度倒掛" if v <= -0.50 else "🟢 平穩"),
            "對股市的傳導機制與影響": "歷史上衰退型熊市往往爆發於曲線從倒掛『急速轉正陡峭化 (Bull Steepening)』階段，而非倒掛初期。",
        })

    # 3. VIX
    if "VIX" in hist_df and not pd.isna(last.get("VIX")):
        v = float(last["VIX"])
        c5 = _chg("VIX", 5)
        pts = 20 if v >= 30 else (14 if v >= 25 else (7 if v >= 20 else 0))
        adj, contrib = _mult_tag(us_stats, "VIX", pts)
        rows.append({
            "核心因子": "VIX 恐慌指數",
            "最新數值": f"{v:.2f}",
            "近期變化": f"5日 {c5:+.1f}%" if not np.isnan(c5) else "—",
            "學習後貢獻": contrib,
            "狀態": "🔴 恐慌" if adj >= 14 else ("🟡 警戒" if adj > 0 else "🟢 正常"),
            "對股市的傳導機制與影響": "反映標普 30 日隱波。VIX > 25 會觸發目標波動率基金 (Vol-Control) 及 CTA 演算法強制減倉。",
        })

    # 4. VIX/VIX3M
    if "VIX_RATIO" in hist_df and not pd.isna(last.get("VIX_RATIO")):
        v = float(last["VIX_RATIO"])
        pts = 15 if v >= 1.05 else (11 if v >= 1.00 else (5 if v >= 0.94 else 0))
        _, contrib = _mult_tag(us_stats, "VIX_TERM", pts)
        rows.append({
            "核心因子": "VIX / VIX3M 期限比",
            "最新數值": f"{v:.3f}",
            "近期變化": "紅線 ≥ 1.00",
            "學習後貢獻": contrib,
            "狀態": "🔴 倒掛" if v >= 1.00 else ("🟡 趨平" if v >= 0.94 else "🟢 正常(Contango)"),
            "對股市的傳導機制與影響": "機構短線避險指標。≥1.00 倒掛代表資金不計代價搶買近月 Put，通常對應急跌主殺段。",
        })

    # 5. 市場寬度 RSP/SPX
    if "BREADTH_20D" in hist_df and not pd.isna(last.get("BREADTH_20D")):
        v = float(last["BREADTH_20D"])
        pts = 11 if v <= -3.5 else (8 if v <= -2.0 else 0)
        _, contrib = _mult_tag(us_stats, "BREADTH", pts)
        rows.append({
            "核心因子": "RSP/SPX 市場內部寬度",
            "最新數值": f"{v:+.2f}%",
            "近期變化": "20日等權vs市值",
            "學習後貢獻": contrib,
            "狀態": "🔴 寬度撕裂" if v <= -3.0 else ("🟡 權重獨強" if v <= -1.8 else "🟢 健康的廣度"),
            "對股市的傳導機制與影響": "捕捉『少數巨頭撐指數、多數個股暗中破底』的頂背離結構，為大盤補跌的重要領先信號。",
        })

    # 6. 半導體領軍 SOXX/SPX
    if "SOXX_REL20" in hist_df and not pd.isna(last.get("SOXX_REL20")):
        v = float(last["SOXX_REL20"])
        pts = 8 if v <= -7.0 else (4 if v <= -4.5 else 0)
        _, contrib = _mult_tag(us_stats, "SOXX_LEAD", pts)
        rows.append({
            "核心因子": "SOXX/SPX 半導體領先度",
            "最新數值": f"{v:+.2f}%",
            "近期變化": "20日相對大盤",
            "學習後貢獻": contrib,
            "狀態": "🟠 領軍失速" if v <= -4.5 else "🟢 動能正常",
            "對股市的傳導機制與影響": "半導體為本輪 AI 週期最高 Beta 核心引擎；若連續跑輸標普逾 5%，往往預告科技權重股即將回調。",
        })

    # 7. HYG/IEF 信用利差代理
    if "CREDIT_20D" in hist_df and not pd.isna(last.get("CREDIT_20D")):
        v = float(last["CREDIT_20D"])
        pts = 15 if v <= -3.0 else (10 if v <= -2.0 else (5 if v <= -1.0 else 0))
        adj, contrib = _mult_tag(us_stats, "CREDIT", pts)
        rows.append({
            "核心因子": "HYG/IEF 高收益信用代理",
            "最新數值": f"{v:+.2f}%",
            "近期變化": "20日相對回報",
            "學習後貢獻": contrib,
            "狀態": "🔴 信用收緊" if adj >= 10 else ("🟡 走弱" if adj > 0 else "🟢 穩定"),
            "對股市的傳導機制與影響": "垃圾債跑輸國債代表企業融資利差擴大，債市聰明錢通常比股市更早嗅出流動性與違約壓力。",
        })

    # 8. USD/JPY
    if "USDJPY" in hist_df and not pd.isna(last.get("USDJPY")):
        v = float(last["USDJPY"])
        c10 = float(last.get("USDJPY_chg10", np.nan))
        pts = max(
            8 if v >= 160.0 else (4 if v >= 156.0 else 0),
            10 if (not np.isnan(c10) and c10 <= -3.0) else (5 if (not np.isnan(c10) and c10 <= -2.0) else 0),
        )
        adj, contrib = _mult_tag(us_stats, "USDJPY", pts)
        rows.append({
            "核心因子": "USD/JPY 日圓套息",
            "最新數值": f"{v:.2f}",
            "近期變化": f"10日 {c10:+.2f}%" if not np.isnan(c10) else "—",
            "學習後貢獻": contrib,
            "狀態": "🔴 拆倉/干預高危" if adj >= 8 else ("🟡 警戒" if adj > 0 else "🟢 正常"),
            "對股市的傳導機制與影響": "≥160 觸發干預警戒；10日急跌 ≤-2%（日圓急升）則引發全球套息交易去槓桿平倉，抽乾科技股流動性。",
        })

    # 9. SKEW / BTC 邊際流動性
    if "BTC_20D" in hist_df and not pd.isna(last.get("BTC_20D")):
        v = float(last["BTC_20D"])
        skew_v = float(last["SKEW"]) if "SKEW" in hist_df and not pd.isna(last.get("SKEW")) else np.nan
        pts = (5 if v <= -18.0 else (3 if v <= -12.0 else 0)) + (4 if (not np.isnan(skew_v) and skew_v >= 150) else (2 if (not np.isnan(skew_v) and skew_v >= 142) else 0))
        _, contrib = _mult_tag(us_stats, "TAIL_LIQ", pts)
        skew_str = f" ｜ SKEW {skew_v:.1f}" if not np.isnan(skew_v) else ""
        rows.append({
            "核心因子": "BTC 邊際流動性 & SKEW",
            "最新數值": f"BTC 20D {v:+.1f}%",
            "近期變化": f"尾端指標{skew_str}",
            "學習後貢獻": contrib,
            "狀態": "🟠 流動性退潮" if pts >= 4 else "🟢 正常",
            "對股市的傳導機制與影響": "BTC 對全球美元邊際流動性最敏感，常領先納指反映風險偏好收縮；SKEW ≥150 則反映機構大舉買入黑天鵝保護。",
        })

    # 10. DXY 美元指數
    if "DXY" in hist_df and not pd.isna(last.get("DXY")):
        v = float(last["DXY"])
        c20 = float(last.get("DXY_chg20", np.nan))
        pts = (10 if v >= 106.0 else (5 if v >= 104.0 else 0)) + (5 if (not np.isnan(c20) and c20 >= 2.5) else 0)
        adj, contrib = _mult_tag(hk_stats, "DXY_LIQ", pts)
        rows.append({
            "核心因子": "DXY 美元指數 (影響港股)",
            "最新數值": f"{v:.2f}",
            "近期變化": f"20日 {c20:+.2f}%" if not np.isnan(c20) else "—",
            "學習後貢獻": contrib,
            "狀態": "🟠 強美元壓制" if adj >= 10 else ("🟡 偏強" if adj > 0 else "🟢 溫和"),
            "對股市的傳導機制與影響": "全球流動性總閥門。強美元直接引發港股與新興市場外資撤離並壓抑人民幣匯率與中資股估值。",
        })

    # 11. 恒指波幅 (VHSI 或 20D RV)
    if "VHSI" in hist_df and not pd.isna(last.get("VHSI")):
        v = float(last["VHSI"])
        c5 = _chg("VHSI", 5)
        pts = 24 if v >= 28 else (16 if v >= 24 else (8 if v >= 20 else 0))
        adj, contrib = _mult_tag(hk_stats, "HK_VOL", pts)
        rows.append({
            "核心因子": "VHSI 恒指波幅指數",
            "最新數值": f"{v:.2f}",
            "近期變化": f"5日 {c5:+.1f}%" if not np.isnan(c5) else "—",
            "學習後貢獻": contrib,
            "狀態": "🔴 港股恐慌" if adj >= 15 else ("🟡 警戒" if adj > 0 else "🟢 正常"),
            "對股市的傳導機制與影響": "港股期權避險情緒指標。≥24 代表對沖成本急升，易伴隨跳空低開與流動性折讓。",
        })
    elif "HSI_RV20" in hist_df and not pd.isna(last.get("HSI_RV20")):
        v = float(last["HSI_RV20"])
        c5 = _chg("HSI_RV20", 5)
        pts = 22 if v >= 28 else (14 if v >= 24 else (7 if v >= 20 else 0))
        adj, contrib = _mult_tag(hk_stats, "HK_VOL", pts)
        rows.append({
            "核心因子": "HSI 20日已實現波幅 (VHSI代理)",
            "最新數值": f"{v:.1f}%",
            "近期變化": f"5日 {c5:+.1f}%" if not np.isnan(c5) else "—",
            "學習後貢獻": contrib,
            "狀態": "🔴 港股高波" if adj >= 14 else ("🟡 偏高" if adj > 0 else "🟢 正常"),
            "對股市的傳導機制與影響": "以恒指年化 20 日實際波幅自動補位停報之 ^VHSI；≥24% 代表港股波動擴散、短線急殺風險升高。",
        })

    # 12. SPX & HSI vs MA200
    for idx_col, ma_col, st_map, st_key, label, pts_full, impact in [
        ("SPX", "SPX_MA200", us_stats, "SPX_TREND", "標普500 vs 200天線", 11, "機構牛熊分水嶺。跌破後長線趨勢基金轉為淨賣方，市場由逢低買入切換為反彈減倉。"),
        ("HSI", "HSI_MA200", hk_stats, "HSI_TREND", "恒生指數 vs 200天線", 18, "港股長期牛熊線。位於其下方代表權重股仍處弱勢消耗期，反彈易受上方套牢盤壓制。"),
    ]:
        if idx_col in hist_df and ma_col in hist_df and not pd.isna(last.get(idx_col)) and not pd.isna(last.get(ma_col)):
            px, ma = float(last[idx_col]), float(last[ma_col])
            dist = (px / ma - 1.0) * 100.0
            below = px < ma
            _, contrib = _mult_tag(st_map, st_key, pts_full if below else 0)
            rows.append({
                "核心因子": label,
                "最新數值": f"{px:,.1f}",
                "近期變化": f"距MA200 {dist:+.1f}%",
                "學習後貢獻": contrib,
                "狀態": "🟠 跌破200MA" if below else "🟢 站穩200MA",
                "對股市的傳導機制與影響": impact,
            })

    return rows
