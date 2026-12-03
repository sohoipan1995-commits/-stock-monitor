from __future__ import annotations

from dataclasses import dataclass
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


def _normalize_us10y(s: pd.Series) -> pd.Series:
    if s.empty:
        return s
    return s.where(s <= 20, s / 10.0)


def build_macro_panel(macro_by_key: dict[str, pd.DataFrame | None]) -> pd.DataFrame:
    """將各宏觀資產收市價對齊為統一交易日序列 (往前填充最多3日以對齊美港假期差異)。"""
    series_map: dict[str, pd.Series] = {}
    for key, df in macro_by_key.items():
        s = _extract_close(df)
        if s is not None and not s.empty:
            if key == "US10Y":
                s = _normalize_us10y(s)
            series_map[key] = s

    if not series_map:
        return pd.DataFrame()

    panel = pd.DataFrame(series_map).sort_index()
    # 使用 SPX 或所有日期的聯集作為基準，並限制 ffill(limit=3) 避免長期停牌污染
    panel = panel.ffill(limit=3)
    return panel


def compute_historical_risk_series(panel: pd.DataFrame) -> pd.DataFrame:
    """
    計算每日歷史美股/港股大跌風險評分 (0-100) 與關鍵衍生指標序列，
    用於走勢對比與歷史回撤機率/深度校準。
    """
    if panel is None or panel.empty:
        return pd.DataFrame()

    out = pd.DataFrame(index=panel.index)
    out["us_score"] = 10.0  # 基礎底分

    # 1. 10Y 美債孳息率 (水平 + 20日急升速度)
    if "US10Y" in panel:
        y10 = panel["US10Y"]
        y10_chg20 = y10.diff(20)
        pts_lvl = np.select(
            [y10 >= 5.15, y10 >= 4.85, y10 >= 4.50],
            [20.0, 13.0, 6.0],
            default=0.0,
        )
        pts_vel = np.select(
            [y10_chg20 >= 0.40, y10_chg20 >= 0.25],
            [8.0, 4.0],
            default=0.0,
        )
        out["us_score"] += pts_lvl + pts_vel
        out["US10Y"] = y10
        out["US10Y_chg20"] = y10_chg20

    # 2. VIX 恐慌指數
    if "VIX" in panel:
        vix = panel["VIX"]
        pts_vix = np.select(
            [vix >= 30, vix >= 25, vix >= 20],
            [22.0, 15.0, 8.0],
            default=0.0,
        )
        out["us_score"] += pts_vix
        out["VIX"] = vix

    # 3. VIX / VIX3M 期限結構倒掛
    if "VIX" in panel and "VIX3M" in panel:
        ratio = panel["VIX"] / panel["VIX3M"].replace(0, np.nan)
        pts_term = np.select(
            [ratio >= 1.05, ratio >= 1.00, ratio >= 0.94],
            [16.0, 12.0, 5.0],
            default=0.0,
        )
        out["us_score"] += pts_term
        out["VIX_RATIO"] = ratio

    # 4. VVIX 尾端波動率
    if "VVIX" in panel:
        vvix = panel["VVIX"]
        pts_vvix = np.select(
            [vvix >= 115, vvix >= 102],
            [10.0, 5.0],
            default=0.0,
        )
        out["us_score"] += pts_vvix
        out["VVIX"] = vvix

    # 5. HYG/IEF 20日信用利差代理
    if "HYG" in panel and "IEF" in panel:
        credit_20d = ((panel["HYG"] / panel["HYG"].shift(20)) / (panel["IEF"] / panel["IEF"].shift(20)) - 1.0) * 100.0
        pts_cred = np.select(
            [credit_20d <= -3.0, credit_20d <= -2.0, credit_20d <= -1.0],
            [16.0, 11.0, 5.0],
            default=0.0,
        )
        out["us_score"] += pts_cred
        out["CREDIT_20D"] = credit_20d

    # 6. USD/JPY 干預紅線 + 10日急跌 (日圓套息拆倉)
    if "USDJPY" in panel:
        jpy = panel["USDJPY"]
        jpy_chg10 = (jpy / jpy.shift(10) - 1.0) * 100.0
        pts_jpy = np.where(jpy >= 160.0, 8.0, np.where(jpy >= 156.0, 4.0, 0.0))
        pts_unwind = np.where(jpy_chg10 <= -3.0, 10.0, np.where(jpy_chg10 <= -2.0, 5.0, 0.0))
        out["us_score"] += np.maximum(pts_jpy, pts_unwind)
        out["USDJPY"] = jpy
        out["USDJPY_chg10"] = jpy_chg10

    # 7. SPX 跌破 200 天牛熊線 / 50 天線
    if "SPX" in panel:
        spx = panel["SPX"]
        ma200 = spx.rolling(200, min_periods=120).mean()
        ma50 = spx.rolling(50, min_periods=30).mean()
        pts_spx = np.where(spx < ma200, 12.0, np.where(spx < ma50, 5.0, 0.0))
        out["us_score"] += pts_spx
        out["SPX"] = spx
        out["SPX_MA200"] = ma200

    if "NDX" in panel:
        out["NDX"] = panel["NDX"]

    # 8. SKEW (可選尾端保護指標)
    if "SKEW" in panel:
        skew = panel["SKEW"]
        out["us_score"] += np.where(skew >= 150, 5.0, np.where(skew >= 140, 2.0, 0.0))
        out["SKEW"] = skew

    out["us_score"] = out["us_score"].clip(0, 100).round(1)

    # 港股風險評分：外圍風險傳導 (50%) + VHSI(或HSI 20D實現波幅代理) + HSI 均線 + DXY 流動性壓制
    out["hk_score"] = out["us_score"] * 0.50
    if "VHSI" in panel and panel["VHSI"].notna().any():
        vhsi = panel["VHSI"]
        out["hk_score"] += np.select(
            [vhsi >= 28, vhsi >= 24, vhsi >= 20],
            [24.0, 16.0, 8.0],
            default=0.0,
        )
        out["VHSI"] = vhsi
    elif "HSI" in panel:
        hsi_rv20 = panel["HSI"].pct_change().rolling(20).std() * np.sqrt(252.0) * 100.0
        out["hk_score"] += np.select(
            [hsi_rv20 >= 28, hsi_rv20 >= 24, hsi_rv20 >= 20],
            [22.0, 14.0, 7.0],
            default=0.0,
        )
        out["HSI_RV20"] = hsi_rv20

    if "HSI" in panel:
        hsi = panel["HSI"]
        hsi_ma200 = hsi.rolling(200, min_periods=120).mean()
        hsi_ma50 = hsi.rolling(50, min_periods=30).mean()
        out["hk_score"] += np.where(hsi < hsi_ma200, 18.0, np.where(hsi < hsi_ma50, 8.0, 0.0))
        out["HSI"] = hsi
        out["HSI_MA200"] = hsi_ma200

    if "DXY" in panel:
        dxy = panel["DXY"]
        dxy_chg20 = (dxy / dxy.shift(20) - 1.0) * 100.0
        out["hk_score"] += np.where(dxy >= 106.0, 10.0, np.where(dxy >= 104.0, 5.0, 0.0))
        out["hk_score"] += np.where(dxy_chg20 >= 2.5, 5.0, 0.0)
        out["DXY"] = dxy
        out["DXY_chg20"] = dxy_chg20

    out["hk_score"] = out["hk_score"].clip(0, 100).round(1)
    return out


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
            dd[i] = (future_min / base - 1.0) * 100.0
    return pd.Series(dd, index=close.index)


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
    # 結構化先驗模型 (確保極端高分即使近期樣本少仍有合理單調遞增風險評估)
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

            # 尋找歷史相似風險分數樣本 (±12分；若不足15筆則擴大至 ±18分)
            matched = valid[(valid["score"] >= score - 12) & (valid["score"] <= score + 12)]
            if len(matched) < 15:
                matched = valid[(valid["score"] >= score - 18) & (valid["score"] <= score + 18)]

            sample_count = int(len(matched))
            if sample_count >= 10:
                dds = matched["fwd_dd"].to_numpy(dtype=float)
                emp_prob_5 = float(np.mean(dds <= -5.0) * 100.0)
                emp_prob_10 = float(np.mean(dds <= -10.0) * 100.0)
                emp_median_dd = float(np.percentile(dds, 50))
                emp_p75_dd = float(np.percentile(dds, 25))  # 25分位代表較深回撤 (更負)
                emp_worst_dd = float(np.min(dds))

    # 依樣本數動態加權融合實證分佈與結構先驗 (樣本越多越接近實證)
    if sample_count >= 10:
        w_emp = min(0.75, sample_count / 60.0)
        prob_5 = w_emp * emp_prob_5 + (1.0 - w_emp) * prior_prob_5
        prob_10 = w_emp * emp_prob_10 + (1.0 - w_emp) * prior_prob_10
        median_dd = w_emp * emp_median_dd + (1.0 - w_emp) * prior_median_dd
        p75_dd = w_emp * emp_p75_dd + (1.0 - w_emp) * prior_p75_dd
        calibration_note = f"歷史相似風險區間 ({sample_count} 個交易日) 實證校準 + 結構先驗融合"
    else:
        prob_5, prob_10 = prior_prob_5, prior_prob_10
        median_dd, p75_dd = prior_median_dd, prior_p75_dd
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
    拆解每個核心宏觀因子的當前數值、近期變化、風險貢獻、狀態與「對股市的具體傳導影響」。
    """
    if hist_df is None or hist_df.empty:
        return []

    last = hist_df.iloc[-1]
    rows: list[dict[str, Any]] = []

    def _chg(col: str, days: int = 5) -> float:
        if col not in hist_df or len(hist_df) <= days:
            return np.nan
        prev = hist_df[col].iloc[-1 - days]
        curr = hist_df[col].iloc[-1]
        if pd.isna(prev) or pd.isna(curr) or prev == 0:
            return np.nan
        return float((curr / prev - 1.0) * 100.0)

    # 1. US10Y
    if "US10Y" in hist_df and not pd.isna(last.get("US10Y")):
        v = float(last["US10Y"])
        c20 = float(last.get("US10Y_chg20", np.nan))
        pts = (20 if v >= 5.15 else (13 if v >= 4.85 else (6 if v >= 4.50 else 0))) + (
            8 if (not np.isnan(c20) and c20 >= 0.40) else (4 if (not np.isnan(c20) and c20 >= 0.25) else 0)
        )
        status = "🔴 高危" if pts >= 15 else ("🟠 警戒" if pts >= 6 else "🟢 正常")
        rows.append({
            "核心因子": "10Y 美債孳息率",
            "最新數值": f"{v:.2f}%",
            "近期變化": f"20日 {c20:+.2f}%" if not np.isnan(c20) else "—",
            "風險貢獻": f"+{pts} 分",
            "狀態": status,
            "對股市的傳導機制與影響": "無風險折現率基準。突破 4.85%-5.15% 或 20 日急升 ≥25bps 時，會直接壓縮納指/高估值科技股 PE，引發股債雙殺。",
        })

    # 2. VIX
    if "VIX" in hist_df and not pd.isna(last.get("VIX")):
        v = float(last["VIX"])
        c5 = _chg("VIX", 5)
        pts = 22 if v >= 30 else (15 if v >= 25 else (8 if v >= 20 else 0))
        status = "🔴 恐慌" if pts >= 15 else ("🟡 警戒" if pts > 0 else "🟢 正常")
        rows.append({
            "核心因子": "VIX 恐慌指數",
            "最新數值": f"{v:.2f}",
            "近期變化": f"5日 {c5:+.1f}%" if not np.isnan(c5) else "—",
            "風險貢獻": f"+{pts} 分",
            "狀態": status,
            "對股市的傳導機制與影響": "反映標普未來 30 日隱含波動。VIX > 25 會觸發目標波動率基金 (Vol-Control) 及 CTA 被動減倉，放大日內跌勢。",
        })

    # 3. VIX/VIX3M
    if "VIX_RATIO" in hist_df and not pd.isna(last.get("VIX_RATIO")):
        v = float(last["VIX_RATIO"])
        pts = 16 if v >= 1.05 else (12 if v >= 1.00 else (5 if v >= 0.94 else 0))
        status = "🔴 倒掛" if v >= 1.00 else ("🟡 趨平" if v >= 0.94 else "🟢 正常(Contango)")
        rows.append({
            "核心因子": "VIX / VIX3M 期限比",
            "最新數值": f"{v:.3f}",
            "近期變化": "紅線 ≥ 1.00",
            "風險貢獻": f"+{pts} 分",
            "狀態": status,
            "對股市的傳導機制與影響": "機構短期避險情緒指標。一旦 ≥1.00 形成倒掛，代表市場正不計成本搶購近端看跌期權，往往對應主跌段或急殺窗口。",
        })

    # 4. VVIX
    if "VVIX" in hist_df and not pd.isna(last.get("VVIX")):
        v = float(last["VVIX"])
        c5 = _chg("VVIX", 5)
        pts = 10 if v >= 115 else (5 if v >= 102 else 0)
        status = "🔴 尾端高危" if pts >= 10 else ("🟡 升溫" if pts > 0 else "🟢 正常")
        rows.append({
            "核心因子": "VVIX (恐慌的波動)",
            "最新數值": f"{v:.1f}",
            "近期變化": f"5日 {c5:+.1f}%" if not np.isnan(c5) else "—",
            "風險貢獻": f"+{pts} 分",
            "狀態": status,
            "對股市的傳導機制與影響": "衡量 VIX 期權隱波。VVIX > 105 往往領先 VIX 本身飆升，暗示大戶正在為黑天鵝或流動性閃崩定價。",
        })

    # 5. HYG/IEF 信用利差代理
    if "CREDIT_20D" in hist_df and not pd.isna(last.get("CREDIT_20D")):
        v = float(last["CREDIT_20D"])
        pts = 16 if v <= -3.0 else (11 if v <= -2.0 else (5 if v <= -1.0 else 0))
        status = "🔴 信用收緊" if pts >= 11 else ("🟡 走弱" if pts > 0 else "🟢 穩定")
        rows.append({
            "核心因子": "HYG/IEF 高收益信用代理",
            "最新數值": f"{v:+.2f}%",
            "近期變化": "20日相對回報",
            "風險貢獻": f"+{pts} 分",
            "狀態": status,
            "對股市的傳導機制與影響": "高收益債相對國債跑輸代表信用利差擴大、融資環境惡化。信用市場通常比股市更早反應企業違約與衰退壓力。",
        })

    # 6. USD/JPY
    if "USDJPY" in hist_df and not pd.isna(last.get("USDJPY")):
        v = float(last["USDJPY"])
        c10 = float(last.get("USDJPY_chg10", np.nan))
        pts_jpy = 8 if v >= 160.0 else (4 if v >= 156.0 else 0)
        pts_unw = 10 if (not np.isnan(c10) and c10 <= -3.0) else (5 if (not np.isnan(c10) and c10 <= -2.0) else 0)
        pts = max(pts_jpy, pts_unw)
        status = "🔴 拆倉/干預高危" if pts >= 8 else ("🟡 警戒" if pts > 0 else "🟢 正常")
        rows.append({
            "核心因子": "USD/JPY 日圓套息",
            "最新數值": f"{v:.2f}",
            "近期變化": f"10日 {c10:+.2f}%" if not np.isnan(c10) else "—",
            "風險貢獻": f"+{pts} 分",
            "狀態": status,
            "對股市的傳導機制與影響": "雙向風險：≥160 觸發日央行干預；若 10 日急跌 ≤-2%（日圓急升）則引發全球套息交易強制平倉，直接抽乾美股科技股流動性。",
        })

    # 7. DXY 美元指數
    if "DXY" in hist_df and not pd.isna(last.get("DXY")):
        v = float(last["DXY"])
        c20 = float(last.get("DXY_chg20", np.nan))
        pts = (10 if v >= 106.0 else (5 if v >= 104.0 else 0)) + (5 if (not np.isnan(c20) and c20 >= 2.5) else 0)
        status = "🟠 強美元壓制" if pts >= 10 else ("🟡 偏強" if pts > 0 else "🟢 溫和")
        rows.append({
            "核心因子": "DXY 美元指數 (影響港股)",
            "最新數值": f"{v:.2f}",
            "近期變化": f"20日 {c20:+.2f}%" if not np.isnan(c20) else "—",
            "風險貢獻": f"+{pts} 分",
            "狀態": status,
            "對股市的傳導機制與影響": "全球美元流動性總閘門。強美元會壓低跨國企業海外盈利折算，並直接造成港股與新興市場外資流出。",
        })

    # 8. VHSI 恒指波幅 (或 HSI 20D 已實現波動率代理)
    if "VHSI" in hist_df and not pd.isna(last.get("VHSI")):
        v = float(last["VHSI"])
        c5 = _chg("VHSI", 5)
        pts = 24 if v >= 28 else (16 if v >= 24 else (8 if v >= 20 else 0))
        status = "🔴 港股恐慌" if pts >= 16 else ("🟡 警戒" if pts > 0 else "🟢 正常")
        rows.append({
            "核心因子": "VHSI 恒指波幅指數",
            "最新數值": f"{v:.2f}",
            "近期變化": f"5日 {c5:+.1f}%" if not np.isnan(c5) else "—",
            "風險貢獻": f"+{pts} 分",
            "狀態": status,
            "對股市的傳導機制與影響": "港股本地恐慌定價指標。≥24 代表恒指期權避險需求急升，港股容易出現跳空低開與流動性折讓。",
        })
    elif "HSI_RV20" in hist_df and not pd.isna(last.get("HSI_RV20")):
        v = float(last["HSI_RV20"])
        c5 = _chg("HSI_RV20", 5)
        pts = 22 if v >= 28 else (14 if v >= 24 else (7 if v >= 20 else 0))
        status = "🔴 港股高波" if pts >= 14 else ("🟡 偏高" if pts > 0 else "🟢 正常")
        rows.append({
            "核心因子": "HSI 20日已實現波幅 (VHSI代理)",
            "最新數值": f"{v:.1f}%",
            "近期變化": f"5日 {c5:+.1f}%" if not np.isnan(c5) else "—",
            "風險貢獻": f"+{pts} 分",
            "狀態": status,
            "對股市的傳導機制與影響": "因 Yahoo 暫停 ^VHSI 報價，改以恒指年化 20 日實際波幅代理。≥24% 代表港股波動擴散、容易出現跳空與資金撤離。",
        })

    # 8b. SKEW 黑天鵝尾端偏度
    if "SKEW" in hist_df and not pd.isna(last.get("SKEW")):
        v = float(last["SKEW"])
        c5 = _chg("SKEW", 5)
        pts = 5 if v >= 150 else (2 if v >= 140 else 0)
        status = "🟠 尾端對沖升溫" if pts >= 5 else ("🟡 偏高" if pts > 0 else "🟢 正常")
        rows.append({
            "核心因子": "CBOE SKEW 黑天鵝指數",
            "最新數值": f"{v:.1f}",
            "近期變化": f"5日 {c5:+.1f}%" if not np.isnan(c5) else "—",
            "風險貢獻": f"+{pts} 分",
            "狀態": status,
            "對股市的傳導機制與影響": "衡量機構買入標普深度價外看跌期權 (Tail Hedge) 的擁擠度；≥145-150 代表大資金防範突發黑天鵝急跌。",
        })

    # 9. SPX & HSI vs MA200
    for idx_col, ma_col, label, pts_full, impact in [
        ("SPX", "SPX_MA200", "標普500 vs 200天線", 12, "機構牛熊分水嶺。跌破後趨勢基金轉為淨賣方，市場從『逢低買入』切換至『反彈減倉』結構。"),
        ("HSI", "HSI_MA200", "恒生指數 vs 200天線", 18, "港股長期趨勢線。位於其下方代表中資權重股仍處弱勢消耗期，反彈易受制於套牢盤拋壓。"),
    ]:
        if idx_col in hist_df and ma_col in hist_df and not pd.isna(last.get(idx_col)) and not pd.isna(last.get(ma_col)):
            px, ma = float(last[idx_col]), float(last[ma_col])
            dist = (px / ma - 1.0) * 100.0
            below = px < ma
            rows.append({
                "核心因子": label,
                "最新數值": f"{px:,.1f}",
                "近期變化": f"距MA200 {dist:+.1f}%",
                "風險貢獻": f"+{pts_full if below else 0} 分",
                "狀態": "🟠 跌破200MA" if below else "🟢 站穩200MA",
                "對股市的傳導機制與影響": impact,
            })

    return rows
