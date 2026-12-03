import math
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

from scoring_v3 import atr as calc_atr_v3, score_stock_v3

warnings.filterwarnings("default", category=RuntimeWarning)

try:
    from futu import AuType, KLType, OpenQuoteContext, RET_OK
    FUTU_AVAILABLE = True
except ImportError:
    FUTU_AVAILABLE = False

st.set_page_config(
    page_title="📈 終極撈底與全景風控系統 V10.0 (大跌預警 + V3確認 + 智能倉位)",
    page_icon="🎯",
    layout="wide",
)

# ==================== 系統常數與配色 ====================
C_RED, C_GREEN, C_ORANGE = "#f85149", "#3fb950", "#d29922"
C_BLUE, C_PURPLE, C_GREY, C_BG = "#58a6ff", "#bc8cff", "#8b949e", "#0d1117"
AUTO_REFRESH_SEC, OHLCV_TTL, INFO_TTL = 1800, 1800, 3600
MAX_WORKERS_INFO = 4
FUTU_LOCK = threading.RLock()
YF_LOCK = threading.RLock()  # 💡 核心修復：防止 yfinance 多線程報價互相覆蓋的專屬鎖

# ==================== 專屬名單 (嚴格保留, 絕不刪減) ====================
HK_PINNED = ["9988.HK", "0700.HK", "0124.HK", "3690.HK", "1810.HK", "0388.HK"]
US_PINNED = [
    "NFLX", "NVDA", "GOOGL", "MSFT", "META", "MU", "TSM", "SPCX", "AVGO",
    "TSLA", "AAPL", "AMD", "AMZN", "ORCL", "PLTR", "UNH", "PDD",
]

HK_OTHERS = [
    "0005.HK", "0939.HK", "1398.HK", "3988.HK", "0066.HK", "0003.HK",
    "0002.HK", "0016.HK", "0883.HK", "2318.HK", "1299.HK", "0001.HK",
    "0175.HK", "0027.HK", "2628.HK", "0011.HK", "0688.HK", "9618.HK",
    "0981.HK", "9999.HK", "2382.HK", "0291.HK", "1211.HK", "0267.HK",
    "2688.HK", "0762.HK", "3033.HK", "2800.HK",
]
HK_WATCHLIST = HK_PINNED + [x for x in HK_OTHERS if x not in HK_PINNED]

US_OTHERS = [
    "ASML", "QCOM", "INTC", "AMAT", "LRCX", "JPM", "BAC", "GS", "MS",
    "BRK-B", "COST", "WMT", "HD", "JNJ", "PFE", "XOM", "NEE", "UBER",
    "LITE", "CLX", "CRM", "MSTR", "LLY", "PYPL",
]
US_WATCHLIST = US_PINNED + [x for x in US_OTHERS if x not in US_PINNED]

MACRO_TICKERS = {
    "VIX": "^VIX",
    "VIX3M": "^VIX3M",
    "VVIX": "^VVIX",
    "SPX": "^GSPC",
    "HSI": "^HSI",
    "NDX": "^NDX",
    "DXY": "DX-Y.NYB",
    "US10Y": "^TNX",
    "USDJPY": "JPY=X",
    "VHSI": "^VHSI",
    "HYG": "HYG",
    "IEF": "IEF",
}

# ==================== 2026-2027 核心宏觀事件與結算日曆 ====================
MACRO_EVENT_CALENDAR = [
    ("2026-12-04", "美/港", "🇺🇸 11月非農就業(NFP) ＋ 🇭🇰 科指擴容(30→50)尾盤換馬", "高危"),
    ("2026-12-09", "美股", "🇺🇸 FOMC 議息決議 (含最新點陣圖 SEP，HKT 12/10 03:00)", "極高危"),
    ("2026-12-10", "美/港", "🇺🇸 11月 CPI 通脹數據 ＋ 🇭🇰 金管局基準利率調整", "極高危"),
    ("2026-12-18", "全球", "🇺🇸 美股四巫日 (Quadruple Witching) ＋ 🇯🇵 日本央行(BoJ)議息", "極高危"),
    ("2026-12-21", "全球", "⏳ 江恩冬至轉勢節氣 ＋ 美股11/20低點第31日週期", "轉勢窗"),
    ("2026-12-30", "港股", "🇭🇰 港股 12 月期指結算日 (年結粉飾櫥窗)", "中高危"),
    ("2027-01-04", "全球", "⏳ 江恩 45 日核心變盤窗 (自11/20低點起算) ＋ 新年建倉", "轉勢窗"),
    ("2027-01-08", "美股", "🇺🇸 12月非農就業(NFP)", "高危"),
    ("2027-01-13", "美股", "🇺🇸 12月 CPI 通脹數據 ＋ 財報季序幕", "高危"),
    ("2027-01-20", "全球", "⏳ 江恩 60 日雙月週期 ＋ 大寒節氣", "轉勢窗"),
    ("2027-01-27", "美股", "🇺🇸 FOMC 1月議息決議 (HKT 1/28 03:00)", "極高危"),
    ("2027-01-28", "港股", "🇭🇰 港股 1 月期指結算日 (與 FOMC 同日共振)", "極高危"),
    ("2027-02-04", "中港", "⏳ 江恩立春轉勢節氣 ＋ 춘節長假前夕", "轉勢窗"),
    ("2027-02-05", "美/港", "🇺🇸 1月非農(NFP，含CES年度基準修訂!) ＋ 🇨🇳 除夕休市窗", "極高危"),
    ("2027-02-11", "美/港", "🇺🇸 1月 CPI 通脹數據 (春節假期尾段外圍突襲窗)", "高危"),
    ("2027-02-18", "全球", "⏳ 江恩 90 日季度大轉折點 ＋ 雨水節氣", "轉勢窗"),
    ("2027-02-25", "港股", "🇭🇰 港股 2 月期指結算日 (兩會前夕博弈)", "中高危"),
    ("2027-03-05", "美/中", "🇺🇸 2月非農就業(NFP) ＋ 🇨🇳 中國兩會政策窗口", "高危"),
    ("2027-03-10", "美股", "🇺🇸 2月 CPI 通脹數據", "高危"),
    ("2027-03-17", "美股", "🇺🇸 FOMC 3月議息決議 (含點陣圖)", "極高危"),
    ("2027-03-19", "美股", "🇺🇸 美股 2027 Q1 四巫日", "高危"),
]

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background:#0d1117;}
[data-testid="stSidebar"] {background:#161b22;}
h1,h2,h3,h4,h5,h6,p,label,.stMarkdown {color:#e6edf3!important;}
.metric-card {background:#161b22;border:1px solid #30363d;border-radius:10px;padding:16px;text-align:center;margin:4px;}
.decision-card {background:#161b22;border:1px solid #30363d;border-left:5px solid #58a6ff;border-radius:10px;padding:16px;margin:10px 0;}
.warn-card {background:#2b1a1a;border:1px solid #f85149;border-radius:10px;padding:12px;margin:8px 0;}
.good-card {background:#102419;border:1px solid #3fb950;border-radius:10px;padding:16px;margin:12px 0;}
.risk-banner {background:#161b22;border:1px solid #30363d;border-radius:10px;padding:16px;margin:8px 0;}
.ladder-box {background:#21262d; border:1px solid #30363d; border-radius:6px; padding:12px; margin-top:10px; font-family: monospace; font-size: 13px; line-height: 1.8;}
.wave-box {background:#1a202c; border:1px solid #4a148c; border-radius:8px; padding:16px; margin-top:10px; box-shadow: 0 4px 6px rgba(0,0,0,0.3);}
.extended-wave {border-color: #d29922; background: #2b2210;}
.pos-box {background:rgba(88,166,255,0.1); border:1px dashed #58a6ff; border-radius:6px; padding:10px; margin-top:10px; font-size: 14px;}
</style>
""", unsafe_allow_html=True)

if "last_refresh" not in st.session_state:
    st.session_state.last_refresh = time.time()
if "error_log" not in st.session_state:
    st.session_state.error_log = []


def safe_float(value, default=np.nan):
    try:
        return default if value is None or pd.isna(value) else float(value)
    except Exception:
        return default


def clear_errors():
    st.session_state.error_log = []


def to_futu(ticker):
    if ticker.endswith(".HK"):
        return f"HK.{ticker[:-3].zfill(5)}"
    if ticker.replace("-", "").isalpha():
        return f"US.{ticker}"
    return ticker


@st.cache_resource
def init_futu():
    if not FUTU_AVAILABLE:
        return None
    try:
        with FUTU_LOCK:
            ctx = OpenQuoteContext(host="127.0.0.1", port=11111)
            ret, _ = ctx.get_market_snapshot(["HK.00700"])
        return ctx if ret == RET_OK else None
    except Exception:
        return None


quote_ctx = init_futu()


# ==================== 數據獲取模組 (徹底修復報價串線問題) ====================
def requested_start(period):
    mapping = {"1mo": 35, "3mo": 100, "6mo": 200, "1y": 400, "2y": 800}
    return (datetime.now() - timedelta(days=mapping.get(period, 400))).strftime("%Y-%m-%d")


def _clean_ohlcv_df(df, source_name="Yahoo"):
    if df is None or df.empty:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower().strip() for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()].copy()
    needed = ["open", "high", "low", "close", "volume"]
    if not all(col in df.columns for col in needed):
        return None
    df = df[needed].sort_index().dropna(subset=["open", "high", "low", "close"])
    df = df[df["close"] > 0]
    if df.empty:
        return None
    df.attrs["source"] = source_name
    return df


@st.cache_data(ttl=OHLCV_TTL)
def fetch_ohlcv(ticker, period="1y"):
    # 1. 優先嘗試富途前復權日線
    if quote_ctx and not ticker.startswith("^") and "=" not in ticker:
        try:
            start = requested_start(period)
            with FUTU_LOCK:
                ret, data, _ = quote_ctx.request_history_kline(
                    to_futu(ticker), start=start, end=None,
                    ktype=KLType.K_DAY, max_count=1000,
                    autype=AuType.QFQ if "AuType" in globals() else None,
                )
            if ret == RET_OK and data is not None and not data.empty:
                df = data[["time_key", "open", "high", "low", "close", "volume"]].rename(columns={"time_key": "date"})
                df["date"] = pd.to_datetime(df["date"])
                cleaned = _clean_ohlcv_df(df.set_index("date"), "Futu")
                if cleaned is not None:
                    return cleaned
        except Exception:
            pass

    # 2. 使用 Yahoo 獨立 Ticker.history() + 線程鎖，徹底杜絕多線程錯價串線
    try:
        with YF_LOCK:
            time.sleep(0.05)
            hist = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=True)
        return _clean_ohlcv_df(hist, "Yahoo")
    except Exception:
        return None


@st.cache_data(ttl=OHLCV_TTL)
def fetch_batch_ohlcv(tickers_tuple, period="1y"):
    """
    💡 核心修復：使用單次批量分組下載 (group_by='ticker')，
    一次過安全獲取所有股票報價，100% 避免不同股票價格互相覆蓋！
    """
    tickers = list(tickers_tuple)
    results = {}
    remaining = []

    for tk in tickers:
        if quote_ctx and not tk.startswith("^") and "=" not in tk:
            df_f = fetch_ohlcv(tk, period)
            if df_f is not None and df_f.attrs.get("source") == "Futu":
                results[tk] = df_f
                continue
        remaining.append(tk)

    if not remaining:
        return results

    try:
        with YF_LOCK:
            raw = yf.download(
                remaining, period=period, interval="1d",
                group_by="ticker", auto_adjust=True, progress=False, threads=True,
            )
        if raw is not None and not raw.empty:
            if len(remaining) == 1:
                tk = remaining[0]
                results[tk] = _clean_ohlcv_df(raw, "Yahoo")
            else:
                lvl0 = raw.columns.get_level_values(0)
                for tk in remaining:
                    if tk in lvl0:
                        sub_df = raw[tk].copy()
                        results[tk] = _clean_ohlcv_df(sub_df, "Yahoo")
    except Exception:
        pass

    for tk in remaining:
        if results.get(tk) is None:
            results[tk] = fetch_ohlcv(tk, period)

    return results


@st.cache_data(ttl=INFO_TTL)
def get_full_stock_info(ticker):
    result = {"ticker": ticker, "name": ticker, "pe": None, "pb": None, "roe": None}
    try:
        with YF_LOCK:
            info = yf.Ticker(ticker).info or {}
        result["name"] = info.get("shortName") or info.get("longName") or ticker
        result["pe"] = safe_float(info.get("trailingPE") or info.get("forwardPE"))
        result["pb"] = safe_float(info.get("priceToBook"))
        result["roe"] = safe_float(info.get("returnOnEquity"))
    except Exception:
        pass
    return result


# ==================== 核心指標與引擎庫 ====================
def extract_col(df, col_name):
    return df[col_name].iloc[:, 0] if isinstance(df[col_name], pd.DataFrame) else df[col_name]


def calc_rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def calc_macd(series, fast=12, slow=26, signal=9):
    macd = series.ewm(span=fast, adjust=False).mean() - series.ewm(span=slow, adjust=False).mean()
    sig = macd.ewm(span=signal, adjust=False).mean()
    return macd, sig, macd - sig


def calc_obv(df):
    close, vol = extract_col(df, "close"), extract_col(df, "volume")
    obv = (np.sign(close.diff()).fillna(0) * vol).cumsum()
    return obv, obv.rolling(10).mean()


def calc_cmf(df, period=20):
    high, low, close, vol = [extract_col(df, c) for c in ["high", "low", "close", "volume"]]
    mf_vol = (((close - low) - (high - close)) / (high - low).replace(0, np.nan)) * vol
    return mf_vol.rolling(period).sum() / vol.rolling(period).sum().replace(0, np.nan)


def get_52w_high(df):
    if df is None or df.empty:
        return np.nan
    highs = np.asarray(extract_col(df, "high"), dtype=float)
    closes = np.asarray(extract_col(df, "close"), dtype=float)
    window_hi = highs[-252:] if len(highs) >= 252 else highs
    window_cl = closes[-252:] if len(closes) >= 252 else closes

    if len(window_cl) > 0 and not np.all(np.isnan(window_cl)):
        max_cl = float(np.nanmax(window_cl))
        max_hi = float(np.nanmax(window_hi)) if not np.all(np.isnan(window_hi)) else max_cl
        if max_hi > max_cl * 1.12:
            return max_cl
        return max_hi
    return np.nan


def calc_tspr_system(df, left_bars=10):
    if df is None or len(df) < 30:
        return {"active_support": np.nan, "is_broken": False, "status": "資料不足"}
    lows = np.asarray(extract_col(df, "low"), dtype=float)
    closes = np.asarray(extract_col(df, "close"), dtype=float)
    active_support, is_broken = None, False
    for i in range(left_bars + 5, len(df)):
        pivot_idx = i - 5
        window = lows[max(0, pivot_idx - left_bars): i + 1]
        if len(window) > 0 and not np.all(np.isnan(window)):
            if not np.isnan(lows[pivot_idx]) and lows[pivot_idx] == np.nanmin(window):
                active_support, is_broken = float(lows[pivot_idx]), False
        if active_support is not None and closes[i] < active_support:
            is_broken = True
    status_str = "🔴 跌穿10日支持" if is_broken else ("🟢 守穩10日支持" if active_support else "⚪ 尋底中")
    return {
        "active_support": round(active_support, 3) if active_support else np.nan,
        "is_broken": is_broken,
        "status": status_str,
    }


def predict_gann_turn_dates(df, forward_trading_days=45):
    if df is None or len(df) < 60:
        return {"top_turns": []}
    dates = pd.DatetimeIndex(df.index)
    highs, lows = np.asarray(extract_col(df, "high"), dtype=float), np.asarray(extract_col(df, "low"), dtype=float)
    n = len(df)
    pivots, offset = [], max(0, n - 180)
    for i in range(7, n - offset - 7):
        g_idx = offset + i
        w_hi, w_lo = highs[g_idx - 7: g_idx + 8], lows[g_idx - 7: g_idx + 8]
        if len(w_hi) > 0 and highs[g_idx] == np.nanmax(w_hi):
            pivots.append({"idx": g_idx, "date": dates[g_idx], "type": "波段頂部", "price": highs[g_idx]})
        if len(w_lo) > 0 and lows[g_idx] == np.nanmin(w_lo):
            pivots.append({"idx": g_idx, "date": dates[g_idx], "type": "波段底部", "price": lows[g_idx]})

    pivots = sorted({p["idx"]: p for p in pivots}.values(), key=lambda x: x["idx"])
    future_bdays = pd.bdate_range(start=dates[-1] + timedelta(days=1), periods=forward_trading_days)

    trading_cycles = {15: 1.5, 21: 2.0, 30: 2.5, 45: 3.5, 60: 3.0, 90: 4.5, 120: 3.5}
    gann_seasonal_dates = [
        (3, 21, "春分(0°)"), (6, 21, "夏至(90°)"), (9, 22, "秋分(180°)"), (12, 21, "冬至(270°)"),
        (2, 4, "立春"), (5, 5, "立夏"), (8, 7, "立秋"), (11, 7, "立冬"),
    ]

    records = []
    for step, f_date in enumerate(future_bdays, start=1):
        future_idx = (n - 1) + step
        score, reasons = 0.0, []
        for pv in pivots[-4:]:
            el_td = future_idx - pv["idx"]
            if el_td in trading_cycles:
                score += trading_cycles[el_td]
                reasons.append(f"基於 {pv['date'].strftime('%Y-%m-%d')} {pv['type']}({pv['price']:.1f}) 疊加 {el_td} 交易日週期")
            el_cd = (f_date - pv["date"]).days
            if any(abs(el_cd - cc) <= 1 for cc in [30, 45, 60, 90]):
                score += 1.5
                reasons.append(f"基於 {pv['date'].strftime('%Y-%m-%d')} {pv['type']} 疊加自然日循環")

        for m, d, name in gann_seasonal_dates:
            if abs((f_date - pd.Timestamp(year=f_date.year, month=m, day=d)).days) <= 1:
                score += 3.5
                reasons.append(f"觸發江恩節氣：{name}")

        if score > 0:
            records.append({
                "預測轉勢日期": f_date.strftime("%Y-%m-%d"),
                "星期": ["一", "二", "三", "四", "五", "六", "日"][f_date.weekday()],
                "共振強度分": round(score, 1),
                "時間周期依據": " ｜ ".join(set(reasons)),
            })
    hit_df = pd.DataFrame(records).sort_values(["共振強度分", "預測轉勢日期"], ascending=[False, True]) if records else pd.DataFrame()
    return {"top_turns": hit_df.to_dict("records") if not hit_df.empty else []}


def analyze_wave_cycles(df):
    if df is None or len(df) < 60:
        return None
    dates = pd.DatetimeIndex(df.index)
    highs, lows = np.asarray(extract_col(df, "high"), dtype=float), np.asarray(extract_col(df, "low"), dtype=float)
    pivots, n, today = [], len(df), datetime.now()
    for i in range(5, n - 5):
        w_hi, w_lo = highs[i - 5: i + 6], lows[i - 5: i + 6]
        if len(w_hi) > 0 and highs[i] == np.nanmax(w_hi):
            pivots.append({"idx": i, "date": dates[i], "type": "頂部", "price": highs[i]})
        if len(w_lo) > 0 and lows[i] == np.nanmin(w_lo):
            pivots.append({"idx": i, "date": dates[i], "type": "底部", "price": lows[i]})

    clean_pivots = []
    for p in pivots:
        if not clean_pivots:
            clean_pivots.append(p)
        else:
            last_p = clean_pivots[-1]
            if last_p["type"] == p["type"]:
                if p["type"] == "頂部" and p["price"] > last_p["price"]:
                    clean_pivots[-1] = p
                elif p["type"] == "底部" and p["price"] < last_p["price"]:
                    clean_pivots[-1] = p
            else:
                clean_pivots.append(p)

    if len(clean_pivots) < 3:
        return None

    down_days, down_pcts, up_days, up_pcts = [], [], [], []
    for i in range(1, len(clean_pivots)):
        p1, p2 = clean_pivots[i - 1], clean_pivots[i]
        days_diff = (p2["date"] - p1["date"]).days
        if p1["type"] == "頂部" and p2["type"] == "底部":
            down_days.append(days_diff)
            down_pcts.append((p1["price"] - p2["price"]) / p1["price"] * 100)
        elif p1["type"] == "底部" and p2["type"] == "頂部":
            up_days.append(days_diff)
            up_pcts.append((p2["price"] - p1["price"]) / p1["price"] * 100)

    avg_down_days = int(np.mean(down_days)) if down_days else 20
    avg_down_pct = np.mean(down_pcts) if down_pcts else 10.0
    avg_up_days = int(np.mean(up_days)) if up_days else 25
    avg_up_pct = np.mean(up_pcts) if up_pcts else 15.0

    last_p, prev_p = clean_pivots[-1], clean_pivots[-2]
    current_trend = "回調中(跌浪)" if last_p["type"] == "頂部" else "上升中(升浪)"
    is_extended = False

    if current_trend == "回調中(跌浪)":
        target_date = last_p["date"] + timedelta(days=avg_down_days)
        fib_0618 = last_p["price"] - (last_p["price"] - prev_p["price"]) * 0.618
        avg_target_price = last_p["price"] * (1 - avg_down_pct / 100)
        if target_date < today:
            is_extended = True
            ext_days = int(avg_down_days * 1.618)
            target_date_ext = last_p["date"] + timedelta(days=ext_days)
            if target_date_ext < today:
                target_date_ext = today + timedelta(days=3)
            desc = (
                f"⚠️ **延長跌浪警告**：原定尋底窗 ({target_date.strftime('%Y-%m-%d')}) 已過失效。<br>"
                f"市場進入 **1.618 斐波那契時間擴展**，下一個極限轉勢窗為 <b style='color:#d29922;'>{target_date_ext.strftime('%Y-%m-%d')}</b>。<br>"
                f"🎯 **極限支持區**：平均跌幅位 **{avg_target_price:.2f}** ｜ 黃金分割 0.618 **{fib_0618:.2f}**"
            )
        else:
            desc = (
                f"🔍 **正常波浪推演**：預計尋底目標日期 <b style='color:#3fb950;'>{target_date.strftime('%Y-%m-%d')}</b>。<br>"
                f"🎯 **預期支持區**：平均跌幅位 **{avg_target_price:.2f}** ｜ 黃金分割 0.618 **{fib_0618:.2f}**"
            )
    else:
        target_date = last_p["date"] + timedelta(days=avg_up_days)
        fib_1618 = last_p["price"] + (last_p["price"] - prev_p["price"]) * 1.618
        avg_target_price = last_p["price"] * (1 + avg_up_pct / 100)
        if target_date < today:
            is_extended, ext_days = True, int(avg_up_days * 1.618)
            target_date_ext = last_p["date"] + timedelta(days=ext_days)
            if target_date_ext < today:
                target_date_ext = today + timedelta(days=3)
            desc = (
                f"🔥 **延伸升浪警告**：原定見頂窗 ({target_date.strftime('%Y-%m-%d')}) 已過，進入 **1.618 時間擴展**。<br>"
                f"下一個極限見頂窗為 <b style='color:#f85149;'>{target_date_ext.strftime('%Y-%m-%d')}</b>。<br>"
                f"🎯 **極限阻力區**：平均升幅位 **{avg_target_price:.2f}** ｜ 黃金擴展 1.618 **{fib_1618:.2f}**"
            )
        else:
            desc = (
                f"🔍 **正常波浪推演**：預計見頂目標日期 <b style='color:#f85149;'>{target_date.strftime('%Y-%m-%d')}</b>。<br>"
                f"🎯 **預期阻力區**：平均升幅位 **{avg_target_price:.2f}** ｜ 黃金擴展 1.618 **{fib_1618:.2f}**"
            )

    return {
        "avg_down_days": avg_down_days, "avg_down_pct": round(avg_down_pct, 1),
        "avg_up_days": avg_up_days, "avg_up_pct": round(avg_up_pct, 1),
        "current_trend": current_trend, "is_extended": is_extended, "prediction_desc": desc,
    }


def generate_drawdown_ladder_html(high52, current_price):
    if np.isnan(high52) or high52 <= 0:
        return ""
    drawdown_pct = (current_price / high52 - 1) * 100
    next_milestone_pct = math.floor(drawdown_pct / 10) * 10
    if next_milestone_pct > -10:
        next_milestone_pct = -10

    ladder_html = "<div class='ladder-box'>"
    ladder_html += f"<b>📐 全景回調接貨階梯 (52周高位: {high52:.2f} ｜ 現價: {current_price:.2f})：</b><br>"
    for pct in range(10, 100, 10):
        price_at_pct = high52 * (1 - pct / 100)
        if -pct == next_milestone_pct:
            ladder_html += f"<span style='color:#f85149; font-weight:bold; font-size:15px; margin-right:14px; border-bottom: 2px solid #f85149;'>▼{pct}%({price_at_pct:.2f})</span> "
        else:
            ladder_html += f"<span style='color:#8b949e; margin-right:14px;'>▼{pct}%({price_at_pct:.2f})</span> "
        if pct == 40 or pct == 80:
            ladder_html += "<br>"
    ladder_html += "</div>"
    return ladder_html


def generate_drawdown_ladder_text(high52, current_price):
    if np.isnan(high52) or high52 <= 0:
        return ""
    drawdown_pct = (current_price / high52 - 1) * 100
    next_milestone_pct = math.floor(drawdown_pct / 10) * 10
    if next_milestone_pct > -10:
        next_milestone_pct = -10
    parts = []
    for pct in range(10, 100, 10):
        price_at_pct = high52 * (1 - pct / 100)
        if -pct == next_milestone_pct:
            parts.append(f"🎯▼{pct}%({price_at_pct:.2f})")
        else:
            parts.append(f"▼{pct}%({price_at_pct:.2f})")
    return " | ".join(parts)


# ==================== V10.0 跨資產大跌風險雷達引擎 ====================
def _last_val(df):
    if df is None or df.empty:
        return np.nan
    return safe_float(extract_col(df, "close").iloc[-1])


def calc_crash_risk_engine(macro_map):
    """
    結合 10Y美債、VIX/VIX3M 期限結構、VVIX、USD/JPY、HYG/IEF 信用代理及 SPX/HSI 200天線，
    計算實時美港股大跌風險評分 (0-100) 與市場 Regime。
    """
    vix = _last_val(macro_map.get("VIX"))
    vix3m = _last_val(macro_map.get("VIX3M"))
    vvix = _last_val(macro_map.get("VVIX"))
    us10y_raw = _last_val(macro_map.get("US10Y"))
    us10y = us10y_raw / 10.0 if (not np.isnan(us10y_raw) and us10y_raw > 20) else us10y_raw
    usdjpy = _last_val(macro_map.get("USDJPY"))
    dxy = _last_val(macro_map.get("DXY"))
    vhsi = _last_val(macro_map.get("VHSI"))

    # 信用利差代理：HYG/IEF 20日相對回報（負值擴大代表信用收緊）
    hyg_df, ief_df = macro_map.get("HYG"), macro_map.get("IEF")
    credit_20d = np.nan
    if hyg_df is not None and ief_df is not None and len(hyg_df) >= 21 and len(ief_df) >= 21:
        hyg_c, ief_c = extract_col(hyg_df, "close"), extract_col(ief_df, "close")
        credit_20d = float(((hyg_c.iloc[-1] / hyg_c.iloc[-21]) / (ief_c.iloc[-1] / ief_c.iloc[-21]) - 1) * 100)

    spx_df, hsi_df = macro_map.get("SPX"), macro_map.get("HSI")
    spx_below_200, hsi_below_200 = False, False
    if spx_df is not None and len(spx_df) >= 200:
        spx_c = extract_col(spx_df, "close")
        spx_below_200 = float(spx_c.iloc[-1]) < float(spx_c.rolling(200).mean().iloc[-1])
    if hsi_df is not None and len(hsi_df) >= 200:
        hsi_c = extract_col(hsi_df, "close")
        hsi_below_200 = float(hsi_c.iloc[-1]) < float(hsi_c.rolling(200).mean().iloc[-1])

    # 計算美股風險分 (0-100)
    us_score, us_triggers = 15, []
    if not np.isnan(us10y):
        if us10y >= 5.15:
            us_score += 22
            us_triggers.append(f"🔴 10Y美債突破極限紅線 ({us10y:.2f}%)")
        elif us10y >= 5.00:
            us_score += 14
            us_triggers.append(f"🟠 10Y美債站上 5.0% 高壓區 ({us10y:.2f}%)")

    if not np.isnan(vix):
        if vix >= 28:
            us_score += 22
            us_triggers.append(f"🔴 VIX 恐慌飆升 ({vix:.2f})")
        elif vix >= 22:
            us_score += 12
            us_triggers.append(f"🟡 VIX 處於警戒區 ({vix:.2f})")

    if not np.isnan(vix) and not np.isnan(vix3m) and vix3m > 0 and (vix / vix3m) >= 1.0:
        us_score += 15
        us_triggers.append(f"🔴 VIX/VIX3M 期限結構倒掛 ({vix/vix3m:.2f})")

    if not np.isnan(usdjpy) and usdjpy >= 160.0:
        us_score += 12
        us_triggers.append(f"🟠 USD/JPY 觸及 160 日央行干預警戒 ({usdjpy:.2f})")

    if not np.isnan(credit_20d) and credit_20d <= -2.0:
        us_score += 15
        us_triggers.append(f"🔴 高收益信用利差代理走闊 (HYG/IEF 20D: {credit_20d:+.2f}%)")

    if spx_below_200:
        us_score += 12
        us_triggers.append("🟠 標普500 跌破 200 天牛熊分界線")

    us_score = min(100, us_score)

    # 計算港股風險分 (0-100)
    hk_score, hk_triggers = int(us_score * 0.55), []
    if not np.isnan(vhsi):
        if vhsi >= 25:
            hk_score += 22
            hk_triggers.append(f"🔴 恒指波幅指數 VHSI 進入恐慌 ({vhsi:.2f})")
        elif vhsi >= 21:
            hk_score += 12
            hk_triggers.append(f"🟡 VHSI 偏高警戒 ({vhsi:.2f})")
    if hsi_below_200:
        hk_score += 18
        hk_triggers.append("🟠 恒指處於 200 天線下方弱勢區")
    if not np.isnan(dxy) and dxy >= 106.0:
        hk_score += 10
        hk_triggers.append(f"🟠 強美元壓制新興市場流動性 (DXY {dxy:.2f})")
    hk_score = min(100, hk_score)

    def _badge(sc):
        if sc >= 75:
            return "🔴 極高危預警"
        if sc >= 60:
            return "🟠 中高警戒"
        if sc >= 40:
            return "🟡 中度警戒"
        return "🟢 低風險常態"

    us_regime = "bear_volatile" if (spx_below_200 or us_score >= 65) else ("bull_pullback" if us_score >= 45 else "bull_trend")
    hk_regime = "bear_volatile" if (hsi_below_200 or hk_score >= 65) else ("bull_pullback" if hk_score >= 45 else "bull_trend")

    return {
        "vix": vix, "vix3m": vix3m, "vvix": vvix, "us10y": us10y,
        "usdjpy": usdjpy, "dxy": dxy, "vhsi": vhsi, "credit_20d": credit_20d,
        "us_score": us_score, "us_badge": _badge(us_score), "us_triggers": us_triggers, "us_regime": us_regime,
        "hk_score": hk_score, "hk_badge": _badge(hk_score), "hk_triggers": hk_triggers, "hk_regime": hk_regime,
    }


def get_upcoming_events_df(days_ahead=95):
    today = datetime.now().date()
    rows = []
    for d_str, mkt, desc, lvl in MACRO_EVENT_CALENDAR:
        dt = datetime.strptime(d_str, "%Y-%m-%d").date()
        diff = (dt - today).days
        if -1 <= diff <= days_ahead:
            urgency = "🔥 7日內迫近" if diff <= 7 else ("⏳ 30日內" if diff <= 30 else "📅 中期佈局")
            rows.append({
                "日期": d_str,
                "倒數(天)": diff,
                "迫近度": urgency,
                "市場": mkt,
                "風險級別": lvl,
                "關鍵事件／期結／江恩窗口": desc,
            })
    return pd.DataFrame(rows)


# ==================== 決策與 V3+V9 雙核見底引擎 ====================
def decision_engine(ticker, df, info, benchmark_df, market_code="US", regime="bull_pullback"):
    if df is None or len(df) < 60:
        return None
    close = extract_col(df, "close")
    price = safe_float(close.iloc[-1])
    high52 = get_52w_high(df)
    last_bar = str(pd.Timestamp(df.index[-1]).date())
    source = df.attrs.get("source", "Yahoo")

    rsi = safe_float(calc_rsi(close).iloc[-1], 50)
    macd, macd_signal, _ = calc_macd(close)
    obv_s, obv_ma = calc_obv(df)
    cmf = safe_float(calc_cmf(df).iloc[-1], 0)

    # 修正為 W-FRI 週線採樣，消除週日不完整週線誤差
    df_weekly = df.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    w_rsi = safe_float(calc_rsi(df_weekly["close"]).iloc[-1], 50) if len(df_weekly) > 14 else 50

    if benchmark_df is not None and len(benchmark_df) >= 60 and len(df) >= 60:
        bench_close = extract_col(benchmark_df, "close")
        stock_ret = close.iloc[-1] / close.iloc[-60] - 1
        bench_ret = bench_close.iloc[-1] / bench_close.iloc[-60] - 1
        rs_60 = (stock_ret - bench_ret) * 100
    else:
        rs_60 = 0.0

    obv_status = "流入" if safe_float(obv_s.iloc[-1]) > safe_float(obv_ma.iloc[-1]) else "流出"
    drawdown = (price / high52 - 1) * 100 if high52 > 0 and not np.isnan(high52) else 0

    tspr = calc_tspr_system(df)
    turn_info = predict_gann_turn_dates(df, 30)
    nt = turn_info["top_turns"][0] if turn_info["top_turns"] else None
    next_turn_str = f"{nt['預測轉勢日期']} ({nt['共振強度分']}分)" if nt else "—"

    # V9 傳統見底參考分
    bottom_prob = 0
    if drawdown <= -40:
        bottom_prob += 25
    elif drawdown <= -25:
        bottom_prob += 15
    elif drawdown <= -15:
        bottom_prob += 10
    if rsi < 30:
        bottom_prob += 15
    elif rsi < 40:
        bottom_prob += 10
    if w_rsi < 35:
        bottom_prob += 15
    elif w_rsi < 45:
        bottom_prob += 5
    if safe_float(macd.iloc[-1]) > safe_float(macd_signal.iloc[-1]) and safe_float(macd.iloc[-1]) < 0:
        bottom_prob += 15
    if cmf > 0.05:
        bottom_prob += 10
    if obv_status == "流入":
        bottom_prob += 10
    if rs_60 > 10:
        bottom_prob += 10
    if not tspr["is_broken"] and not pd.isna(tspr["active_support"]):
        dist_to_supp = (price / tspr["active_support"] - 1) * 100
        if 0 <= dist_to_supp <= 5:
            bottom_prob += 10
    if drawdown <= -40 and cmf < -0.15:
        bottom_prob -= 30
    if rs_60 < -20:
        bottom_prob -= 15
    bottom_prob = max(0, min(99, bottom_prob))

    # V3 機構級確認評分引擎
    bench_series = extract_col(benchmark_df, "close") if benchmark_df is not None else None
    v3 = score_stock_v3(df, regime=regime, benchmark_close=bench_series, market=market_code)

    pe = safe_float(info.get("pe"))
    pe_str = f"{pe:.1f}" if pe > 0 else "N/A"

    flow_tags = []
    if obv_status == "流入":
        flow_tags.append("OBV增籌")
    if cmf > 0.1:
        flow_tags.append(f"CMF({cmf:.2f})流入")
    elif cmf < -0.1:
        flow_tags.append(f"CMF({cmf:.2f})流出")

    flow_str = " ｜ ".join(flow_tags) if flow_tags else "資金平淡"
    rs_mtf_str = f"周RSI:{w_rsi:.0f} ｜ 60日大市強弱:{rs_60:+.1f}%"

    tspr_sup = tspr["active_support"]
    v3_stop = v3.stop_price if not pd.isna(v3.stop_price) else min(price * 0.95, tspr_sup if not pd.isna(tspr_sup) else price * 0.95)
    v3_trigger = v3.trigger_price if not pd.isna(v3.trigger_price) else price
    v3_target = v3.target_price if not pd.isna(v3.target_price) else price * 1.1

    return {
        "ticker": ticker,
        "name": info.get("name", ticker),
        "price": round(price, 2),
        "high52": round(high52, 2),
        "last_bar": last_bar,
        "source": source,
        "pe": pe_str,
        "bottom_prob": bottom_prob,
        "v3_action": v3.action,
        "v3_score": v3.total_score,
        "v3_confirm": v3.confirmation_score,
        "v3_bottom": v3.bottom_score,
        "v3_quality": v3.quality_score,
        "v3_risk_deduct": v3.risk_deduction,
        "trigger_price": round(v3_trigger, 2),
        "stop_loss": round(v3_stop, 2),
        "target_price": round(v3_target, 2),
        "risk_reward": v3.risk_reward if v3.risk_reward is not None else 0.0,
        "v3_reasons": "；".join(v3.reasons[:4]) if v3.reasons else "暫無強共振信號",
        "v3_blockers": "；".join(v3.blockers) if v3.blockers else "",
        "flow_detail": flow_str,
        "rs_mtf": rs_mtf_str,
        "tspr_status": tspr["status"],
        "tspr_support": tspr_sup,
        "next_turn_date": next_turn_str,
        "drawdown": round(drawdown, 2),
        "ladder_html": generate_drawdown_ladder_html(high52, price),
        "ladder_text": generate_drawdown_ladder_text(high52, price),
    }


# ==================== Streamlit UI 主結構 ====================
if time.time() - st.session_state.last_refresh >= AUTO_REFRESH_SEC:
    st.session_state.last_refresh = time.time()
    st.cache_data.clear()
    clear_errors()
    st.rerun()

with st.sidebar:
    st.markdown("## ⚙️ 系統控制 (V10.0)")
    market = st.radio("市場選擇", ["🇺🇸 核心與美股", "🇭🇰 港股"], index=0)
    if quote_ctx:
        st.success("✅ 富途實時行情已連接")
    else:
        st.info("ℹ️ 使用 Yahoo 批量安全報價")
    if st.button("🔄 立即刷新快取 (清除舊報價)", type="primary"):
        st.cache_data.clear()
        if "latest_results" in st.session_state:
            del st.session_state["latest_results"]
        st.rerun()
    st.markdown("---")
    st.caption("V10.0 升級核心：\n1. 跨資產大跌風險雷達\n2. 未來90日宏觀/期結/江恩日曆\n3. V3 右側確認+ATR動態止損")

market_code = "US" if market == "🇺🇸 核心與美股" else "HK"
idx_tk = "^GSPC" if market_code == "US" else "^HSI"
macro_map = fetch_batch_ohlcv(tuple(MACRO_TICKERS.values()), period="1y")
macro_by_key = {k: macro_map.get(v) for k, v in MACRO_TICKERS.items()}
risk_info = calc_crash_risk_engine(macro_by_key)
benchmark_df = macro_by_key["SPX"] if market_code == "US" else macro_by_key["HSI"]
if benchmark_df is None:
    benchmark_df = fetch_ohlcv(idx_tk, period="1y")
active_regime = risk_info["us_regime"] if market_code == "US" else risk_info["hk_regime"]

st.markdown("# 🎯 終極撈底與全景風控系統 V10.0")
st.caption(
    f"跨資產大跌預警 + V3右側確認引擎 + 智能倉位 + 多時空共振｜頁面生成：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} HKT"
)

tabs = st.tabs([
    "🌍 大市風控與轉勢日曆",
    "📊 關注名單總排行 (V3+階梯)",
    "🎯 撈底黃金雷達 (含智能倉位)",
    "📈 深度技術圖表 (多均線+ATR)",
])

# ==================== Tab 1: 大市深度分析 & 大跌風險雷達 ====================
with tabs[0]:
    st.subheader("🚨 跨資產大跌風險儀表板 (Daily Crash Risk Radar)")
    r_cols = st.columns(6)
    r_cols[0].metric("美股大跌風險分", f"{risk_info['us_score']}/100", risk_info["us_badge"])
    r_cols[1].metric("港股大跌風險分", f"{risk_info['hk_score']}/100", risk_info["hk_badge"])
    r_cols[2].metric("10Y 美債孳息率", f"{risk_info['us10y']:.2f}%" if not np.isnan(risk_info["us10y"]) else "N/A", "紅線 ≥5.15%")
    vix_ratio_str = (
        f"VIX3M比: {risk_info['vix']/risk_info['vix3m']:.2f}"
        if (not np.isnan(risk_info["vix"]) and not np.isnan(risk_info["vix3m"]) and risk_info["vix3m"] > 0)
        else "期限正常"
    )
    r_cols[3].metric("VIX 恐慌指數", f"{risk_info['vix']:.2f}" if not np.isnan(risk_info["vix"]) else "N/A", vix_ratio_str)
    r_cols[4].metric("USD/JPY 匯率", f"{risk_info['usdjpy']:.2f}" if not np.isnan(risk_info["usdjpy"]) else "N/A", "干預線 160.0")
    r_cols[5].metric("HYG/IEF 20D信用", f"{risk_info['credit_20d']:+.2f}%" if not np.isnan(risk_info["credit_20d"]) else "N/A", "紅線 ≤-2.0%")

    all_triggers = risk_info["us_triggers"] + [t for t in risk_info["hk_triggers"] if t not in risk_info["us_triggers"]]
    if all_triggers:
        st.markdown(
            "<div class='warn-card'><b>⚠️ 當前觸發之量化風險紅線：</b><br>"
            + " ｜ ".join(all_triggers)
            + f"<br><span style='color:#8b949e;font-size:12px;'>當前自動識別 Regime：美股 [{risk_info['us_regime']}] ｜ 港股 [{risk_info['hk_regime']}]（已聯動至 V3 選股風控扣分）</span></div>",
            unsafe_allow_html=True,
        )
    else:
        st.success("✅ 當前跨資產量化紅線未見系統性異常。")

    st.markdown("---")
    st.subheader("🌍 三大指數多週期結構與波浪推演 (恒指 / 標普 / 納指)")
    idx_map = {"恒生指數 (HSI)": "HSI", "標普500 (SPX)": "SPX", "納斯達克 (NDX)": "NDX"}
    cols = st.columns(3)

    for col, (idx_name, m_key) in zip(cols, idx_map.items()):
        with col:
            st.markdown(f"### {idx_name}")
            df_idx = macro_by_key.get(m_key)
            if df_idx is not None and len(df_idx) >= 60:
                close = extract_col(df_idx, "close")
                ma200 = close.rolling(200).mean().iloc[-1] if len(close) >= 200 else close.mean()
                rsi_val = calc_rsi(close).iloc[-1]
                if close.iloc[-1] < ma200 and rsi_val < 35:
                    state = "🥶 冰點 (極度恐慌)"
                elif close.iloc[-1] < ma200:
                    state = "🧊 冷卻 (200天線下弱勢)"
                elif rsi_val > 70:
                    state = "🔥 過熱 (動能耗竭警戒)"
                else:
                    state = "☀️ 溫和 (200天線上健康)"

                st.info(f"**現價：** {close.iloc[-1]:.2f} ｜ **MA200：** {ma200:.2f} ｜ **狀態：** {state}")

                turn_res = predict_gann_turn_dates(df_idx, 30)
                if turn_res.get("top_turns"):
                    t = turn_res["top_turns"][0]
                    st.markdown(f"**🔥 下個高機率變盤日：** {t['預測轉勢日期']}")
                    st.markdown(
                        "<ul style='font-size:13px; color:#8b949e;'>"
                        + "".join([f"<li>{r}</li>" for r in t["時間周期依據"].split(" ｜ ")])
                        + "</ul>",
                        unsafe_allow_html=True,
                    )

                wave_res = analyze_wave_cycles(df_idx)
                if wave_res:
                    box_class = "wave-box extended-wave" if wave_res["is_extended"] else "wave-box"
                    st.markdown(
                        f"<div class='{box_class}'>"
                        f"<b>🌊 歷史波浪均值統計：</b><br>"
                        f"平均跌浪：<b>{wave_res['avg_down_days']}日</b> (跌幅 <b>{wave_res['avg_down_pct']}%</b>)<br>"
                        f"平均升浪：<b>{wave_res['avg_up_days']}日</b> (升幅 <b>{wave_res['avg_up_pct']}%</b>)<br>"
                        f"<hr style='margin:8px 0; border-color:#30363d;'>"
                        f"{wave_res['prediction_desc']}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
            else:
                st.error("無法取得指數數據。")

    st.markdown("---")
    st.subheader("📅 未來 90 日高危宏觀數據 × 期指結算 × 江恩時間窗口日曆")
    cal_df = get_upcoming_events_df(95)
    if not cal_df.empty:
        st.dataframe(cal_df, use_container_width=True, hide_index=True)

# ==================== Tab 2: 關注名單總排行 ====================
with tabs[1]:
    st.subheader("📊 關注名單：V3 右側確認評分 + 全景階梯總排行")
    st.caption("結合防串線批量校準報價、V3 機構確認門檻（防止盲目接飛刀）與 V9 52週階梯。")

    tickers = US_WATCHLIST if market_code == "US" else HK_WATCHLIST
    active_pinned = US_PINNED if market_code == "US" else HK_PINNED

    if st.button("🚀 載入並分析全名單", type="primary", key="rank_btn"):
        progress = st.progress(0, text="正在安全批量校準全市場報價...")
        data_map = fetch_batch_ohlcv(tuple(tickers), period="1y")
        progress.progress(45, text="下載基本面估值資料...")

        info_map = {}
        with ThreadPoolExecutor(max_workers=MAX_WORKERS_INFO) as executor:
            for fut in as_completed({executor.submit(get_full_stock_info, tk): tk for tk in tickers}):
                res_info = fut.result()
                info_map[res_info["ticker"]] = res_info

        progress.progress(75, text="運算 V3 右側確認引擎與江恩共振模型...")
        results = []
        for tk in tickers:
            res = decision_engine(
                tk, data_map.get(tk), info_map.get(tk, {}),
                benchmark_df, market_code=market_code, regime=active_regime,
            )
            if res:
                results.append(res)
        progress.empty()

        if results:
            df_results = pd.DataFrame(results)
            df_results["置頂"] = df_results["ticker"].apply(lambda x: "📌" if x in active_pinned else "")
            df_results = df_results.sort_values(["置頂", "v3_score", "bottom_prob"], ascending=[False, False, False])
            st.session_state["latest_results"] = df_results

    if "latest_results" in st.session_state:
        df_results = st.session_state["latest_results"]
        filter_mode = st.radio(
            "顯示篩選",
            ["全部名單", "僅看可小量試倉 / 等待突破 / 觀察", "僅看📌置頂名單"],
            horizontal=True,
        )
        view_df = df_results.copy()
        if filter_mode == "僅看可小量試倉 / 等待突破 / 觀察":
            view_df = view_df[view_df["v3_action"].isin(["可小量試倉", "等待突破", "觀察"])]
        elif filter_mode == "僅看📌置頂名單":
            view_df = view_df[view_df["置頂"] == "📌"]

        display_df = view_df[[
            "置頂", "ticker", "name", "price", "high52", "drawdown",
            "v3_action", "v3_score", "bottom_prob", "trigger_price", "stop_loss", "target_price", "risk_reward",
            "pe", "flow_detail", "tspr_status", "next_turn_date", "last_bar", "source",
        ]].rename(columns={
            "ticker": "代碼", "name": "名稱", "price": "現價", "high52": "52周高位", "drawdown": "回調%",
            "v3_action": "V3建議", "v3_score": "V3總分", "bottom_prob": "V9見底%",
            "trigger_price": "觸發買入價", "stop_loss": "ATR止損", "target_price": "2R目標價", "risk_reward": "盈虧比",
            "pe": "PE", "flow_detail": "資金流", "tspr_status": "TSPR 狀態",
            "next_turn_date": "下個轉勢日", "last_bar": "報價日期", "source": "來源",
        })

        st.success(f"報價校準完成！（當前市場 Regime：{active_regime}｜共顯示 {len(display_df)} 隻）")
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        st.markdown("### 📌 置頂專屬名單：深度回調階梯與 V3 診斷")
        pinned_results = df_results[df_results["置頂"] == "📌"]
        for _, row in pinned_results.iterrows():
            prob_color = "#3fb950" if row["v3_score"] >= 60 else ("#d29922" if row["v3_score"] >= 45 else "#f85149")
            blocker_html = f"<br><span style='color:#f85149;'>⛔ 風控攔截：{row['v3_blockers']}</span>" if row["v3_blockers"] else ""
            st.markdown(
                f"<div class='decision-card'>"
                f"⭐ <b style='font-size:18px; color:#58a6ff;'>{row['ticker']} {row['name']}</b> ｜ 現價: <b>{row['price']}</b> (52周高: {row['high52']} / {row['drawdown']}%) ｜ "
                f"V3評級: <b style='color:{prob_color}; font-size:16px;'>{row['v3_action']} ({row['v3_score']}分)</b> ｜ V9參考: <b>{row['bottom_prob']}%</b> ｜ PE: <b>{row['pe']}</b> "
                f"<span style='color:#8b949e; font-size:12px;'>[{row['source']} {row['last_bar']}]</span><br>"
                f"<b>V3 結構分拆：</b> 底部({row['v3_bottom']}) + 確認({row['v3_confirm']}) + 質量({row['v3_quality']}) + 風控扣分({row['v3_risk_deduct']}) ｜ <b>依據：</b> {row['v3_reasons']}<br>"
                f"<b>資金與動能：</b> {row['flow_detail']} ｜ {row['rs_mtf']} ｜ <b>TSPR：</b> {row['tspr_status']}（{row['tspr_support']}）<br>"
                f"<b>行動與價位：</b> 觸發突破價 <b>{row['trigger_price']}</b> ｜ ATR止損 <b>{row['stop_loss']}</b> ｜ 2R目標 <b>{row['target_price']}</b> (R:R {row['risk_reward']}) ｜ 轉勢日 <b>{row['next_turn_date']}</b>"
                f"{blocker_html}"
                f"{row['ladder_html']}"
                f"</div>",
                unsafe_allow_html=True,
            )

# ==================== Tab 3: 撈底黃金雷達 (含智能倉位計算機) ====================
with tabs[2]:
    st.subheader("🎯 撈底黃金雷達 & ATR 智能倉位計算機")
    st.caption("支援『V3 確認模式』（推薦：過濾無量陰跌飛刀）及『V9 傳統見底模式』，並內置單一倉位上限保護（≤25%總資金）。")

    c1, c2, c3 = st.columns(3)
    with c1:
        acc_size = st.number_input("組合總資金 (如 100000 USD/HKD)", min_value=1000.0, value=100000.0, step=5000.0)
    with c2:
        risk_limit = st.slider("單筆交易最大可承受虧損 (%)", 0.5, 3.0, 1.0, 0.1)
    with c3:
        radar_mode = st.selectbox("雷達篩選引擎", ["V3 右側確認模式 (V3≥50 且無風控攔截)", "V9 傳統高見底概率模式 (≥45%)"])

    max_risk_amount = acc_size * (risk_limit / 100)
    max_pos_cap = acc_size * 0.25
    st.info(f"🛡️ 嚴格風控：單筆最大止損虧損控制於 **{max_risk_amount:,.0f}** 內，且單隻股票注碼上限鎖定為總資金 25% (**{max_pos_cap:,.0f}**)。")

    if "latest_results" not in st.session_state:
        st.warning("請先在『Tab 2: 關注名單』點擊載入，雷達掃描名單會自動為你過濾生成。")
    else:
        df_results = st.session_state["latest_results"]
        if radar_mode.startswith("V3"):
            bottom_fish_df = df_results[(df_results["v3_score"] >= 50) & (df_results["v3_blockers"] == "")].copy()
        else:
            bottom_fish_df = df_results[df_results["bottom_prob"] >= 45].copy()

        if bottom_fish_df.empty:
            st.warning("目前沒有符合嚴格風控條件的撈底目標。在逆風/熊市環境下，空倉觀望亦是高勝率策略。")
        else:
            st.success(f"雷達鎖定 {len(bottom_fish_df)} 隻符合條件的目標！")
            for _, row in bottom_fish_df.iterrows():
                entry_ref = max(row["price"], row["trigger_price"]) if row["v3_action"] == "等待突破" else row["price"]
                risk_per_share = entry_ref - row["stop_loss"]
                if risk_per_share > 0 and entry_ref > 0:
                    raw_shares = int(max_risk_amount / risk_per_share)
                    cap_shares = int(max_pos_cap / entry_ref)
                    suggested_shares = min(raw_shares, cap_shares)
                    cost = suggested_shares * entry_ref
                    pos_pct = cost / acc_size * 100
                    pos_html = (
                        f"<div class='pos-box'>💰 <b>智能注碼計算</b>：參考入場價 <b>{entry_ref:.2f}</b> ｜ "
                        f"建議買入 <b>{suggested_shares} 股</b> (動用資金: <b>{cost:,.0f}</b> / 佔比 {pos_pct:.1f}%) ｜ "
                        f"ATR止損: <b>{row['stop_loss']}</b> ｜ 2R目標: <b>{row['target_price']}</b> (R:R {row['risk_reward']})</div>"
                    )
                else:
                    pos_html = f"<div class='pos-box' style='border-color:#f85149;'>⚠️ 現價太接近或低於止損位 ({row['stop_loss']})，無法計算安全注碼，請等待企穩。</div>"

                st.markdown(
                    f"<div class='good-card'>"
                    f"⭐ <b style='font-size:18px; color:#58a6ff;'>{row['ticker']} {row['name']}</b> ｜ 現價: <b>{row['price']}</b> ｜ "
                    f"V3: <b style='color:#3fb950;'>{row['v3_action']} ({row['v3_score']}分)</b> ｜ V9參考: <b>{row['bottom_prob']}%</b> "
                    f"<span style='color:#8b949e; font-size:12px;'>[{row['source']} {row['last_bar']}]</span><br>"
                    f"<b>資金與動能：</b> {row['flow_detail']} ｜ {row['rs_mtf']}<br>"
                    f"<b>行動建議：</b> 配合轉勢日 <b>{row['next_turn_date']}</b>，企穩 <b>{row['tspr_status']}</b>（{row['tspr_support']}）執行分注。<br>"
                    f"{pos_html}"
                    f"{row['ladder_html']}"
                    f"</div>",
                    unsafe_allow_html=True,
                )

# ==================== Tab 4: 深度技術圖表 ====================
with tabs[3]:
    st.subheader("📈 深度技術圖表｜多均線 × ATR 止損 × 時空交匯視覺化")
    st.caption("圖表自動繪製 **MA20 / MA50 / MA200**、**TSPR 支持線**、**ATR 動態止損線**，並以 **垂直黃虛線** 標示未來江恩轉勢日。")

    col_q1, col_q2 = st.columns([1, 4])
    with col_q1:
        default_tk = st.selectbox("快捷選擇", ["0700.HK", "9988.HK", "NVDA", "NFLX", "^HSI", "^GSPC"])
    with col_q2:
        ticker = st.text_input("輸入股票或指數代碼以查看圖表", default_tk, key="chart_tk").upper().strip()

    if ticker:
        chart_df = fetch_ohlcv(ticker, period="1y")
        if chart_df is not None and len(chart_df) > 30:
            close = extract_col(chart_df, "close")
            high = extract_col(chart_df, "high")
            low = extract_col(chart_df, "low")
            tspr_res = calc_tspr_system(chart_df)
            turn_res = predict_gann_turn_dates(chart_df, 45)

            ma20 = close.rolling(20).mean()
            ma50 = close.rolling(50).mean()
            ma200 = close.rolling(200).mean()
            atr14 = calc_atr_v3(chart_df)
            atr_stop_val = float(low.iloc[-10:].min() - 0.30 * atr14.iloc[-1]) if not pd.isna(atr14.iloc[-1]) else np.nan

            fig = make_subplots(
                rows=4, cols=1, shared_xaxes=True,
                row_heights=[0.52, 0.16, 0.16, 0.16], vertical_spacing=0.025,
            )

            fig.add_trace(go.Candlestick(
                x=chart_df.index, open=extract_col(chart_df, "open"),
                high=high, low=low, close=close, name="K線",
            ), row=1, col=1)
            fig.add_trace(go.Scatter(x=chart_df.index, y=ma20, line=dict(color="#00e5ff", width=1.2), name="MA20"), row=1, col=1)
            fig.add_trace(go.Scatter(x=chart_df.index, y=ma50, line=dict(color=C_ORANGE, width=1.3), name="MA50"), row=1, col=1)
            if len(chart_df) >= 200:
                fig.add_trace(go.Scatter(x=chart_df.index, y=ma200, line=dict(color=C_PURPLE, width=1.8), name="MA200"), row=1, col=1)

            if not pd.isna(tspr_res["active_support"]):
                line_col = "#3fb950" if not tspr_res["is_broken"] else "#ef5350"
                fig.add_hline(
                    y=tspr_res["active_support"], line_dash="dash", line_color=line_col,
                    annotation_text=f"TSPR支持 ({tspr_res['active_support']})", row=1, col=1,
                )

            if not np.isnan(atr_stop_val):
                fig.add_hline(
                    y=round(atr_stop_val, 2), line_dash="dot", line_color=C_RED,
                    annotation_text=f"ATR止損 ({atr_stop_val:.2f})", annotation_position="bottom right", row=1, col=1,
                )

            # 使用字串日期配合 add_shape + add_annotation，徹底避免 Plotly/Pandas Timestamp 報錯
            if turn_res.get("top_turns"):
                for t in turn_res["top_turns"][:2]:
                    dt_str = t["預測轉勢日期"]
                    fig.add_shape(
                        type="line", x0=dt_str, x1=dt_str, y0=0, y1=1,
                        xref="x", yref="paper", line=dict(color=C_ORANGE, width=1.5, dash="dot"),
                    )
                    fig.add_annotation(
                        x=dt_str, y=1, xref="x", yref="paper",
                        text=f"轉勢窗 {dt_str[5:]}", showarrow=False,
                        font=dict(color=C_ORANGE, size=11), yanchor="bottom",
                    )

            vol = extract_col(chart_df, "volume")
            op = extract_col(chart_df, "open")
            vol_colors = [C_GREEN if c >= o else C_RED for c, o in zip(close, op)]
            fig.add_trace(go.Bar(x=chart_df.index, y=vol, marker_color=vol_colors, name="成交量"), row=2, col=1)

            macd, sig, hist = calc_macd(close)
            fig.add_trace(go.Bar(x=chart_df.index, y=hist, marker_color=[C_GREEN if x >= 0 else C_RED for x in hist.fillna(0)], name="MACD Hist"), row=3, col=1)
            fig.add_trace(go.Scatter(x=chart_df.index, y=macd, line=dict(color=C_BLUE), name="MACD"), row=3, col=1)
            fig.add_trace(go.Scatter(x=chart_df.index, y=sig, line=dict(color=C_ORANGE), name="Signal"), row=3, col=1)

            rsi14 = calc_rsi(close)
            fig.add_trace(go.Scatter(x=chart_df.index, y=rsi14, line=dict(color=C_PURPLE, width=1.5), name="RSI(14)"), row=4, col=1)
            fig.add_hline(y=70, line_dash="dot", line_color=C_RED, row=4, col=1)
            fig.add_hline(y=30, line_dash="dot", line_color=C_GREEN, row=4, col=1)

            last_date = chart_df.index[-1]
            future_date = last_date + timedelta(days=25)
            fig.update_layout(
                xaxis=dict(range=[chart_df.index[0], future_date]),
                height=920, paper_bgcolor=C_BG, plot_bgcolor=C_BG,
                font=dict(color="#e6edf3"), xaxis_rangeslider_visible=False,
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.error("無法取得足夠的歷史 K 線資料以繪製圖表。")
