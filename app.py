import importlib
import json
import math
import os
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

# 💡 核心修復：Streamlit Cloud 熱更新時不會自動重載 sys.modules 內的本地子模組，強制按依賴順序 reload 杜絕 ImportError
import scoring_v3 as _scoring_v3_mod
_scoring_v3_mod = importlib.reload(_scoring_v3_mod)

import crash_risk as _crash_risk_mod
_crash_risk_mod = importlib.reload(_crash_risk_mod)

import backtest_v3 as _backtest_v3_mod
_backtest_v3_mod = importlib.reload(_backtest_v3_mod)

DEFAULT_STOCK_NAMES = _scoring_v3_mod.DEFAULT_STOCK_NAMES
calc_atr_v3 = _scoring_v3_mod.atr
compute_v3_price_levels = _scoring_v3_mod.compute_v3_price_levels
get_board_lot = _scoring_v3_mod.get_board_lot
score_stock_v3 = _scoring_v3_mod.score_stock_v3
calc_weekly_rsi_v3 = _scoring_v3_mod.weekly_rsi

build_factor_impact_rows = _crash_risk_mod.build_factor_impact_rows
build_learning_report = _crash_risk_mod.build_learning_report
build_macro_panel = _crash_risk_mod.build_macro_panel
compute_historical_risk_series = _crash_risk_mod.compute_historical_risk_series
compute_risk_calibration_table = _crash_risk_mod.compute_risk_calibration_table
forecast_drawdown_risk = _crash_risk_mod.forecast_drawdown_risk

evaluate_watchlist_walkforward = _backtest_v3_mod.evaluate_watchlist_walkforward
lookup_empirical_v3_winrate = _backtest_v3_mod.lookup_empirical_v3_winrate

warnings.filterwarnings("default", category=RuntimeWarning)

try:
    from futu import AuType, KLType, OpenQuoteContext, RET_OK
    FUTU_AVAILABLE = True
except ImportError:
    FUTU_AVAILABLE = False

st.set_page_config(
    page_title="📈 終極撈底與全景風控系統 V11.0 (自我學習校準 + 寬度雷達 + 智能倉位)",
    page_icon="🎯",
    layout="wide",
)

# ==================== 系統常數與配色 ====================
C_RED, C_GREEN, C_ORANGE = "#f85149", "#3fb950", "#d29922"
C_BLUE, C_PURPLE, C_GREY, C_BG = "#58a6ff", "#bc8cff", "#8b949e", "#0d1117"
AUTO_REFRESH_SEC, OHLCV_TTL, INFO_TTL = 1800, 1800, 3600
MAX_WORKERS_INFO = 8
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
    "IRX": "^IRX",
    "USDJPY": "JPY=X",
    "VHSI": "^VHSI",
    "HYG": "HYG",
    "IEF": "IEF",
    "SKEW": "^SKEW",
    "RSP": "RSP",
    "SOXX": "SOXX",
    "BTC": "BTC-USD",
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
    ("2027-02-04", "中港", "⏳ 江恩立春轉勢節氣 ＋ 春節長假前夕", "轉勢窗"),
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
                group_by="ticker", auto_adjust=True, progress=False, threads=4, timeout=20,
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


@st.cache_data(ttl=600)
def load_fundamentals_bundle():
    if os.path.exists("data/fundamentals.json"):
        try:
            with open("data/fundamentals.json", "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"fundamentals": {}, "v3_calibration": {}}


def load_prediction_ledger(path="data/prediction_log.jsonl"):
    rows = []
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        except Exception:
            pass
    return rows


@st.cache_data(ttl=INFO_TTL)
def get_full_stock_info(ticker):
    hkt_today = datetime.now(timezone(timedelta(hours=8))).date()
    bundle = load_fundamentals_bundle().get("fundamentals", {})
    cached = bundle.get(ticker)

    result = {
        "ticker": ticker,
        "name": DEFAULT_STOCK_NAMES.get(ticker, ticker),
        "pe": None,
        "pb": None,
        "roe": None,
        "board_lot": get_board_lot(ticker),
        "earnings_date": None,
        "days_to_earnings": None,
    }

    if cached:
        result["name"] = cached.get("name") or result["name"]
        result["pe"] = safe_float(cached.get("pe"))
        result["board_lot"] = get_board_lot(ticker, cached.get("board_lot"))
        ed_str = cached.get("earnings_date")
        if ed_str:
            try:
                ed_dt = datetime.strptime(ed_str[:10], "%Y-%m-%d").date()
                diff = (ed_dt - hkt_today).days
                if -2 <= diff <= 180:
                    result["earnings_date"] = ed_str[:10]
                    result["days_to_earnings"] = int(diff)
            except Exception:
                pass
        return result

    # 若本地預計算快取未命中，使用無全域鎖之獨立實例併發查詢 (徹底解除單線程排隊卡頓)
    try:
        t_obj = yf.Ticker(ticker)
        cal = t_obj.calendar
        if isinstance(cal, dict) and cal.get("Earnings Date"):
            ed_list = cal["Earnings Date"]
            ed = ed_list[0] if isinstance(ed_list, list) and ed_list else ed_list
            if isinstance(ed, (date, datetime)):
                ed_d = ed.date() if isinstance(ed, datetime) else ed
                diff = (ed_d - hkt_today).days
                if -2 <= diff <= 180:
                    result["earnings_date"] = ed_d.isoformat()
                    result["days_to_earnings"] = int(diff)
        info = t_obj.info or {}
        result["name"] = DEFAULT_STOCK_NAMES.get(ticker) or info.get("shortName") or info.get("longName") or ticker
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
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    highs, lows = np.asarray(extract_col(df, "high"), dtype=float), np.asarray(extract_col(df, "low"), dtype=float)
    pivots, n = [], len(df)
    today = pd.Timestamp(datetime.now(timezone(timedelta(hours=8))).date())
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
    結合 10Y美債、10Y-3M曲線斜率、RSP/SPX市場寬度、SOXX半導體領先度、VIX期限結構、HYG/IEF信用代理、USD/JPY套息拆倉與BTC流動性，
    並透過 Rolling IC 自我學習引擎動態校準美港股大跌風險評分 (0-100)、未來20日回調機率與深度預測。
    """
    panel = build_macro_panel(macro_map)
    hist_df = compute_historical_risk_series(panel)

    def _hist_last(col):
        if hist_df is not None and not hist_df.empty and col in hist_df:
            s = hist_df[col].dropna()
            if not s.empty:
                return float(s.iloc[-1])
        return np.nan

    vix = _hist_last("VIX")
    vix3m = _last_val(macro_map.get("VIX3M"))
    vvix = _hist_last("VVIX")
    us10y = _hist_last("US10Y")
    us10y_chg20 = _hist_last("US10Y_chg20")
    yc_spread = _hist_last("YC_SPREAD")
    yc_chg20 = _hist_last("YC_CHG20")
    breadth_20d = _hist_last("BREADTH_20D")
    soxx_rel20 = _hist_last("SOXX_REL20")
    btc_20d = _hist_last("BTC_20D")
    usdjpy = _hist_last("USDJPY")
    usdjpy_chg10 = _hist_last("USDJPY_chg10")
    dxy = _hist_last("DXY")
    vhsi = _hist_last("VHSI")
    hsi_rv20 = _hist_last("HSI_RV20")
    skew = _hist_last("SKEW")
    credit_20d = _hist_last("CREDIT_20D")

    spx_below_200 = (
        not np.isnan(_hist_last("SPX"))
        and not np.isnan(_hist_last("SPX_MA200"))
        and _hist_last("SPX") < _hist_last("SPX_MA200")
    )
    hsi_below_200 = (
        not np.isnan(_hist_last("HSI"))
        and not np.isnan(_hist_last("HSI_MA200"))
        and _hist_last("HSI") < _hist_last("HSI_MA200")
    )

    us_score = int(round(_hist_last("us_score"))) if not np.isnan(_hist_last("us_score")) else 15
    hk_score = int(round(_hist_last("hk_score"))) if not np.isnan(_hist_last("hk_score")) else 15
    us_learn_delta = _hist_last("us_learn_delta")
    hk_learn_delta = _hist_last("hk_learn_delta")

    us_triggers = []
    if not np.isnan(us10y):
        if us10y >= 5.15:
            us_triggers.append(f"🔴 10Y美債突破極限紅線 ({us10y:.2f}%)")
        elif us10y >= 4.85:
            us_triggers.append(f"🟠 10Y美債處於高壓區 ({us10y:.2f}%)")
    if not np.isnan(us10y_chg20) and us10y_chg20 >= 0.25:
        us_triggers.append(f"🟠 10Y美債 20日急升 {us10y_chg20:+.2f}%")
    if not np.isnan(yc_chg20) and yc_chg20 >= 0.30:
        us_triggers.append(f"🔴 10Y-3M 殖利率曲線急速陡峭化 ({yc_chg20:+.2f}%)")
    if not np.isnan(breadth_20d) and breadth_20d <= -2.0:
        us_triggers.append(f"🔴 RSP/SPX 市場內部寬度撕裂 ({breadth_20d:+.2f}%)")
    if not np.isnan(soxx_rel20) and soxx_rel20 <= -4.5:
        us_triggers.append(f"🟠 SOXX 半導體領軍動能失速 ({soxx_rel20:+.2f}%)")
    if not np.isnan(vix):
        if vix >= 30:
            us_triggers.append(f"🔴 VIX 恐慌飆升 ({vix:.2f})")
        elif vix >= 20:
            us_triggers.append(f"🟡 VIX 進入警戒區 ({vix:.2f})")
    if not np.isnan(vix) and not np.isnan(vix3m) and vix3m > 0 and (vix / vix3m) >= 1.0:
        us_triggers.append(f"🔴 VIX/VIX3M 期限結構倒掛 ({vix/vix3m:.2f})")
    if not np.isnan(vvix) and vvix >= 102:
        us_triggers.append(f"🟠 VVIX 尾端波動升溫 ({vvix:.1f})")
    if not np.isnan(skew) and skew >= 150:
        us_triggers.append(f"🟠 CBOE SKEW 尾端對沖擁擠 ({skew:.1f})")
    if not np.isnan(btc_20d) and btc_20d <= -15.0:
        us_triggers.append(f"🟠 BTC 20D 急跌反映邊際流動性退潮 ({btc_20d:+.1f}%)")
    if not np.isnan(usdjpy) and usdjpy >= 160.0:
        us_triggers.append(f"🟠 USD/JPY 觸及 160 日央行干預警戒 ({usdjpy:.2f})")
    if not np.isnan(usdjpy_chg10) and usdjpy_chg10 <= -2.0:
        us_triggers.append(f"🔴 日圓 10日急升套息拆倉 ({usdjpy_chg10:+.2f}%)")
    if not np.isnan(credit_20d) and credit_20d <= -2.0:
        us_triggers.append(f"🔴 高收益信用利差代理走闊 (HYG/IEF 20D: {credit_20d:+.2f}%)")
    if spx_below_200:
        us_triggers.append("🟠 標普500 跌破 200 天牛熊分界線")

    hk_triggers = []
    if not np.isnan(vhsi):
        if vhsi >= 24:
            hk_triggers.append(f"🔴 恒指波幅指數 VHSI 進入恐慌 ({vhsi:.2f})")
        elif vhsi >= 20:
            hk_triggers.append(f"🟡 VHSI 偏高警戒 ({vhsi:.2f})")
    elif not np.isnan(hsi_rv20):
        if hsi_rv20 >= 24:
            hk_triggers.append(f"🔴 恒指 20日已實現波幅飆升 ({hsi_rv20:.1f}%)")
        elif hsi_rv20 >= 20:
            hk_triggers.append(f"🟡 恒指 20日已實現波幅偏高 ({hsi_rv20:.1f}%)")
    if hsi_below_200:
        hk_triggers.append("🟠 恒指處於 200 天線下方弱勢區")
    if not np.isnan(dxy) and dxy >= 106.0:
        hk_triggers.append(f"🟠 強美元壓制新興市場流動性 (DXY {dxy:.2f})")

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

    us_forecast = forecast_drawdown_risk(
        us_score,
        hist_df["us_score"] if "us_score" in hist_df else pd.Series(dtype=float),
        hist_df["SPX"] if "SPX" in hist_df else None,
        horizon=20,
    )
    hk_forecast = forecast_drawdown_risk(
        hk_score,
        hist_df["hk_score"] if "hk_score" in hist_df else pd.Series(dtype=float),
        hist_df["HSI"] if "HSI" in hist_df else None,
        horizon=20,
    )
    factor_rows = build_factor_impact_rows(hist_df)
    learning_rows = build_learning_report(hist_df)
    us_cal_df = compute_risk_calibration_table(
        hist_df["us_score"] if "us_score" in hist_df else pd.Series(dtype=float),
        hist_df["SPX"] if "SPX" in hist_df else None,
    )
    hk_cal_df = compute_risk_calibration_table(
        hist_df["hk_score"] if "hk_score" in hist_df else pd.Series(dtype=float),
        hist_df["HSI"] if "HSI" in hist_df else None,
    )

    return {
        "vix": vix, "vix3m": vix3m, "vvix": vvix, "us10y": us10y,
        "yc_spread": yc_spread, "breadth_20d": breadth_20d, "soxx_rel20": soxx_rel20,
        "usdjpy": usdjpy, "dxy": dxy, "vhsi": vhsi, "hsi_rv20": hsi_rv20,
        "skew": skew, "credit_20d": credit_20d,
        "us_score": us_score, "us_badge": _badge(us_score), "us_triggers": us_triggers, "us_regime": us_regime,
        "hk_score": hk_score, "hk_badge": _badge(hk_score), "hk_triggers": hk_triggers, "hk_regime": hk_regime,
        "us_learn_delta": 0.0 if np.isnan(us_learn_delta) else us_learn_delta,
        "hk_learn_delta": 0.0 if np.isnan(hk_learn_delta) else hk_learn_delta,
        "hist_df": hist_df,
        "us_forecast": us_forecast,
        "hk_forecast": hk_forecast,
        "factor_rows": factor_rows,
        "learning_rows": learning_rows,
        "us_cal_df": us_cal_df,
        "hk_cal_df": hk_cal_df,
    }


def get_upcoming_events_df(days_ahead=95):
    today = datetime.now(timezone(timedelta(hours=8))).date()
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
def decision_engine(ticker, df, info, benchmark_df, market_code="US", regime="bull_pullback", v3_cal_map=None):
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

    w_rsi_s = calc_weekly_rsi_v3(close)
    w_rsi = safe_float(w_rsi_s.iloc[-1], 50) if len(w_rsi_s) > 0 else 50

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

    days_to_earn = info.get("days_to_earnings")
    if days_to_earn is not None:
        try:
            days_to_earn = int(days_to_earn)
        except Exception:
            days_to_earn = None

    # V3 機構級確認評分引擎 (含財報前夕防跳空保護)
    bench_series = extract_col(benchmark_df, "close") if benchmark_df is not None else None
    v3 = score_stock_v3(
        df, regime=regime, benchmark_close=bench_series,
        market=market_code, days_to_earnings=days_to_earn,
    )

    pe = safe_float(info.get("pe"))
    pe_str = f"{pe:.1f}" if pe > 0 else "N/A"
    board_lot = get_board_lot(ticker, info.get("board_lot"))

    if days_to_earn is not None and 0 <= days_to_earn <= 5:
        earn_tag = f"💣 {days_to_earn}日後財報"
    elif days_to_earn is not None and 6 <= days_to_earn <= 14:
        earn_tag = f"📅 {days_to_earn}日後財報"
    elif info.get("earnings_date"):
        earn_tag = info["earnings_date"][5:]
    else:
        earn_tag = "—"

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

    above_ma50 = bool(len(close) >= 50 and price > float(close.rolling(50).mean().iloc[-1]))
    above_ma200 = bool(len(close) >= 200 and price > float(close.rolling(200).mean().iloc[-1]))

    return {
        "ticker": ticker,
        "name": info.get("name", DEFAULT_STOCK_NAMES.get(ticker, ticker)),
        "price": round(price, 2),
        "high52": round(high52, 2),
        "last_bar": last_bar,
        "source": source,
        "pe": pe_str,
        "board_lot": board_lot,
        "days_to_earnings": days_to_earn,
        "earnings_tag": earn_tag,
        "bottom_prob": bottom_prob,
        "v3_action": v3.action,
        "v3_score": v3.total_score,
        "v3_emp_stat": lookup_empirical_v3_winrate(v3.total_score, v3_cal_map),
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
        "above_ma50": above_ma50,
        "above_ma200": above_ma200,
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
    st.markdown("## ⚙️ 系統控制 (V11.0)")
    market = st.radio("市場選擇", ["🇺🇸 核心與美股", "🇭🇰 港股"], index=0)
    if quote_ctx:
        st.success("✅ 富途實時行情已連接")
    else:
        st.info("ℹ️ 使用 Yahoo 批量安全報價 + 預計算快取")
    if st.button("🔄 立即刷新快取 (清除舊報價)", type="primary"):
        st.cache_data.clear()
        for _k in ("latest_results", "latest_results_market", "latest_walkforward_trades", "latest_v3_cal"):
            st.session_state.pop(_k, None)
        st.rerun()
    st.markdown("---")
    st.caption(
        "V11.0 自我進化核心：\n"
        "1. Rolling IC 因子權重自適應學習\n"
        "2. RSP/SPX 內部寬度 + 10Y-3M 陡峭化\n"
        "3. 港股每手股數對齊 + 財報前夕防雷\n"
        "4. 預測覆盤帳本與扣費實盤回測"
    )
    try:
        if os.path.exists("data/stocks.json"):
            with open("data/stocks.json", "r", encoding="utf-8") as _f:
                _snap = json.load(_f)
            _upd = str(_snap.get("updated", ""))[:16].replace("T", " ")
            if _upd:
                st.caption(f"📦 本地快照更新：{_upd} UTC")
    except Exception:
        pass

market_code = "US" if market == "🇺🇸 核心與美股" else "HK"
idx_tk = "^GSPC" if market_code == "US" else "^HSI"
macro_map = fetch_batch_ohlcv(tuple(MACRO_TICKERS.values()), period="2y")
macro_by_key = {k: macro_map.get(v) for k, v in MACRO_TICKERS.items()}
risk_info = calc_crash_risk_engine(macro_by_key)
benchmark_df = macro_by_key["SPX"] if market_code == "US" else macro_by_key["HSI"]
if benchmark_df is None:
    benchmark_df = fetch_ohlcv(idx_tk, period="2y")
active_regime = risk_info["us_regime"] if market_code == "US" else risk_info["hk_regime"]

hkt_now = datetime.now(timezone(timedelta(hours=8)))
st.markdown("# 🎯 終極撈底與全景風控系統 V11.0")
st.caption(
    f"Rolling IC 自我學習校準 + 跨資產寬度大跌預警 + V3右側確認 + 港美實盤倉位｜頁面生成：{hkt_now.strftime('%Y-%m-%d %H:%M:%S')} HKT"
)

tabs = st.tabs([
    "🌍 大市風控與轉勢日曆",
    "📊 關注名單總排行 (V3+階梯)",
    "🎯 撈底黃金雷達 (含智能倉位)",
    "📈 深度技術圖表 (多均線+ATR)",
    "🧠 自我學習與實盤驗證",
])

# ==================== Tab 1: 大市深度分析 & 大跌風險雷達 ====================
with tabs[0]:
    st.subheader("🚨 跨資產大跌風險儀表板 (Daily Crash Risk Radar — Rolling IC 自適應版)")
    r_cols = st.columns(7)
    r_cols[0].metric("美股大跌風險分", f"{risk_info['us_score']}/100", f"{risk_info['us_badge']} (學習{risk_info['us_learn_delta']:+.1f})")
    r_cols[1].metric("港股大跌風險分", f"{risk_info['hk_score']}/100", f"{risk_info['hk_badge']} (學習{risk_info['hk_learn_delta']:+.1f})")
    r_cols[2].metric("10Y 美債孳息率", f"{risk_info['us10y']:.2f}%" if not np.isnan(risk_info["us10y"]) else "N/A", f"曲線:{risk_info['yc_spread']:+.2f}%" if not np.isnan(risk_info["yc_spread"]) else "紅線 ≥5.15%")
    vix_ratio_str = (
        f"VIX3M比: {risk_info['vix']/risk_info['vix3m']:.2f}"
        if (not np.isnan(risk_info["vix"]) and not np.isnan(risk_info["vix3m"]) and risk_info["vix3m"] > 0)
        else "期限正常"
    )
    r_cols[3].metric("VIX 恐慌指數", f"{risk_info['vix']:.2f}" if not np.isnan(risk_info["vix"]) else "N/A", vix_ratio_str)
    r_cols[4].metric("RSP/SPX 內部寬度", f"{risk_info['breadth_20d']:+.2f}%" if not np.isnan(risk_info["breadth_20d"]) else "N/A", "紅線 ≤-2.0%")
    r_cols[5].metric("USD/JPY 匯率", f"{risk_info['usdjpy']:.2f}" if not np.isnan(risk_info["usdjpy"]) else "N/A", "干預線 160.0")
    r_cols[6].metric("HYG/IEF 20D信用", f"{risk_info['credit_20d']:+.2f}%" if not np.isnan(risk_info["credit_20d"]) else "N/A", "紅線 ≤-2.0%")

    # 1. 未來 20 日回調機率與深度預測
    us_fc, hk_fc = risk_info["us_forecast"], risk_info["hk_forecast"]
    fc_cols = st.columns(2)
    for fc_col, title, sc, badge, fc in [
        (fc_cols[0], "🇺🇸 美股 (SPX) 未來 20 個交易日下跌預測", risk_info["us_score"], risk_info["us_badge"], us_fc),
        (fc_cols[1], "🇭🇰 港股 (HSI) 未來 20 個交易日下跌預測", risk_info["hk_score"], risk_info["hk_badge"], hk_fc),
    ]:
        with fc_col:
            worst_str = f" ｜ 歷史極端最差: <b>{fc['historical_worst_dd']}%</b>" if fc["historical_worst_dd"] is not None else ""
            border_col = C_RED if sc >= 75 else (C_ORANGE if sc >= 60 else (C_BLUE if sc >= 40 else C_GREEN))
            st.markdown(
                f"<div class='risk-banner' style='border-left:5px solid {border_col};'>"
                f"<b style='font-size:16px;'>{title}</b> <span style='color:#8b949e;'>({badge})</span><br><br>"
                f"📉 <b>回調 ≥5% 機率：</b> <b style='font-size:18px;color:{border_col};'>{fc['prob_pullback_5']}%</b> ｜ "
                f"<b>深度回調 ≥10% 機率：</b> <b style='font-size:18px;color:{C_RED if fc['prob_pullback_10']>=30 else '#e6edf3'};'>{fc['prob_pullback_10']}%</b><br>"
                f"📏 <b>預估潛在回調深度：</b> 中位數 <b>{fc['expected_median_dd']}%</b> ｜ 壓力情境(75%分位) <b style='color:{C_ORANGE};'>{fc['expected_stress_dd']}%</b>{worst_str}<br>"
                f"🛡️ <b>倉位防禦建議：</b> {fc['stance']}<br>"
                f"<span style='color:#8b949e;font-size:12px;'>校準依據：{fc['calibration_note']}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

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

    # 2. 核心宏觀驅動因子與傳導影響拆解
    if risk_info["factor_rows"]:
        with st.expander("🔍 核心宏觀與內部寬度因子拆解：如何影響股市？ (含自我學習倍率)", expanded=True):
            st.dataframe(pd.DataFrame(risk_info["factor_rows"]), use_container_width=True, hide_index=True)

    # 3. 跨資產風險走勢 × 大盤指數 × 核心因子比較圖
    hist_df = risk_info.get("hist_df")
    if hist_df is not None and not hist_df.empty:
        st.markdown("#### 📈 大跌風險走勢 × 大盤指數 × 核心因子對比")
        ctl_c1, ctl_c2, ctl_c3 = st.columns([1.2, 1.0, 2.3])
        with ctl_c1:
            radar_mkt = st.selectbox("對比大盤指數", ["🇺🇸 標普500 (SPX)", "🇺🇸 納斯達克 (NDX)", "🇭🇰 恒生指數 (HSI)"], key="radar_mkt")
        with ctl_c2:
            radar_win = st.selectbox("觀察時間範圍", ["近 3 個月", "近 6 個月", "近 1 年", "近 2 年"], index=2, key="radar_win")
        with ctl_c3:
            avail_factors = [
                c for c in [
                    "US10Y", "YC_SPREAD", "VIX", "VIX_RATIO", "BREADTH_20D", "SOXX_REL20",
                    "CREDIT_20D", "USDJPY", "DXY", "BTC_20D", "SKEW", "VVIX", "VHSI", "HSI_RV20",
                ]
                if c in hist_df and hist_df[c].notna().sum() > 10
            ]
            default_factors = [c for c in ["VIX", "US10Y", "BREADTH_20D", "CREDIT_20D"] if c in avail_factors][:3]
            sel_factors = st.multiselect("疊加比較核心宏觀因子 (Z-Score標準化)", avail_factors, default=default_factors, key="radar_factors")

        win_days_map = {"近 3 個月": 65, "近 6 個月": 130, "近 1 年": 252, "近 2 年": 520}
        plot_df = hist_df.tail(win_days_map[radar_win]).copy()

        is_hk_chart = "HSI" in radar_mkt
        idx_col = "HSI" if is_hk_chart else ("NDX" if "NDX" in radar_mkt else "SPX")
        score_col = "hk_score" if is_hk_chart else "us_score"

        if idx_col in plot_df and plot_df[idx_col].notna().sum() > 5:
            fig_radar = make_subplots(
                rows=2, cols=1, shared_xaxes=True,
                row_heights=[0.58, 0.42], vertical_spacing=0.06,
                subplot_titles=(f"{radar_mkt} 走勢與均線", f"{'港股' if is_hk_chart else '美股'} 每日大跌風險評分走勢 (0-100)"),
            )
            idx_s = plot_df[idx_col].dropna()
            fig_radar.add_trace(go.Scatter(x=idx_s.index, y=idx_s, line=dict(color=C_BLUE, width=2), name=idx_col), row=1, col=1)
            ma50_full = hist_df[idx_col].rolling(50, min_periods=30).mean().reindex(plot_df.index)
            ma200_full = hist_df[idx_col].rolling(200, min_periods=120).mean().reindex(plot_df.index)
            if ma50_full.notna().any():
                fig_radar.add_trace(go.Scatter(x=ma50_full.index, y=ma50_full, line=dict(color=C_ORANGE, width=1.2, dash="dot"), name="MA50"), row=1, col=1)
            if ma200_full.notna().any():
                fig_radar.add_trace(go.Scatter(x=ma200_full.index, y=ma200_full, line=dict(color=C_PURPLE, width=1.5), name="MA200"), row=1, col=1)

            sc_s = plot_df[score_col].dropna()
            fig_radar.add_trace(
                go.Scatter(
                    x=sc_s.index, y=sc_s,
                    line=dict(color="#f85149", width=2),
                    fill="tozeroy", fillcolor="rgba(248, 81, 73, 0.15)",
                    name="大跌風險分",
                ),
                row=2, col=1,
            )
            fig_radar.add_hrect(y0=0, y1=40, fillcolor="rgba(63,185,80,0.08)", line_width=0, row=2, col=1)
            fig_radar.add_hrect(y0=40, y1=60, fillcolor="rgba(210,153,34,0.08)", line_width=0, row=2, col=1)
            fig_radar.add_hrect(y0=60, y1=75, fillcolor="rgba(255,140,0,0.10)", line_width=0, row=2, col=1)
            fig_radar.add_hrect(y0=75, y1=100, fillcolor="rgba(248,81,73,0.12)", line_width=0, row=2, col=1)
            fig_radar.add_hline(y=60, line_dash="dash", line_color=C_ORANGE, annotation_text="警戒線 60", row=2, col=1)
            fig_radar.add_hline(y=75, line_dash="dash", line_color=C_RED, annotation_text="高危線 75", row=2, col=1)
            fig_radar.update_yaxes(range=[0, 100], row=2, col=1)
            fig_radar.update_layout(
                height=520, paper_bgcolor=C_BG, plot_bgcolor=C_BG,
                font=dict(color="#e6edf3"), margin=dict(l=10, r=10, t=35, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        if sel_factors and idx_col in plot_df:
            fig_cmp = go.Figure()
            idx_z = (plot_df[idx_col] - plot_df[idx_col].mean()) / (plot_df[idx_col].std() or 1.0)
            fig_cmp.add_trace(go.Scatter(x=idx_z.index, y=idx_z, line=dict(color="#ffffff", width=2.2), name=f"{idx_col} (標準化)"))
            palette = [C_RED, C_ORANGE, C_BLUE, C_PURPLE, C_GREEN, "#ff79c6", "#00e5ff", "#f1fa8c"]
            for i, fc_col in enumerate(sel_factors):
                s_raw = plot_df[fc_col].dropna()
                if s_raw.std() and s_raw.std() > 0:
                    s_z = (s_raw - s_raw.mean()) / s_raw.std()
                    fig_cmp.add_trace(go.Scatter(x=s_z.index, y=s_z, line=dict(color=palette[i % len(palette)], width=1.5), name=fc_col))
            fig_cmp.add_hline(y=0, line_dash="dot", line_color=C_GREY)
            fig_cmp.update_layout(
                title="核心風險因子 vs 大盤指數 (Z-Score 標準化同軸比較：數值 > +1.5σ 代表顯著異常偏離)",
                height=340, paper_bgcolor=C_BG, plot_bgcolor=C_BG,
                font=dict(color="#e6edf3"), margin=dict(l=10, r=10, t=40, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_cmp, use_container_width=True)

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

def get_ticker_sector(ticker: str) -> str:
    semi = {"NVDA", "AMD", "TSM", "AVGO", "ASML", "QCOM", "INTC", "AMAT", "LRCX", "MU", "0981.HK", "2382.HK"}
    big_tech = {"AAPL", "MSFT", "GOOGL", "META", "AMZN", "NFLX", "ORCL", "CRM", "PLTR", "UBER", "9988.HK", "0700.HK", "3690.HK", "1810.HK", "9618.HK", "9999.HK", "PDD"}
    fin = {"JPM", "BAC", "GS", "MS", "BRK-B", "PYPL", "0005.HK", "0939.HK", "1398.HK", "3988.HK", "0388.HK", "2318.HK", "1299.HK", "2628.HK", "0011.HK"}
    ev_auto = {"TSLA", "0175.HK", "1211.HK"}
    health = {"UNH", "JNJ", "PFE", "LLY"}
    etf = {"SPCX", "3033.HK", "2800.HK"}
    if ticker in semi:
        return "半導體/AI硬體"
    if ticker in big_tech:
        return "大型科技/互聯網"
    if ticker in fin:
        return "金融/保險/交易所"
    if ticker in ev_auto:
        return "新能源/車企"
    if ticker in health:
        return "醫療健康"
    if ticker in etf:
        return "ETF/指數"
    return "傳統藍籌/其他"


def _calc_position_plan(row, market_code, max_risk_amount, max_pos_cap):
    """計算實盤注碼：支援港股『整手股數 (Board Lot)』對齊，防止產生無法正價成交之碎股，並檢查 1 手最低門檻。"""
    entry_ref = max(row["price"], row["trigger_price"]) if row["v3_action"] == "等待突破" else row["price"]
    risk_per_share = entry_ref - row["stop_loss"]
    lot_size = int(row.get("board_lot") or get_board_lot(row["ticker"])) if market_code == "HK" else 1

    if risk_per_share <= 0 or entry_ref <= 0:
        return {"valid": False, "entry_ref": entry_ref, "shares": 0, "lots": 0, "lot_size": lot_size, "cost": 0.0, "reason": "stop_invalid"}

    raw_shares = int(max_risk_amount / risk_per_share)
    cap_shares = int(max_pos_cap / entry_ref)
    max_allowed_shares = min(raw_shares, cap_shares)

    if market_code == "HK" and lot_size > 1:
        lots = max_allowed_shares // lot_size
        shares = lots * lot_size
        one_lot_cost = lot_size * entry_ref
        one_lot_risk = lot_size * risk_per_share
        if lots < 1:
            return {
                "valid": False,
                "entry_ref": entry_ref,
                "shares": 0,
                "lots": 0,
                "lot_size": lot_size,
                "cost": 0.0,
                "one_lot_cost": one_lot_cost,
                "one_lot_risk": one_lot_risk,
                "reason": "lot_exceeds_cap",
            }
    else:
        shares = max_allowed_shares
        lots = shares
        if shares < 1:
            return {"valid": False, "entry_ref": entry_ref, "shares": 0, "lots": 0, "lot_size": 1, "cost": 0.0, "reason": "share_exceeds_cap"}

    return {
        "valid": True,
        "entry_ref": entry_ref,
        "shares": shares,
        "lots": lots,
        "lot_size": lot_size,
        "cost": shares * entry_ref,
        "reason": "ok",
    }


def run_watchlist_scan(tickers, active_pinned, benchmark_df, market_code, active_regime):
    progress = st.progress(0, text="正在批量下載 2 年日線以校準報價與 V3 實證勝率...")
    data_map = fetch_batch_ohlcv(tuple(tickers), period="2y")
    progress.progress(45, text="高速載入基本面估值與財報日防雷快取...")

    info_map = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS_INFO) as executor:
        for fut in as_completed({executor.submit(get_full_stock_info, tk): tk for tk in tickers}):
            res_info = fut.result()
            info_map[res_info["ticker"]] = res_info

    progress.progress(68, text="執行 Walk-Forward 歷史勝率自我校準...")
    bundle_cal = load_fundamentals_bundle().get("v3_calibration", {}).get(market_code)
    wf_trades_df, live_cal_map = evaluate_watchlist_walkforward(data_map, benchmark_df, step=5, horizon=20)
    active_cal_map = live_cal_map if live_cal_map else bundle_cal

    progress.progress(85, text="運算 V3 右側確認引擎與江恩共振模型...")
    results = []
    for tk in tickers:
        res = decision_engine(
            tk, data_map.get(tk), info_map.get(tk, {}),
            benchmark_df, market_code=market_code, regime=active_regime, v3_cal_map=active_cal_map,
        )
        if res:
            res["sector"] = get_ticker_sector(tk)
            results.append(res)
    progress.empty()

    if results:
        df_results = pd.DataFrame(results)
        df_results["置頂"] = df_results["ticker"].apply(lambda x: "📌" if x in active_pinned else "")
        df_results = df_results.sort_values(["置頂", "v3_score", "bottom_prob"], ascending=[False, False, False])
        st.session_state["latest_results"] = df_results
        st.session_state["latest_results_market"] = market_code
        st.session_state["latest_walkforward_trades"] = wf_trades_df
        st.session_state["latest_v3_cal"] = active_cal_map
        return df_results
    return None


has_valid_market_results = (
    "latest_results" in st.session_state
    and st.session_state.get("latest_results_market") == market_code
)

# ==================== Tab 2: 關注名單總排行 ====================
with tabs[1]:
    st.subheader("📊 關注名單：V3 右側確認評分 + 實證勝率 + 全景階梯總排行")
    st.caption("已升級 2 年歷史校準、財報前夕防跳空攔截、關注名單內部市場寬度監測，並徹底隔離美港股切換狀態。")

    tickers = US_WATCHLIST if market_code == "US" else HK_WATCHLIST
    active_pinned = US_PINNED if market_code == "US" else HK_PINNED

    if st.button("🚀 載入並分析全名單 (含 Walk-Forward 勝率校準)", type="primary", key="rank_btn"):
        run_watchlist_scan(tickers, active_pinned, benchmark_df, market_code, active_regime)
        st.rerun()

    if has_valid_market_results:
        df_results = st.session_state["latest_results"]
        pct_ma50 = float(df_results["above_ma50"].mean() * 100.0) if "above_ma50" in df_results else 0.0
        pct_ma200 = float(df_results["above_ma200"].mean() * 100.0) if "above_ma200" in df_results else 0.0
        breadth_state = "🟢 內部結構健康" if pct_ma50 >= 55 else ("🟡 內部動能分化" if pct_ma50 >= 35 else "🔴 內部大面積破位(超賣或弱勢)")

        st.info(
            f"🧭 **關注名單內部寬度 ({market_code})**：站上 MA50 比例 **{pct_ma50:.1f}%** ｜ "
            f"站上 MA200 比例 **{pct_ma200:.1f}%** ｜ 診斷：**{breadth_state}**"
        )

        filter_mode = st.radio(
            "顯示篩選",
            ["全部名單", "僅看可小量試倉 / 等待突破 / 觀察", "僅看📌置頂名單"],
            horizontal=True,
        )
        view_df = df_results.copy()
        if filter_mode == "僅看可小量試倉 / 等待突破 / 觀察":
            view_df = view_df[view_df["v3_action"].isin(["可小量試倉", "等待突破", "觀察", "財報前觀望"])]
        elif filter_mode == "僅看📌置頂名單":
            view_df = view_df[view_df["置頂"] == "📌"]

        display_df = view_df[[
            "置頂", "ticker", "name", "price", "high52", "drawdown",
            "v3_action", "v3_score", "v3_emp_stat", "bottom_prob",
            "trigger_price", "stop_loss", "target_price", "risk_reward",
            "earnings_tag", "pe", "flow_detail", "tspr_status", "next_turn_date", "last_bar", "source",
        ]].rename(columns={
            "ticker": "代碼", "name": "名稱", "price": "現價", "high52": "52周高位", "drawdown": "回調%",
            "v3_action": "V3建議", "v3_score": "V3總分", "v3_emp_stat": "歷史同分位實測", "bottom_prob": "V9見底%",
            "trigger_price": "觸發買入價", "stop_loss": "ATR止損", "target_price": "2R目標價", "risk_reward": "盈虧比",
            "earnings_tag": "財報窗", "pe": "PE", "flow_detail": "資金流", "tspr_status": "TSPR 狀態",
            "next_turn_date": "下個轉勢日", "last_bar": "報價日期", "source": "來源",
        })

        st.success(f"報價與歷史勝率校準完成！（當前市場 Regime：{active_regime}｜共顯示 {len(display_df)} 隻）")
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        st.markdown("### 📌 置頂專屬名單：深度回調階梯與 V3 診斷")
        pinned_results = df_results[df_results["置頂"] == "📌"]
        for _, row in pinned_results.iterrows():
            prob_color = "#3fb950" if row["v3_score"] >= 60 else ("#d29922" if row["v3_score"] >= 45 else "#f85149")
            blocker_html = f"<br><span style='color:#f85149;'>⛔ 風控攔截：{row['v3_blockers']}</span>" if row["v3_blockers"] else ""
            lot_info = f" ｜ 每手: <b>{row['board_lot']}股</b>" if market_code == "HK" else ""
            earn_info = f" ｜ 財報: <b>{row['earnings_tag']}</b>" if row["earnings_tag"] != "—" else ""
            st.markdown(
                f"<div class='decision-card'>"
                f"⭐ <b style='font-size:18px; color:#58a6ff;'>{row['ticker']} {row['name']}</b> ｜ 現價: <b>{row['price']}</b> (52周高: {row['high52']} / {row['drawdown']}%) ｜ "
                f"V3評級: <b style='color:{prob_color}; font-size:16px;'>{row['v3_action']} ({row['v3_score']}分｜{row['v3_emp_stat']})</b> ｜ V9參考: <b>{row['bottom_prob']}%</b> ｜ PE: <b>{row['pe']}</b>{lot_info}{earn_info} "
                f"<span style='color:#8b949e; font-size:12px;'>[{row['source']} {row['last_bar']}]</span><br>"
                f"<b>V3 結構分拆：</b> 底部({row['v3_bottom']}) + 確認({row['v3_confirm']}) + 質量({row['v3_quality']}) + 風控扣分({row['v3_risk_deduct']}) ｜ <b>依據：</b> {row['v3_reasons']}<br>"
                f"<b>資金與動能：</b> {row['flow_detail']} ｜ {row['rs_mtf']} ｜ <b>TSPR：</b> {row['tspr_status']}（{row['tspr_support']}）<br>"
                f"<b>行動與價位：</b> 觸發突破價 <b>{row['trigger_price']}</b> ｜ ATR止損 <b>{row['stop_loss']}</b> ｜ 2R目標 <b>{row['target_price']}</b> (R:R {row['risk_reward']}) ｜ 轉勢日 <b>{row['next_turn_date']}</b>"
                f"{blocker_html}"
                f"{row['ladder_html']}"
                f"</div>",
                unsafe_allow_html=True,
            )
    elif "latest_results" in st.session_state:
        st.info(f"您已切換至 **{market}**，請點擊上方按鈕載入該市場名單。")

# ==================== Tab 3: 撈底黃金雷達 (含智能倉位計算機) ====================
with tabs[2]:
    st.subheader("🎯 撈底黃金雷達 & 港美實盤 ATR 智能倉位計算機")
    st.caption("內置『港股整手股數 (Board Lot) 對齊』（杜絕碎股）、『財報前 5 日跳空避險』、單一倉位 ≤25%、動態總倉位上限與板塊集中度警示。")

    active_risk_score = risk_info["us_score"] if market_code == "US" else risk_info["hk_score"]
    total_cap_pct = 30 if active_risk_score >= 75 else (55 if active_risk_score >= 60 else (75 if active_risk_score >= 40 else 100))
    ccy = "USD" if market_code == "US" else "HKD"

    c1, c2, c3 = st.columns(3)
    with c1:
        default_cap = 100000.0 if market_code == "US" else 500000.0
        acc_size = st.number_input(f"組合總資金 ({ccy})", min_value=1000.0, value=default_cap, step=10000.0, key=f"cap_{market_code}")
    with c2:
        risk_limit = st.slider("單筆交易最大可承受虧損 (%)", 0.5, 3.0, 1.0, 0.1)
    with c3:
        radar_mode = st.selectbox("雷達篩選引擎", ["V3 右側確認模式 (V3≥50 且無風控攔截)", "V9 傳統高見底概率模式 (≥45%)"])

    max_risk_amount = acc_size * (risk_limit / 100)
    max_pos_cap = acc_size * 0.25
    st.info(
        f"🛡️ 嚴格風控：單筆最大止損虧損控制於 **{max_risk_amount:,.0f} {ccy}** 內，單隻上限 25% (**{max_pos_cap:,.0f} {ccy}**)；"
        f"聯動大市風險分 (**{active_risk_score}/100**)，建議組合總倉位上限為 **{total_cap_pct}%** (**{acc_size * total_cap_pct / 100:,.0f} {ccy}**)。"
    )

    tickers_t3 = US_WATCHLIST if market_code == "US" else HK_WATCHLIST
    pinned_t3 = US_PINNED if market_code == "US" else HK_PINNED

    if not has_valid_market_results:
        st.warning(f"尚未載入 **{market}** 名單數據，您可以直接在此一鍵掃描。")
        if st.button("🚀 立即掃描關注名單", type="primary", key="radar_scan_btn"):
            run_watchlist_scan(tickers_t3, pinned_t3, benchmark_df, market_code, active_regime)
            st.rerun()
    else:
        df_results = st.session_state["latest_results"]
        if radar_mode.startswith("V3"):
            bottom_fish_df = df_results[(df_results["v3_score"] >= 50) & (df_results["v3_blockers"] == "")].copy()
        else:
            bottom_fish_df = df_results[df_results["bottom_prob"] >= 45].copy()

        if bottom_fish_df.empty:
            st.warning("目前沒有符合嚴格風控條件的撈底目標。在逆風/熊市環境下，空倉觀望亦是高勝率策略。")
        else:
            sector_costs = {}
            sector_counts = {}
            total_planned_cost = 0.0
            plans = {}
            for _, row in bottom_fish_df.iterrows():
                plan = _calc_position_plan(row, market_code, max_risk_amount, max_pos_cap)
                plans[row["ticker"]] = plan
                if plan["valid"] and row["v3_action"] != "財報前觀望":
                    sec = row.get("sector") or get_ticker_sector(row["ticker"])
                    sector_costs[sec] = sector_costs.get(sec, 0.0) + plan["cost"]
                    sector_counts[sec] = sector_counts.get(sec, 0) + 1
                    total_planned_cost += plan["cost"]

            total_planned_pct = (total_planned_cost / acc_size) * 100.0
            st.success(f"雷達鎖定 {len(bottom_fish_df)} 隻符合條件的目標！可執行整手/整股建倉合計動用 **{total_planned_cost:,.0f} {ccy}**（佔總資金 **{total_planned_pct:.1f}%**）。")

            if total_planned_pct > total_cap_pct:
                st.warning(
                    f"⚠️ **總倉位超限警示**：候選標的合計建議資金佔比 ({total_planned_pct:.1f}%) 超過當前大市風險等級允許上限 ({total_cap_pct}%)，"
                    "請優先挑選 V3 評分與實證勝率最高者，或等比例縮減注碼。"
                )

            concentrated = [
                f"{sec} ({cnt} 隻 / {c / acc_size * 100:.1f}%)"
                for sec, cnt in sector_counts.items()
                if (c := sector_costs.get(sec, 0.0)) / acc_size * 100 > 40.0 or cnt >= 3
            ]
            if concentrated:
                st.warning(f"⚠️ **板塊集中度過高警示**：{' ｜ '.join(concentrated)} — 同板塊高相關性資產同時重倉會放大單邊回撤風險。")

            for _, row in bottom_fish_df.iterrows():
                plan = plans[row["ticker"]]
                sec_name = row.get("sector") or get_ticker_sector(row["ticker"])
                earn_badge = f" ｜ <b style='color:#f85149;'>{row['earnings_tag']}</b>" if str(row.get("earnings_tag", "")).startswith("💣") else ""

                if row["v3_action"] == "財報前觀望":
                    pos_html = (
                        f"<div class='pos-box' style='border-color:#d29922;'>💣 <b>財報前夕防跳空保護</b>：{row['earnings_tag']} 公佈業績，"
                        f"跳空風險可能直接穿過 ATR 止損 ({row['stop_loss']})，建議待業績落地企穩後再入場。</div>"
                    )
                elif plan["valid"]:
                    pos_pct = plan["cost"] / acc_size * 100
                    qty_str = (
                        f"<b>{plan['lots']} 手 ({plan['shares']:,} 股</b>，每手 {plan['lot_size']} 股)"
                        if market_code == "HK"
                        else f"<b>{plan['shares']:,} 股</b>"
                    )
                    pos_html = (
                        f"<div class='pos-box'>💰 <b>實盤智能注碼</b>：參考入場價 <b>{plan['entry_ref']:.2f}</b> ｜ "
                        f"建議買入 {qty_str} (動用資金: <b>{plan['cost']:,.0f} {ccy}</b> / 佔比 {pos_pct:.1f}%) ｜ "
                        f"ATR止損: <b>{row['stop_loss']}</b> ｜ 2R目標: <b>{row['target_price']}</b> (R:R {row['risk_reward']})</div>"
                    )
                elif plan["reason"] == "lot_exceeds_cap":
                    pos_html = (
                        f"<div class='pos-box' style='border-color:#d29922;'>⚠️ <b>港股整手門檻超限</b>：每手 <b>{plan['lot_size']} 股</b> "
                        f"(1手成本 <b>{plan['one_lot_cost']:,.0f} HKD</b>｜1手止損風險 <b>{plan['one_lot_risk']:,.0f} HKD</b>)，"
                        f"超出單筆最大止損上限 ({max_risk_amount:,.0f} HKD) 或單股上限。切勿買入碎股，建議調高組合本金或觀望。</div>"
                    )
                else:
                    pos_html = f"<div class='pos-box' style='border-color:#f85149;'>⚠️ 現價太接近或低於止損位 ({row['stop_loss']})，或單股股價超過上限，請等待企穩。</div>"

                st.markdown(
                    f"<div class='good-card'>"
                    f"⭐ <b style='font-size:18px; color:#58a6ff;'>{row['ticker']} {row['name']}</b> "
                    f"<span style='color:#8b949e; font-size:12px;'>[{sec_name}]</span> ｜ 現價: <b>{row['price']}</b> ｜ "
                    f"V3: <b style='color:#3fb950;'>{row['v3_action']} ({row['v3_score']}分｜{row['v3_emp_stat']})</b> ｜ V9參考: <b>{row['bottom_prob']}%</b>{earn_badge} "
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
    st.subheader("📈 深度技術圖表｜多均線 × V3 精確止損/突破/目標價 × 江恩轉勢窗")
    st.caption("已修復快捷選單連動與止損線計算差異：圖表之 **觸發突破價 / ATR止損 / 2R目標** 與 Tab 2 & Tab 3 引擎 100% 同步。")

    quick_options = ["0700.HK", "9988.HK", "3690.HK", "1810.HK", "0388.HK", "NVDA", "AAPL", "MSFT", "TSLA", "AVGO", "META", "NFLX", "^HSI", "^GSPC", "^NDX"]
    if "chart_tk" not in st.session_state:
        st.session_state["chart_tk"] = "0700.HK" if market_code == "HK" else "NVDA"

    def _on_quick_select():
        st.session_state["chart_tk"] = st.session_state["quick_tk_picker"]

    col_q1, col_q2 = st.columns([1.3, 3.7])
    with col_q1:
        st.selectbox("快捷選擇 (即時連動)", quick_options, key="quick_tk_picker", on_change=_on_quick_select)
    with col_q2:
        ticker = st.text_input("輸入股票或指數代碼以查看圖表", key="chart_tk").upper().strip()

    if ticker:
        chart_df = fetch_ohlcv(ticker, period="1y")
        if chart_df is not None and len(chart_df) > 30:
            close = extract_col(chart_df, "close")
            high = extract_col(chart_df, "high")
            low = extract_col(chart_df, "low")
            tspr_res = calc_tspr_system(chart_df)
            turn_res = predict_gann_turn_dates(chart_df, 45)
            v3_lvls = compute_v3_price_levels(chart_df)

            ma20 = close.rolling(20).mean()
            ma50 = close.rolling(50).mean()
            ma200 = close.rolling(200).mean()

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

            if not np.isnan(v3_lvls["trigger"]):
                fig.add_hline(
                    y=round(v3_lvls["trigger"], 2), line_dash="dash", line_color=C_BLUE,
                    annotation_text=f"V3觸發價 ({v3_lvls['trigger']:.2f})", annotation_position="top left", row=1, col=1,
                )
            if not np.isnan(v3_lvls["stop"]):
                fig.add_hline(
                    y=round(v3_lvls["stop"], 2), line_dash="dot", line_color=C_RED,
                    annotation_text=f"V3雙重ATR止損 ({v3_lvls['stop']:.2f})", annotation_position="bottom right", row=1, col=1,
                )
            if not np.isnan(v3_lvls["target"]):
                fig.add_hline(
                    y=round(v3_lvls["target"], 2), line_dash="dot", line_color=C_GREEN,
                    annotation_text=f"2R目標價 ({v3_lvls['target']:.2f})", annotation_position="top right", row=1, col=1,
                )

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

# ==================== Tab 5: 自我學習與實盤驗證中心 ====================
with tabs[4]:
    st.subheader("🧠 系統自我學習校準與實盤回測驗證中心 (Self-Learning & Calibration Hub)")
    st.caption(
        "本中心確保系統『從真實歷史與每日預測紀錄中自我進化』：所有權重調整均採用嚴格無前視誤差 (Out-of-Sample Walk-Forward) 計算，"
        "所有個股回測均按『隔日開盤價／突破觸發價』逐日驗證止損與止盈先後順序，並扣除港股印花稅 (0.28%) 與美股滑價 (0.08%)。"
    )

    # 1. Rolling IC 因子權重自適應學習表
    st.markdown("### 1️⃣ 跨資產風險因子：180日滾動 IC 自我學習權重報告")
    if risk_info.get("learning_rows"):
        st.dataframe(pd.DataFrame(risk_info["learning_rows"]), use_container_width=True, hide_index=True)

    # 2. 大跌風險分數實證回撤校準表
    st.markdown("---")
    st.markdown("### 2️⃣ 大跌風險評分 vs 真實歷史 20 日回撤校準驗證 (Reliability Table)")
    cal_c1, cal_c2 = st.columns(2)
    with cal_c1:
        st.markdown("#### 🇺🇸 美股 (SPX) 歷史風險分區實證表現")
        if risk_info.get("us_cal_df") is not None and not risk_info["us_cal_df"].empty:
            st.dataframe(risk_info["us_cal_df"], use_container_width=True, hide_index=True)
    with cal_c2:
        st.markdown("#### 🇭🇰 港股 (HSI) 歷史風險分區實證表現")
        if risk_info.get("hk_cal_df") is not None and not risk_info["hk_cal_df"].empty:
            st.dataframe(risk_info["hk_cal_df"], use_container_width=True, hide_index=True)

    # 3. V3 選股引擎 Walk-Forward 扣費實盤驗證
    st.markdown("---")
    st.markdown(f"### 3️⃣ V3 右側確認選股引擎：{market} 扣費後實盤 Walk-Forward 成績單")
    wf_cal = st.session_state.get("latest_v3_cal") if has_valid_market_results else load_fundamentals_bundle().get("v3_calibration", {}).get(market_code)

    if st.button(f"🔬 立即對 {market} 全名單執行逐日擬真 Walk-Forward 回測", key="run_wf_btn"):
        tks_wf = US_WATCHLIST if market_code == "US" else HK_WATCHLIST
        pins_wf = US_PINNED if market_code == "US" else HK_PINNED
        run_watchlist_scan(tks_wf, pins_wf, benchmark_df, market_code, active_regime)
        st.rerun()

    if wf_cal:
        cal_rows_ui = []
        for k in ("50_59", "60_69", "70_plus"):
            b = wf_cal.get(k)
            if b:
                cal_rows_ui.append({
                    "V3 分數區間": b["label"],
                    "實測成交筆數": b["n"],
                    "扣費後淨勝率": f"{b['win_rate']:.1f}%" if b.get("win_rate") is not None else "—",
                    "平均淨報酬": f"{b['avg_ret']:+.2f}%" if b.get("avg_ret") is not None else "—",
                    "平均期望值 (R)": f"{b['avg_r']:+.2f}R" if b.get("avg_r") is not None else "—",
                    "觸及2R止盈率": f"{b['target_rate']:.1f}%" if b.get("target_rate") is not None else "—",
                    "觸及ATR止損率": f"{b['stop_rate']:.1f}%" if b.get("stop_rate") is not None else "—",
                })
        if cal_rows_ui:
            st.dataframe(pd.DataFrame(cal_rows_ui), use_container_width=True, hide_index=True)

    wf_trades = st.session_state.get("latest_walkforward_trades") if has_valid_market_results else None
    if wf_trades is not None and not wf_trades.empty:
        wf_sorted = wf_trades.sort_values("date").copy()
        wf_sorted["cum_r"] = wf_sorted["realized_r"].cumsum()
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(
            x=wf_sorted["date"], y=wf_sorted["cum_r"],
            mode="lines", line=dict(color=C_GREEN, width=2.2),
            fill="tozeroy", fillcolor="rgba(63,185,80,0.12)", name="累積期望收益 (R)",
        ))
        fig_eq.update_layout(
            title=f"{market} V3 信號 Walk-Forward 累積 R 倍數曲線 (已扣雙邊滑價與港股印花稅，共 {len(wf_sorted)} 筆)",
            height=320, paper_bgcolor=C_BG, plot_bgcolor=C_BG, font=dict(color="#e6edf3"),
            margin=dict(l=10, r=10, t=40, b=10),
        )
        st.plotly_chart(fig_eq, use_container_width=True)
        with st.expander("📜 檢視最近 30 筆 Walk-Forward 擬真交易明細"):
            st.dataframe(wf_sorted.tail(30).sort_values("date", ascending=False), use_container_width=True, hide_index=True)

    # 4. 每日預測覆盤帳本 (prediction_log.jsonl)
    st.markdown("---")
    st.markdown("### 4️⃣ 持續學習預測覆盤帳本 (`data/prediction_log.jsonl`)")
    ledger_rows = load_prediction_ledger()
    if ledger_rows:
        led_df = pd.DataFrame(ledger_rows).sort_values("date", ascending=False)
        show_cols = [
            c for c in [
                "date", "source", "us_score", "us_prob_5", "us_pred_median_dd", "actual_spx_20d_dd",
                "hk_score", "hk_prob_5", "hk_pred_median_dd", "actual_hsi_20d_dd",
            ]
            if c in led_df.columns
        ]
        st.dataframe(
            led_df[show_cols].rename(columns={
                "date": "預測日期", "source": "記錄來源",
                "us_score": "美股風險分", "us_prob_5": "預測美跌≥5%機率%", "us_pred_median_dd": "預估SPX中位回撤%", "actual_spx_20d_dd": "實際SPX 20D最大回撤%",
                "hk_score": "港股風險分", "hk_prob_5": "預測港跌≥5%機率%", "hk_pred_median_dd": "預估HSI中位回撤%", "actual_hsi_20d_dd": "實際HSI 20D最大回撤%",
            }),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("預測覆盤帳本將於 GitHub Actions 下次執行 `update_data.py` 時自動生成與回填。")

