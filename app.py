import math
import datetime as dt
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf


# =========================================================
# Basic utilities
# =========================================================
def today_date() -> dt.date:
    return dt.datetime.now().date()

def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def safe_float(x, default=np.nan):
    try:
        return float(x)
    except Exception:
        return default

def to_date(x) -> dt.date:
    if isinstance(x, dt.date):
        return x
    if isinstance(x, dt.datetime):
        return x.date()
    return dt.datetime.strptime(str(x), "%Y-%m-%d").date()

def mid_price(bid, ask, last) -> float:
    b = safe_float(bid)
    a = safe_float(ask)
    l = safe_float(last)
    if np.isfinite(b) and np.isfinite(a) and a > 0:
        return float((b + a) / 2.0)
    if np.isfinite(l) and l > 0:
        return float(l)
    if np.isfinite(b) and b > 0:
        return float(b)
    if np.isfinite(a) and a > 0:
        return float(a)
    return np.nan

def estimate_rsi(close: pd.Series, period: int = 14) -> float:
    if close is None or len(close) < period + 2:
        return np.nan
    delta = close.diff()
    up = delta.clip(lower=0).rolling(period).mean()
    down = (-delta.clip(upper=0)).rolling(period).mean()
    rs = up / down.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1])

def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def pop_short_put_otm_log_normal(S: float, K: float, iv: float, T_years: float, r: float = 0.04) -> float:
    """
    POP estimate for a short put expiring OTM: P(ST > K) ≈ N(d2)
    """
    if not (S > 0 and K > 0 and np.isfinite(iv) and iv > 0 and T_years > 0):
        return np.nan
    d2 = (math.log(S / K) + (r - 0.5 * iv * iv) * T_years) / (iv * math.sqrt(T_years))
    return clamp(norm_cdf(d2), 0.0, 1.0)


# =========================================================
# Finnhub helpers (optional)
# =========================================================
def finnhub_company_news(symbol: str, key: str, date_from: str, date_to: str) -> List[Dict[str, Any]]:
    url = "https://finnhub.io/api/v1/company-news"
    r = requests.get(url, params={"symbol": symbol, "from": date_from, "to": date_to, "token": key}, timeout=12)
    r.raise_for_status()
    data = r.json()
    return data if isinstance(data, list) else []

def finnhub_earnings_calendar(symbol: str, key: str, date_from: str, date_to: str) -> List[Dict[str, Any]]:
    url = "https://finnhub.io/api/v1/calendar/earnings"
    r = requests.get(url, params={"symbol": symbol, "from": date_from, "to": date_to, "token": key}, timeout=12)
    r.raise_for_status()
    data = r.json()
    return data.get("earningsCalendar", []) if isinstance(data, dict) else []

def finnhub_dividends(symbol: str, key: str, date_from: str, date_to: str) -> List[Dict[str, Any]]:
    url = "https://finnhub.io/api/v1/stock/dividend"
    r = requests.get(url, params={"symbol": symbol, "from": date_from, "to": date_to, "token": key}, timeout=12)
    r.raise_for_status()
    data = r.json()
    return data if isinstance(data, list) else []

def headline_sentiment_score(headline: str) -> float:
    h = (headline or "").lower()
    pos = [
        "beats", "beat", "strong", "upgrade", "upgraded", "surge", "soar", "record",
        "bullish", "profit", "growth", "raises", "raise", "guidance up", "buy rating",
        "outperform", "wins", "approval"
    ]
    neg = [
        "miss", "misses", "weak", "downgrade", "downgraded", "plunge", "drop", "slump",
        "bearish", "loss", "cuts", "cut", "guidance down", "sell rating",
        "lawsuit", "probe", "fraud", "recall", "warning"
    ]
    score = 0.0
    for w in pos:
        if w in h:
            score += 1.0
    for w in neg:
        if w in h:
            score -= 1.0
    return score

def finnhub_news_sentiment(symbol: str, key: str, lookback_days: int = 7) -> Tuple[float, int]:
    end = today_date()
    start = end - dt.timedelta(days=lookback_days)
    try:
        items = finnhub_company_news(symbol, key, start.isoformat(), end.isoformat())
    except Exception:
        return (0.0, 0)

    if not items:
        return (0.0, 0)

    scores = [headline_sentiment_score(it.get("headline", "")) for it in items[:50]]
    if not scores:
        return (0.0, len(items))
    return (float(np.mean(scores)), len(items))

def has_earnings_in_window(symbol: str, yfin_dates: List[dt.date], finnhub_key: str,
                          start: dt.date, end: dt.date, always_crosscheck: bool) -> bool:
    # yfinance first
    if yfin_dates:
        if any(start <= d <= end for d in yfin_dates):
            return True
        if not always_crosscheck:
            return False

    # Finnhub fallback/cross-check
    if not finnhub_key:
        return False

    try:
        cal = finnhub_earnings_calendar(symbol, finnhub_key, start.isoformat(), end.isoformat())
        for item in cal:
            d = item.get("date")
            if d:
                ed = to_date(d)
                if start <= ed <= end:
                    return True
    except Exception:
        pass

    return False

def has_ex_dividend_in_window(symbol: str, finnhub_key: str, start: dt.date, end: dt.date) -> bool:
    if not finnhub_key:
        return False
    try:
        divs = finnhub_dividends(symbol, finnhub_key, start.isoformat(), end.isoformat())
        for item in divs:
            d = item.get("date")
            if d:
                xd = to_date(d)
                if start <= xd <= end:
                    return True
    except Exception:
        pass
    return False


# =========================================================
# Watchlist presets + sector buckets
# =========================================================
PRESETS: Dict[str, List[str]] = {
    "Index ETFs (liquid)": ["SPY", "QQQ", "IWM", "DIA", "XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLC", "XLRE", "XLB", "SMH"],
    "MegaCap Tech": ["AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "TSLA", "AVGO"],
    "Semiconductors": ["NVDA", "AMD", "AVGO", "TSM", "QCOM", "MU", "INTC", "SMH"],
    "Financials": ["JPM", "BAC", "WFC", "GS", "MS", "C", "XLF", "SCHW"],
    "Energy": ["XOM", "CVX", "SLB", "OXY", "XLE"],
    "Healthcare": ["UNH", "JNJ", "LLY", "PFE", "MRK", "XLV"],
    "Consumer": ["COST", "WMT", "HD", "LOW", "MCD", "XLY", "XLP"],
    "Industrials": ["CAT", "DE", "GE", "BA", "HON", "XLI"],
}
DIVIDEND_HEAVY_HINT = set(["XLF", "XLE", "XLP", "XLV", "XLI", "XLB", "XLRE", "DIA", "SPY", "VYM", "SCHD"])


# =========================================================
# yfinance caching (speed)
# =========================================================
@st.cache_data(ttl=900, show_spinner=False)
def yf_close_series(ticker: str) -> pd.Series:
    t = yf.Ticker(ticker)
    hist = t.history(period="3mo", interval="1d", auto_adjust=True)
    if hist is None or hist.empty:
        return pd.Series(dtype=float)
    return hist["Close"].dropna()

@st.cache_data(ttl=900, show_spinner=False)
def yf_earnings_dates(ticker: str) -> List[dt.date]:
    try:
        t = yf.Ticker(ticker)
        df = t.get_earnings_dates(limit=12)
        if df is None or df.empty:
            return []
        dates = []
        for idx in df.index:
            dates.append(pd.to_datetime(idx).date())
        return sorted(list(set(dates)))
    except Exception:
        return []

@st.cache_data(ttl=900, show_spinner=False)
def yf_expirations(ticker: str) -> List[str]:
    try:
        t = yf.Ticker(ticker)
        return list(t.options) if t.options else []
    except Exception:
        return []

@st.cache_data(ttl=900, show_spinner=False)
def yf_option_chain_puts(ticker: str, exp_str: str) -> pd.DataFrame:
    t = yf.Ticker(ticker)
    ch = t.option_chain(exp_str)
    return ch.puts.copy()


# =========================================================
# IV Rank / Percentile (proxy)
# =========================================================
def chain_iv_proxy_stats(puts: pd.DataFrame, price: float) -> Tuple[float, float, float]:
    """
    Returns (atm_iv, iv_percentile_proxy, iv_rank_proxy)
    True IV Rank needs IV history. This is a chain-based proxy.
    """
    if puts is None or puts.empty or not np.isfinite(price) or price <= 0:
        return (np.nan, np.nan, np.nan)
    if "iv" not in puts.columns:
        return (np.nan, np.nan, np.nan)

    p = puts.copy()
    p = p[np.isfinite(p["iv"]) & (p["iv"] > 0)]
    if p.empty:
        return (np.nan, np.nan, np.nan)

    p["dist"] = (p["strike"] - price).abs()
    atm_iv = float(p.sort_values("dist").iloc[0]["iv"])

    all_ivs = p["iv"].values
    mn, mx = float(np.min(all_ivs)), float(np.max(all_ivs))
    if mx - mn <= 1e-9:
        return (atm_iv, 0.5, 0.5)

    iv_percentile = float(np.mean(all_ivs <= atm_iv))
    iv_rank = float((atm_iv - mn) / (mx - mn))
    return (atm_iv, iv_percentile, iv_rank)


# =========================================================
# Scanner types
# =========================================================
@dataclass
class SpreadCandidate:
    ticker: str
    exp: dt.date
    dte: int
    close_rth: float
    rsi: float

    short_strike: float
    long_strike: float
    width: float

    credit: float         # per share
    max_loss: float       # per share
    roc: float            # credit / max_loss
    pop: float            # model-based probability short strike finishes OTM
    breakeven: float

    short_oi: float
    short_vol: float
    liquidity_score: float

    atm_iv: float
    iv_pct_proxy: float
    iv_rank_proxy: float

    news_score: float
    news_count: int


def scan_ticker(
    ticker: str,
    dte_min: int,
    dte_max: int,
    widths: List[float],
    min_credit: float,
    min_roc: float,
    min_pop: float,
    max_rsi: float,
    min_oi: int,
    min_vol: int,
    min_price: float,
    max_price: float,
    include_itm_short: bool,
    skip_earnings: bool,
    always_crosscheck_earnings: bool,
    exclude_ex_div_week: bool,
    dividend_heavy_mode: bool,
    finnhub_key: str,
    news_lookback_days: int,
    risk_free_rate: float,
) -> List[SpreadCandidate]:
    out: List[SpreadCandidate] = []

    close = yf_close_series(ticker)
    if close.empty:
        return out

    close_rth = float(close.iloc[-1])  # RTH close safety
    if not (min_price <= close_rth <= max_price):
        return out

    rsi = estimate_rsi(close, 14)
    if np.isfinite(rsi) and rsi > max_rsi:
        return out

    yfin_earn = yf_earnings_dates(ticker)

    # News sentiment (optional)
    news_score, news_count = (0.0, 0)
    if finnhub_key:
        news_score, news_count = finnhub_news_sentiment(ticker, finnhub_key, lookback_days=news_lookback_days)

    exps = yf_expirations(ticker)
    if not exps:
        return out

    today = today_date()

    for exp_str in exps:
        exp_date = to_date(exp_str)
        dte = (exp_date - today).days
        if dte < dte_min or dte > dte_max:
            continue

        window_start, window_end = today, exp_date

        # Earnings filter (yfinance + optional Finnhub backup)
        earnings_in_window = has_earnings_in_window(
            symbol=ticker,
            yfin_dates=yfin_earn,
            finnhub_key=finnhub_key,
            start=window_start,
            end=window_end,
            always_crosscheck=always_crosscheck_earnings
        )
        if skip_earnings and earnings_in_window:
            continue

        # Ex-dividend filter
        if exclude_ex_div_week:
            if not finnhub_key:
                # can't apply without key
                pass
            else:
                do_check = True
                if dividend_heavy_mode and (ticker.upper() not in DIVIDEND_HEAVY_HINT):
                    do_check = False
                if do_check and has_ex_dividend_in_window(ticker, finnhub_key, window_start, window_end):
                    continue

        # Pull puts chain
        try:
            puts = yf_option_chain_puts(ticker, exp_str)
        except Exception:
            continue
        if puts is None or puts.empty:
            continue

        # Build enriched chain
        puts = puts.copy()
        puts["strike"] = pd.to_numeric(puts["strike"], errors="coerce")
        puts["mid"] = [
            mid_price(b, a, l)
            for b, a, l in zip(
                puts.get("bid", np.nan),
                puts.get("ask", np.nan),
                puts.get("lastPrice", np.nan),
            )
        ]
        puts["oi"] = pd.to_numeric(puts.get("openInterest", np.nan), errors="coerce")
        puts["vol"] = pd.to_numeric(puts.get("volume", np.nan), errors="coerce")
        puts["iv"] = pd.to_numeric(puts.get("impliedVolatility", np.nan), errors="coerce")

        # ANY-leg eligible: must have strike + mid
        puts_any = puts[np.isfinite(puts["strike"]) & np.isfinite(puts["mid"]) & (puts["mid"] > 0)].copy()
        if puts_any.empty:
            continue

        # SHORT-leg candidates: apply liquidity filters ONLY here
        short_legs = puts_any.copy()
        if not include_itm_short:
            short_legs = short_legs[short_legs["strike"] <= close_rth]

        short_legs = short_legs[
            (short_legs["oi"].fillna(0) >= min_oi) &
            (short_legs["vol"].fillna(0) >= min_vol)
        ]
        if short_legs.empty:
            continue

        # IV proxies use full chain (puts_any)
        atm_iv, iv_pct_proxy, iv_rank_proxy = chain_iv_proxy_stats(puts_any, close_rth)

        # Long leg lookup from puts_any (NOT liquidity-filtered)
        long_lookup = puts_any.set_index("strike")
        short_strikes = sorted(short_legs["strike"].unique())

        T = max(dte / 365.0, 1e-6)

        for w in widths:
            for short_strike in short_strikes:
                long_strike = float(short_strike - w)
                if long_strike not in long_lookup.index:
                    continue

                short_row = short_legs[short_legs["strike"] == short_strike].iloc[0]
                long_row = long_lookup.loc[long_strike]

                short_mid = float(short_row["mid"])
                long_mid = float(long_row["mid"])
                credit = short_mid - long_mid
                if credit <= 0 or credit < min_credit:
                    continue

                max_loss = w - credit
                if max_loss <= 0:
                    continue

                roc = credit / max_loss
                if roc < min_roc:
                    continue

                # POP model with short IV fallback to ATM IV
                short_iv = safe_float(short_row.get("iv", np.nan))
                iv_for_pop = short_iv if (np.isfinite(short_iv) and short_iv > 0) else atm_iv
                pop = pop_short_put_otm_log_normal(close_rth, short_strike, iv_for_pop, T, r=risk_free_rate)
                if np.isfinite(pop) and pop < min_pop:
                    continue

                breakeven = short_strike - credit

                short_oi = safe_float(short_row.get("oi", 0), 0)
                short_vol = safe_float(short_row.get("vol", 0), 0)

                bid = safe_float(short_row.get("bid", np.nan))
                ask = safe_float(short_row.get("ask", np.nan))
                spread = (ask - bid) if (np.isfinite(bid) and np.isfinite(ask)) else np.nan
                spread_penalty = 0.25 if (not np.isfinite(spread) or spread <= 0) else float(spread)
                liquidity_score = (math.log1p(short_oi) + math.log1p(short_vol)) - spread_penalty

                out.append(
                    SpreadCandidate(
                        ticker=ticker.upper(),
                        exp=exp_date,
                        dte=dte,
                        close_rth=close_rth,
                        rsi=rsi,
                        short_strike=float(short_strike),
                        long_strike=float(long_strike),
                        width=float(w),
                        credit=float(credit),
                        max_loss=float(max_loss),
                        roc=float(roc),
                        pop=float(pop) if np.isfinite(pop) else np.nan,
                        breakeven=float(breakeven),
                        short_oi=float(short_oi),
                        short_vol=float(short_vol),
                        liquidity_score=float(liquidity_score),
                        atm_iv=float(atm_iv) if np.isfinite(atm_iv) else np.nan,
                        iv_pct_proxy=float(iv_pct_proxy) if np.isfinite(iv_pct_proxy) else np.nan,
                        iv_rank_proxy=float(iv_rank_proxy) if np.isfinite(iv_rank_proxy) else np.nan,
                        news_score=float(news_score),
                        news_count=int(news_count),
                    )
                )

    return out


def candidates_to_df(cands: List[SpreadCandidate], acct_size: float) -> pd.DataFrame:
    rows = []
    for c in cands:
        contracts_max = int(acct_size // (c.max_loss * 100.0)) if c.max_loss > 0 else 0
        rows.append({
            "Ticker": c.ticker,
            "Close (RTH)": round(c.close_rth, 2),
            "RSI": round(c.rsi, 1) if np.isfinite(c.rsi) else np.nan,
            "Exp": c.exp.isoformat(),
            "DTE": c.dte,
            "Short": c.short_strike,
            "Long": c.long_strike,
            "Width": c.width,
            "Credit($)": round(c.credit * 100.0, 2),
            "MaxLoss($)": round(c.max_loss * 100.0, 2),
            "ROC%": round(100.0 * c.roc, 2),
            "POP% (IV model)": round(100.0 * c.pop, 1) if np.isfinite(c.pop) else np.nan,
            "Breakeven": round(c.breakeven, 2),
            "Short OI": int(c.short_oi) if np.isfinite(c.short_oi) else np.nan,
            "Short Vol": int(c.short_vol) if np.isfinite(c.short_vol) else np.nan,
            "ATM IV": round(c.atm_iv, 3) if np.isfinite(c.atm_iv) else np.nan,
            "IV Pctl (proxy)": round(100.0 * c.iv_pct_proxy, 1) if np.isfinite(c.iv_pct_proxy) else np.nan,
            "IV Rank (proxy)": round(100.0 * c.iv_rank_proxy, 1) if np.isfinite(c.iv_rank_proxy) else np.nan,
            "NewsScore": round(c.news_score, 2),
            "NewsCount": c.news_count,
            "LiquidityScore": round(c.liquidity_score, 2),
            "Max Contracts ($Acct)": contracts_max,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    df["Score"] = (
        df["ROC%"].fillna(0) * 0.42 +
        df["POP% (IV model)"].fillna(0) * 0.33 +
        df["IV Rank (proxy)"].fillna(0) * 0.12 +
        df["LiquidityScore"].fillna(0) * 4.0 * 0.10 +
        df["NewsScore"].fillna(0) * 2.0 * 0.03
    )

    return df.sort_values(
        ["Score", "ROC%", "POP% (IV model)", "IV Rank (proxy)", "LiquidityScore"],
        ascending=False
    ).reset_index(drop=True)


# =========================================================
# Streamlit UI
# =========================================================
st.set_page_config(page_title="Put Credit Spread Scanner", layout="wide")
st.title("Put Credit Spread Scanner (Weekly + Bi-Weekly)")
st.caption("yfinance options + optional Finnhub (news/earnings/dividends). Uses RTH close + IV-based POP. Liquidity filtering is applied to SHORT leg only.")

finnhub_key = st.secrets.get("FINNHUB_API_KEY", "")

with st.sidebar:
    st.header("Watchlist")
    preset_names = ["(none)"] + list(PRESETS.keys())
    chosen = st.multiselect("Presets", preset_names, default=["Index ETFs (liquid)"])

    preset_tickers = []
    for p in chosen:
        preset_tickers += PRESETS.get(p, [])

    custom_text = st.text_area("Custom tickers (comma/newline)", value="", height=110)

    def parse_tickers(txt: str) -> List[str]:
        items = [t.strip().upper() for t in txt.replace("\n", ",").split(",") if t.strip()]
        return list(dict.fromkeys(items))

    tickers = list(dict.fromkeys(preset_tickers + parse_tickers(custom_text)))

    st.divider()
    st.header("Scan Settings")
    acct_size = st.number_input("Account size ($)", 500, 250000, 4000, 100)
    dte_min, dte_max = st.slider("DTE range", 3, 45, (7, 14), 1)
    widths = st.multiselect("Spread widths ($)", [0.5, 1, 2, 3, 5, 10], default=[1, 2, 3])

    # Defaults tuned to produce results
    min_credit = st.number_input("Min credit ($ per share)", 0.01, 10.0, 0.15, 0.05)
    min_roc = st.number_input("Min ROC (credit / max loss)", 0.01, 5.0, 0.08, 0.01)
    min_pop = st.slider("Min POP (IV model)", 0.40, 0.95, 0.55, 0.01)

    st.divider()
    min_price, max_price = st.slider("Underlying close range", 0.5, 2000.0, (5.0, 800.0), 0.5)
    max_rsi = st.slider("Max RSI", 30, 90, 70, 1)

    st.divider()
    # IMPORTANT: volume often zero -> set low default
    min_oi = st.number_input("Min OI (SHORT leg)", 0, 50000, 200, 50)
    min_vol = st.number_input("Min Volume (SHORT leg)", 0, 50000, 0, 5)
    include_itm_short = st.checkbox("Allow ITM short puts", value=False)

    st.divider()
    st.header("Event Filters")
    skip_earnings = st.checkbox("Skip if earnings inside DTE window", value=True)
    always_crosscheck_earnings = st.checkbox("Always cross-check earnings with Finnhub (slower)", value=False)

    exclude_ex_div_week = st.checkbox("Exclude ex-dividend week (Finnhub)", value=True)
    dividend_heavy_mode = st.checkbox("Dividend-heavy mode (faster ex-div check only for ETFs/dividend hints)", value=True)

    st.caption("Finnhub filters require FINNHUB_API_KEY in Streamlit Secrets")

    st.divider()
    st.header("Model")
    risk_free_rate = st.number_input("Risk-free rate (POP model)", 0.0, 0.10, 0.04, 0.005)
    news_lookback_days = st.slider("News lookback days (Finnhub)", 3, 14, 7, 1)

    run_btn = st.button("Run Scan", type="primary")


tabs = st.tabs(["Results", "Notes", "Quick Debug"])

with tabs[0]:
    if run_btn:
        if not tickers:
            st.warning("Add tickers via presets or custom list.")
            st.stop()

        if (exclude_ex_div_week or always_crosscheck_earnings) and not finnhub_key:
            st.warning("Finnhub key missing. Disable Finnhub filters or add FINNHUB_API_KEY in Streamlit Secrets.")
            st.stop()

        st.info(f"Scanning {len(tickers)} tickers…")
        prog = st.progress(0, text="Starting…")

        all_cands: List[SpreadCandidate] = []

        for i, tk in enumerate(tickers, start=1):
            prog.progress(int((i - 1) / len(tickers) * 100), text=f"Scanning {tk} ({i}/{len(tickers)})")
            try:
                cands = scan_ticker(
                    ticker=tk,
                    dte_min=dte_min,
                    dte_max=dte_max,
                    widths=[float(x) for x in (widths or [1.0])],
                    min_credit=float(min_credit),
                    min_roc=float(min_roc),
                    min_pop=float(min_pop),
                    max_rsi=float(max_rsi),
                    min_oi=int(min_oi),
                    min_vol=int(min_vol),
                    min_price=float(min_price),
                    max_price=float(max_price),
                    include_itm_short=include_itm_short,
                    skip_earnings=skip_earnings,
                    always_crosscheck_earnings=always_crosscheck_earnings,
                    exclude_ex_div_week=exclude_ex_div_week,
                    dividend_heavy_mode=dividend_heavy_mode,
                    finnhub_key=finnhub_key,
                    news_lookback_days=int(news_lookback_days),
                    risk_free_rate=float(risk_free_rate),
                )
                all_cands.extend(cands)
            except Exception as e:
                st.write(f"⚠️ {tk}: {e}")

        prog.progress(100, text="Scoring & ranking…")
        df = candidates_to_df(all_cands, acct_size=float(acct_size))

        if df.empty:
            st.warning(
                "No candidates found.\n\n"
                "Try: Min Volume=0, Min Credit=0.10–0.15, widen DTE to 7–21, or lower Min POP to 0.50."
            )
        else:
            st.subheader("Top candidates")
            st.dataframe(df.head(300), use_container_width=True, height=580)
            st.download_button("Download CSV", df.to_csv(index=False).encode("utf-8"), "pcs_scan.csv", "text/csv")

with tabs[1]:
    st.markdown(
        """
**Why you were getting zero results before:**  
The old logic filtered **both legs** by OI/volume. Long legs often have low volume/OI → no strike pairs.

**Now:** liquidity filters apply to the **short leg only**, which is the correct approach for PCS scanning.

**Tip:** Option volume can be 0 early in the day. Keep **Min Volume = 0** or very low.
"""
    )

with tabs[2]:
    st.write("Quick check: use a single liquid ticker and loose filters.")
    dbg = st.text_input("Debug ticker", "SPY").strip().upper()
    if st.button("Run debug"):
        s = yf_close_series(dbg)
        st.write("Close series points:", len(s))
        if not s.empty:
            st.write("Last close:", float(s.iloc[-1]))
        exps = yf_expirations(dbg)
        st.write("Expirations found:", len(exps))
