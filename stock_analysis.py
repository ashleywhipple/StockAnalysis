# app/stock_analysis.py
from __future__ import annotations
import math
from typing import Dict, Any, Optional
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import textwrap

TRADING_DAYS = 252


def _fmt_money(x):
    try:
        x = float(x)
    except Exception:
        return "N/A"
    neg = x < 0
    x = abs(x)
    units = [("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)]
    for suffix, div in units:
        if x >= div:
            val = x / div
            s = f"{'-' if neg else ''}{val:.1f}{suffix}"
            return s
    return f"{'-' if neg else ''}{x:.0f}"

def _fmt_pct(x):
    try:
        return f"{100*float(x):.1f}%"
    except Exception:
        return "N/A"

def _fmt_num(x):
    try:
        return f"{int(x):,}"
    except Exception:
        return "N/A"

def _maybe_get(info, key, default=None):
    v = info.get(key, default)
    return default if v in (None, "") else v  # 0 is allowed

def _extract_segments(summary_text: str):
    import re
    segs = re.findall(r"([A-Z][A-Za-z0-9 &/\-+]+?) segment[s]?", summary_text or "", flags=re.IGNORECASE)
    cleaned = []
    for s in segs:
        s2 = s.strip().replace("the ", "").replace("The ", "")
        if s2 and s2.lower() not in [c.lower() for c in cleaned]:
            cleaned.append(s2)
    return cleaned[:4]

def print_company_brief(ticker: str, width: int = 88, style: str = "short") -> None:
    ticker = ticker.upper()
    info = _get_info_safe(ticker)

    name   = _maybe_get(info, "shortName") or _maybe_get(info, "longName") or ticker
    sector = _maybe_get(info, "sector", "—")
    ind    = _maybe_get(info, "industry", "—")
    city   = _maybe_get(info, "city")
    state  = _maybe_get(info, "state")
    country= _maybe_get(info, "country")
    hq     = ", ".join([x for x in [city, state, country] if x])

    emps   = _fmt_num(_maybe_get(info, "fullTimeEmployees"))
    mc     = _fmt_money(_maybe_get(info, "marketCap"))
    rev    = _fmt_money(_maybe_get(info, "totalRevenue"))
    ebitda = _fmt_money(_maybe_get(info, "ebitda"))
    fcf    = _fmt_money(_maybe_get(info, "freeCashflow"))

    rev_g  = _fmt_pct(_maybe_get(info, "revenueGrowth"))
    gm     = _fmt_pct(_maybe_get(info, "grossMargins"))
    op_m   = _fmt_pct(_maybe_get(info, "operatingMargins"))
    pr_m   = _fmt_pct(_maybe_get(info, "profitMargins"))

    segments = _extract_segments(_maybe_get(info, "longBusinessSummary", ""))

    print("\n🏢 Company Brief")
    print("-" * width)
    header = f"{name} ({ticker}) — {sector} / {ind}"
    if hq:
        header += f" | HQ: {hq}"
    if emps and emps != "N/A":
        header += f" | Employees: {emps}"
    print(textwrap.fill(header, width=width))

    if style == "short":
        # Compose a tight one-liner, no Yahoo paragraph
        parts = []
        if mc != "N/A":
            parts.append(f"{mc} market cap")
        if rev_g != "N/A":
            parts.append(f"{rev_g} YoY revenue growth")
        if gm != "N/A":
            parts.append(f"{gm} gross margin")
        stats = ", ".join(parts)
        seg_text = f" Segments: {', '.join(segments)}." if segments else ""
        loc = f" based in {hq}" if hq else ""
        line = f"{name} ({ticker}) is a {sector.lower()} company in {ind.lower()}{loc}. "
        if stats:
            line += f"Stats: {stats}."
        line += seg_text
        print("\n" + textwrap.fill(line.strip(), width=width))
    else:
        # Fallback to your old behavior (first sentence of summary)
        summary = _maybe_get(info, "longBusinessSummary", "")
        if summary:
            one_liner = summary.split(". ")[0].strip()
            if len(one_liner) > 220:
                one_liner = one_liner[:217] + "…"
            print("\n" + textwrap.fill(one_liner, width=width))

    # Snapshot block stays because it’s skimmable
    print("\n📊 Financial Snapshot (TTM)")
    print(f"{'Market Cap':20}: {mc}")
    print(f"{'Revenue':20}: {rev}   {'EBITDA':10}: {ebitda}   {'FCF':8}: {fcf}")
    print(f"{'Gross Margin':20}: {gm}   {'Op Margin':10}: {op_m}   {'Net Margin':10}: {pr_m}")
    print(f"{'Revenue Growth':20}: {rev_g}")



def _safe_float(x, default=np.nan):
    try:
        return float(x)
    except Exception:
        return default

def _fetch_history(ticker: str, period: str = "6mo", auto_adjust: bool = True) -> pd.DataFrame:
    t = yf.Ticker(ticker)
    try:
        df = t.history(period=period, auto_adjust=auto_adjust)
    except Exception:
        df = pd.DataFrame()
    return df

def analyze_stock(ticker: str, period: str = "6mo", rf_annual: float = 0.05) -> Dict[str, Any]:
    ticker = (ticker or "").strip().upper()
    if not ticker:
        return {"error": "Ticker cannot be empty."}

    df = _fetch_history(ticker, period=period, auto_adjust=True)
    if df.empty or "Close" not in df.columns:
        return {"error": f"No price data found for {ticker} ({period})."}

    # Core features
    df["MA20"] = df["Close"].rolling(20, min_periods=20).mean()
    df["MA50"] = df["Close"].rolling(50, min_periods=50).mean()
    df["Daily Return"] = df["Close"].pct_change()
    df["Cumulative Return"] = (1.0 + df["Daily Return"]).cumprod()
    df["20d Volatility"] = df["Daily Return"].rolling(20, min_periods=20).std()

    # Sharpe (guard against zero/NaN)
    rf_daily = rf_annual / TRADING_DAYS
    excess = df["Daily Return"] - rf_daily
    ex_mean = excess.mean()
    ex_std = excess.std(ddof=0)
    sharpe_ratio = (ex_mean / ex_std) * math.sqrt(TRADING_DAYS) if ex_std and not np.isnan(ex_std) else np.nan

    # Drawdown
    df["Running Max"] = df["Cumulative Return"].cummax()
    df["Drawdown"] = df["Cumulative Return"] / df["Running Max"] - 1
    max_drawdown = df["Drawdown"].min()

    # Momentum/trend with NaN safety
    ma20_last = df["MA20"].iloc[-1]
    ma50_last = df["MA50"].iloc[-1]
    close_last = df["Close"].iloc[-1]

    if np.isnan(ma20_last) or np.isnan(ma50_last):
        momentum = "Insufficient data"
    else:
        momentum = "Bullish" if ma20_last > ma50_last else "Bearish"

    if np.isnan(ma20_last):
        trend = "Insufficient data"
    else:
        trend = "Upward" if close_last > ma20_last else "Downward"

    # Simple labels
    risk = "Low" if max_drawdown > -0.20 else "High"
    sharpe_label = "Strong" if (not np.isnan(sharpe_ratio) and sharpe_ratio > 1) else "Weak"

    # Recommendation
    if np.isnan(sharpe_ratio):
        recommendation = "HOLD"
    elif sharpe_ratio < 0:
        recommendation = "SELL"
    elif momentum == "Bullish" and trend == "Upward" and sharpe_ratio > 1:
        recommendation = "BUY"
    else:
        recommendation = "HOLD"

    return {
        "ticker": ticker,
        "period": period,
        "recommendation": recommendation,
        "momentum": momentum,
        "trend": trend,
        "max_drawdown": f"{max_drawdown:.2%}",
        "risk": risk,
        "sharpe_ratio": f"{sharpe_ratio:.2f}" if not np.isnan(sharpe_ratio) else "N/A",
        "sharpe_label": sharpe_label,
    }

def plot_vs_benchmark(ticker: str, benchmark: str = "SPY", period: str = "6mo") -> None:
    ticker = ticker.upper()
    stock_df = _fetch_history(ticker, period=period, auto_adjust=True)
    bench_df = _fetch_history(benchmark, period=period, auto_adjust=True)

    if stock_df.empty or bench_df.empty:
        print("Error loading price data for chart.")
        return

    stock_norm = stock_df["Close"] / stock_df["Close"].iloc[0]
    bench_norm = bench_df["Close"] / bench_df["Close"].iloc[0]

    plt.figure(figsize=(10, 5))
    plt.plot(stock_df.index, stock_norm, label=ticker, linewidth=2)
    plt.plot(bench_df.index, bench_norm, label=f"{benchmark}", linewidth=2, linestyle="--")
    plt.title(f"{ticker} vs {benchmark} ({period} Performance)")
    plt.xlabel("Date")
    plt.ylabel("Normalized Return")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    stock_return = stock_norm.iloc[-1] - 1
    bench_return = bench_norm.iloc[-1] - 1

    if stock_return - bench_return > 0.05:
        verdict = "Outperformed 📈"
    elif bench_return - stock_return > 0.05:
        verdict = "Underperformed 📉"
    else:
        verdict = "Similar ⚖️"

    print(f"\n📊 {ticker} vs {benchmark}: {verdict}")
    print(f"→ {ticker}: {stock_return:.2%}")
    print(f"→ {benchmark}: {bench_return:.2%}")
# ---- Cache + info fetch ----
_INFO_CACHE: dict[str, dict] = {}

def _get_info_safe(ticker: str) -> Dict[str, Any]:
    tk = ticker.upper()
    if tk in _INFO_CACHE:
        return _INFO_CACHE[tk]
    t = yf.Ticker(tk)
    try:
        info = t.get_info() if hasattr(t, "get_info") else (t.info or {})
    except Exception:
        info = {}
    _INFO_CACHE[tk] = info or {}
    return _INFO_CACHE[tk]

def print_valuation(ticker: str) -> None:
    ticker = ticker.upper()
    info = _get_info_safe(ticker)

    def fget(key, default="N/A"):
        v = info.get(key, default)
        return v if v not in (None, "", 0) else default

    market_cap = _safe_float(info.get("marketCap"), default=np.nan)
    enterprise_value = _safe_float(info.get("enterpriseValue"), default=np.nan)

    valuation_data = {
        "Market Cap (T)": round(market_cap / 1e12, 2) if not np.isnan(market_cap) else "N/A",
        "Enterprise Value (T)": round(enterprise_value / 1e12, 2) if not np.isnan(enterprise_value) else "N/A",
        "Trailing P/E": fget("trailingPE"),
        "Forward P/E": fget("forwardPE"),
        "PEG Ratio (5yr)": fget("pegRatio"),
        "Price/Book": fget("priceToBook"),
        "Price/Sales": fget("priceToSalesTrailing12Months"),
        "EV/Revenue": fget("enterpriseToRevenue"),
        "EV/EBITDA": fget("enterpriseToEbitda"),
    }

    pe  = _safe_float(info.get("trailingPE"))
    peg = _safe_float(info.get("pegRatio"))
    if not np.isnan(pe) and not np.isnan(peg):
        if pe < 15 and peg < 1:
            val_label = "Undervalued 🟢"
        elif pe > 40 or peg > 2:
            val_label = "Overvalued 🔴"
        else:
            val_label = "Fairly Valued 🟡"
    else:
        val_label = "Valuation Inconclusive ⚪"

    print(f"\n💸 Valuation Metrics for {ticker}")
    print("-" * 40)
    for k, v in valuation_data.items():
        print(f"{k:<25}: {v}")
    print(f"Valuation Summary           : {val_label}")
    # (No longBusinessSummary print here — the brief handles narrative.)
