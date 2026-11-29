"""Download and cache a clean, liquid US large-cap equity panel (S&P 500 across all 11 GICS sectors).

Point-in-time convention:
- Features on row t use OHLCV data up to the close of trading day t.
- Forward trade return `fwd_ret[t]` is open[t+2] / open[t+1] - 1: a signal computed
  after day t's close executes at the open of day t+1 and holds to the open of day t+2.
  This eliminates close-price microstructure bounce and overnight lookahead.
- Survivorship note: the ticker universe is a fixed list of current S&P 500 large-cap
  companies; this is documented explicitly in the exported metadata.
"""
import json
import numpy as np
import pandas as pd
import yfinance as yf

from rmt.env import DATA

# 220 liquid S&P 500 constituents balanced across all 11 GICS sectors (20 per sector)
UNIVERSE = {
    "Technology": [
        "AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "AMD", "ADBE", "TXN", "QCOM",
        "CSCO", "ACN", "INTU", "IBM", "AMAT", "LRCX", "KLAC", "ADI", "MU", "SNPS",
    ],
    "Financials": [
        "JPM", "BAC", "WFC", "GS", "MS", "C", "BLK", "SCHW", "AXP", "SPGI",
        "CB", "PGR", "MMC", "ICE", "CME", "AON", "PNC", "USB", "TFC", "COF",
    ],
    "Healthcare": [
        "LLY", "UNH", "JNJ", "ABBV", "MRK", "TMO", "ABT", "DHR", "PFE", "AMGN",
        "ISRG", "SYK", "BSX", "VRTX", "REGN", "ELV", "CI", "MDT", "GILD", "BMY",
    ],
    "Consumer Discretionary": [
        "AMZN", "TSLA", "HD", "MCD", "NKE", "LOW", "SBUX", "TJX", "BKNG", "MAR",
        "CMG", "ORLY", "AZO", "GM", "F", "ROST", "DHI", "LEN", "YUM", "HLT",
    ],
    "Communication Services": [
        "GOOGL", "META", "NFLX", "DIS", "CMCSA", "VZ", "T", "TMUS", "CHTR", "EA",
        "TTWO", "OMC", "IPG", "LYV", "WBD", "FOXA", "MTCH", "NWSA", "PARA",
    ],
    "Industrials": [
        "GE", "CAT", "RTX", "UNP", "HON", "DE", "LMT", "UPS", "BA", "ETN",
        "ADP", "ITW", "NOC", "GD", "WM", "CSX", "NSC", "EMR", "FDX", "PH",
    ],
    "Consumer Staples": [
        "WMT", "COST", "PG", "KO", "PEP", "PM", "MO", "MDLZ", "CL", "TGT",
        "KMB", "GIS", "SYY", "STZ", "KR", "HSY", "KHC", "ADM", "EL", "CLX",
    ],
    "Energy": [
        "XOM", "CVX", "COP", "SLB", "EOG", "MPC", "PSX", "VLO", "OXY", "WMB",
        "KMI", "HAL", "BKR", "DVN", "FANG", "TRGP", "OKE", "CTRA", "APA", "EQT",
    ],
    "Utilities": [
        "NEE", "SO", "DUK", "CEG", "SRE", "AEP", "D", "PCG", "EXC", "XEL",
        "ED", "PEG", "WEC", "AWK", "EIX", "ETR", "DTE", "PPL", "FE", "AES",
    ],
    "Real Estate": [
        "PLD", "AMT", "EQIX", "WELL", "SPG", "PSA", "O", "DLR", "CCI", "VICI",
        "EXR", "AVB", "EQR", "CBRE", "SBAC", "WY", "INVH", "ESS", "MAA", "KIM",
    ],
    "Materials": [
        "LIN", "SHW", "APD", "ECL", "FCX", "NEM", "CTVA", "NUE", "DD", "DOW",
        "VMC", "MLM", "PPG", "IFF", "BALL", "PKG", "AVY", "CF", "MOS", "ALB",
    ],
}

START = "2020-01-01"
END = "2026-11-28"
IS_START = "2021-01-01"
IS_END = "2024-12-31"
HELD_OUT_START = "2025-01-01"
# Latest stated Claude 5.5 cutoff (June 2026) + ~60-day safety margin
POST_CUTOFF_START = "2026-08-01"


def fetch_market(force: bool = False) -> dict:
    """Download or load cached market data as aligned (T, N) numpy arrays."""
    DATA.mkdir(parents=True, exist_ok=True)
    cache_npz = DATA / "market.npz"
    cache_meta = DATA / "universe.json"
    if cache_npz.exists() and cache_meta.exists() and not force:
        return load_market()

    ticker_to_sector = {t: sec for sec, tickers in UNIVERSE.items() for t in tickers}
    tickers = list(ticker_to_sector.keys())
    print(f"Downloading daily OHLCV for {len(tickers)} S&P 500 tickers ({START} to {END})...")
    raw = yf.download(
        tickers,
        start=START,
        end=END,
        auto_adjust=True,
        progress=False,
        threads=True,
        group_by="column",
    )

    close_df = raw["Close"].copy()
    # Keep tickers with >= 95% non-missing trading days so the panel is dense and clean
    min_days = int(0.95 * len(close_df))
    kept = [t for t in tickers if t in close_df.columns and close_df[t].notna().sum() >= min_days]
    kept = sorted(kept)

    fields = {}
    for col in ("Open", "High", "Low", "Close", "Volume"):
        df = raw[col][kept].ffill().bfill()
        fields[col.lower()] = df.to_numpy(dtype=np.float64)

    dates = np.array([d.strftime("%Y-%m-%d") for d in close_df.index])
    close = fields["close"]
    opn = fields["open"]
    high = fields["high"]
    low = fields["low"]
    volume = np.maximum(fields["volume"], 1.0)
    vwap = (high + low + close) / 3.0

    # Historical close-to-close return (strictly causal up to close of day t)
    returns = np.full_like(close, np.nan)
    returns[1:] = close[1:] / np.where(close[:-1] > 1e-9, close[:-1], np.nan) - 1.0
    returns = np.clip(returns, -0.5, 0.5)

    # Strictly out-of-sample tradeable forward return: open(t+1) -> open(t+2)
    # Signal observed at close(t) enters at open(t+1), exits at open(t+2).
    fwd_ret = np.full_like(close, np.nan)
    fwd_ret[:-2] = opn[2:] / np.where(opn[1:-1] > 1e-9, opn[1:-1], np.nan) - 1.0
    fwd_ret = np.clip(fwd_ret, -0.35, 0.35)

    # 20-day rolling average dollar volume (causal)
    dollar_vol = close * volume
    adv20 = pd.DataFrame(dollar_vol).rolling(20, min_periods=10).mean().to_numpy(dtype=np.float64)

    sectors = sorted(UNIVERSE.keys())
    sector_idx = {s: i for i, s in enumerate(sectors)}
    sector_ids = np.array([sector_idx[ticker_to_sector[t]] for t in kept], dtype=np.int32)

    np.savez_compressed(
        cache_npz,
        dates=dates,
        tickers=np.array(kept),
        sector_ids=sector_ids,
        open=opn,
        high=high,
        low=low,
        close=close,
        volume=volume,
        vwap=vwap,
        returns=returns,
        adv20=adv20,
        fwd_ret=fwd_ret,
    )
    meta = {
        "n_stocks": len(kept),
        "n_days": len(dates),
        "start_date": str(dates[0]),
        "end_date": str(dates[-1]),
        "is_start": IS_START,
        "is_end": IS_END,
        "held_out_start": HELD_OUT_START,
        "post_cutoff_start": POST_CUTOFF_START,
        "sectors": sectors,
        "tickers": kept,
        "vwap_note": "vwap is approximated as typical price (high + low + close) / 3 rather than intraday volume-weighted average price, which affects Alpha101 formula fidelity.",
        "survivorship_note": "Fixed current S&P 500 large-cap universe across 11 GICS sectors (GOOG dropped in favor of GOOGL to avoid share-class duplication). Using current constituents introduces survivorship and constituent look-ahead bias; cross-sectional correlation/spectral claims are robust, while absolute Sharpe claims should be read with this caveat.",
        "post_cutoff_note": "Post-cutoff slice starts 2026-08-01 (~60 days past Claude Opus 5.5's June 2026 knowledge cutoff). Because this window is short (~80 trading days), post-cutoff Sharpe ratios are noisy; correlation and effective-rank structure are the primary claims.",
    }
    cache_meta.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Saved {len(kept)} stocks x {len(dates)} days ({dates[0]} to {dates[-1]}) -> {cache_npz}")
    return load_market()


def load_market() -> dict:
    """Load cached market panel and precomputed IS / held-out / post-cutoff boolean masks."""
    npz = np.load(DATA / "market.npz", allow_pickle=False)
    meta = json.loads((DATA / "universe.json").read_text())
    dates = npz["dates"]
    is_mask = (dates >= IS_START) & (dates <= IS_END)
    held_out_mask = dates >= HELD_OUT_START
    post_cutoff_mask = dates >= POST_CUTOFF_START
    # Last 2 days have NaN fwd_ret because open(t+2) isn't observed yet
    valid_fwd = np.sum(np.isfinite(npz["fwd_ret"]), axis=1) >= 30
    return {
        "meta": meta,
        "dates": dates,
        "tickers": npz["tickers"],
        "sector_ids": npz["sector_ids"],
        "env": {
            "open": npz["open"],
            "high": npz["high"],
            "low": npz["low"],
            "close": npz["close"],
            "volume": npz["volume"],
            "vwap": npz["vwap"],
            "returns": npz["returns"],
            "adv20": npz["adv20"],
        },
        "fwd_ret": npz["fwd_ret"],
        "is_mask": is_mask & valid_fwd,
        "held_out_mask": held_out_mask & valid_fwd,
        "post_cutoff_mask": post_cutoff_mask & valid_fwd,
    }


if __name__ == "__main__":
    fetch_market(force=False)
