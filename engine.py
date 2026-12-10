#!/usr/bin/env python3
"""
BTC Whale-Flow Board — Deterministic 4H Closed-Candle Order-Flow Engine (Phase 1)
Sources:
  - Spot OHLCV & Taker Buy Quote Volume: Binance Vision (data-api.binance.vision)
  - Perp Taker Volume, Open Interest & Funding: OKX Public V5 API (www.okx.com)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import requests

BINANCE_VISION_URL = "https://data-api.binance.vision/api/v3/klines"
OKX_BASE = "https://www.okx.com/api/v5"

SYMBOL_SPOT = "BTCUSDT"
INST_SWAP = "BTC-USDT-SWAP"
BAR_MS = 4 * 60 * 60 * 1000  # 4H in milliseconds
MYT = timezone(timedelta(hours=8))

DATA_DIR = Path("data")
STATE_FILE = DATA_DIR / "board_state.json"
SNAPSHOT_FILE = DATA_DIR / "snapshot.md"

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "btc-whale-flow-board/1.0"})


def http_get_json(url: str, params: Dict[str, Any], retries: int = 3) -> Any:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            resp = SESSION.get(url, params=params, timeout=20)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            last_err = exc
            time.sleep(0.75 * (attempt + 1))
    raise RuntimeError(f"GET {url} failed after {retries} retries: {last_err}")


def fetch_binance_spot_4h(limit: int = 600) -> List[Dict[str, Any]]:
    """Fetch closed 4H BTCUSDT spot candles from Binance Vision."""
    raw = http_get_json(
        BINANCE_VISION_URL,
        {"symbol": SYMBOL_SPOT, "interval": "4h", "limit": limit},
    )
    now_ms = int(time.time() * 1000)
    bars: List[Dict[str, Any]] = []
    for k in raw:
        open_ts = int(k[0])
        close_ts = int(k[6])
        # Strict closed-candle causality: skip currently open intrabar candle
        if close_ts > now_ms:
            continue
        o, h, l, c = float(k[1]), float(k[2]), float(k[3]), float(k[4])
        base_vol = float(k[5])
        quote_vol = float(k[7])
        taker_buy_quote = float(k[10])
        taker_sell_quote = max(0.0, quote_vol - taker_buy_quote)
        spot_delta = taker_buy_quote - taker_sell_quote  # exact USD delta
        bars.append(
            {
                "ts": open_ts,
                "close_ts": close_ts,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "base_vol": base_vol,
                "quote_vol": quote_vol,
                "taker_buy_usd": taker_buy_quote,
                "taker_sell_usd": taker_sell_quote,
                "spot_delta_usd": spot_delta,
            }
        )
    bars.sort(key=lambda x: x["ts"])
    return bars


def fetch_okx_paginated(
    endpoint: str,
    params: Dict[str, Any],
    pages: int = 4,
    smoke_label: str = "",
) -> List[List[str]]:
    """Paginate OKX rubik stat endpoints backwards using `end` (ms timestamp)."""
    all_rows: List[List[str]] = []
    seen_ts = set()
    end_ts: str | None = None

    for page_idx in range(pages):
        q = dict(params)
        if end_ts is not None:
            q["end"] = end_ts
        payload = http_get_json(f"{OKX_BASE}/{endpoint}", q)
        if payload.get("code") != "0":
            raise RuntimeError(f"OKX {endpoint} error: {payload}")
        rows = payload.get("data", [])
        if page_idx == 0 and smoke_label and rows:
            print(f"[SMOKE] {smoke_label} sample row[0]: {rows[0]}")
        if not rows:
            break
        added = 0
        for row in rows:
            ts = int(row[0])
            if ts not in seen_ts:
                seen_ts.add(ts)
                all_rows.append(row)
                added += 1
        oldest_ts = min(int(r[0]) for r in rows)
        end_ts = str(oldest_ts)
        if added == 0:
            break
        time.sleep(0.25)

    all_rows.sort(key=lambda r: int(r[0]))
    return all_rows


def fetch_okx_perp_taker_4h(pages: int = 4, smoke: bool = False) -> Dict[int, Dict[str, float]]:
    """
    OKX /rubik/stat/taker-volume-contract returns [ts, sellVol, buyVol].
    unit=2 requests quote/USD notional volume.
    """
    rows = fetch_okx_paginated(
        "rubik/stat/taker-volume-contract",
        {"instId": INST_SWAP, "period": "4H", "unit": "2"},
        pages=pages,
        smoke_label="OKX taker-volume-contract" if smoke else "",
    )
    out: Dict[int, Dict[str, float]] = {}
    for r in rows:
        ts = int(r[0])
        sell_vol = float(r[1])
        buy_vol = float(r[2])
        out[ts] = {
            "perp_sell_usd": sell_vol,
            "perp_buy_usd": buy_vol,
            "perp_delta_usd": buy_vol - sell_vol,
            "perp_total_usd": buy_vol + sell_vol,
        }
    return out


def fetch_okx_oi_4h(pages: int = 4, smoke: bool = False) -> Dict[int, float]:
    """
    OKX /rubik/stat/contracts/open-interest-history returns [ts, oi, oiCcy, oiUsd].
    """
    rows = fetch_okx_paginated(
        "rubik/stat/contracts/open-interest-history",
        {"instId": INST_SWAP, "period": "4H"},
        pages=pages,
        smoke_label="OKX open-interest-history" if smoke else "",
    )
    out: Dict[int, float] = {}
    for r in rows:
        ts = int(r[0])
        oi_usd = float(r[3]) if len(r) > 3 else float(r[1])
        out[ts] = oi_usd
    return out


def fetch_okx_funding(smoke: bool = False) -> Dict[str, float]:
    curr = http_get_json(f"{OKX_BASE}/public/funding-rate", {"instId": INST_SWAP})
    hist = http_get_json(
        f"{OKX_BASE}/public/funding-rate-history",
        {"instId": INST_SWAP, "limit": "21"},  # 7 days of 8H settlements
    )
    if curr.get("code") != "0" or hist.get("code") != "0":
        raise RuntimeError("OKX funding fetch failed")

    curr_data = curr["data"][0]
    hist_data = hist["data"]
    if smoke:
        print(f"[SMOKE] OKX funding current: {curr_data}")

    current_rate = float(curr_data["fundingRate"])
    rates_7d = [float(x["fundingRate"]) for x in hist_data if x.get("fundingRate")]
    avg_7d_rate = float(np.mean(rates_7d)) if rates_7d else current_rate
    # Annualized funding rate (%) assuming 3 settlements/day
    ann_curr_pct = current_rate * 3 * 365 * 100
    ann_7d_pct = avg_7d_rate * 3 * 365 * 100
    return {
        "current_8h_pct": round(current_rate * 100, 4),
        "avg_7d_8h_pct": round(avg_7d_rate * 100, 4),
        "annualized_current_pct": round(ann_curr_pct, 2),
        "annualized_7d_pct": round(ann_7d_pct, 2),
    }


def ols_slope(values: np.ndarray) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    x = np.arange(n, dtype=float)
    x_mean = x.mean()
    y_mean = values.mean()
    denom = float(np.sum((x - x_mean) ** 2))
    if denom == 0.0:
        return 0.0
    return float(np.sum((x - x_mean) * (values - y_mean)) / denom)


def compute_volume_profile(bars: List[Dict[str, Any]], bins: int = 60) -> Dict[str, float]:
    """Compute VAH, POC, VAL (70% value area) distributing each bar's quote vol across [low, high]."""
    lows = np.array([b["low"] for b in bars], dtype=float)
    highs = np.array([b["high"] for b in bars], dtype=float)
    vols = np.array([b["quote_vol"] for b in bars], dtype=float)

    p_min = float(lows.min())
    p_max = float(highs.max())
    if p_max <= p_min:
        return {"vah": p_max, "poc": p_min, "val": p_min}

    edges = np.linspace(p_min, p_max, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    profile = np.zeros(bins, dtype=float)

    for l, h, v in zip(lows, highs, vols):
        i0 = int(np.searchsorted(edges, l, side="right") - 1)
        i1 = int(np.searchsorted(edges, h, side="left"))
        i0 = max(0, min(bins - 1, i0))
        i1 = max(i0, min(bins - 1, i1))
        span = i1 - i0 + 1
        profile[i0 : i1 + 1] += v / span

    poc_idx = int(np.argmax(profile))
    total_vol = float(profile.sum())
    target_vol = 0.70 * total_vol

    lo_idx = poc_idx
    hi_idx = poc_idx
    cum_vol = float(profile[poc_idx])

    while cum_vol < target_vol and (lo_idx > 0 or hi_idx < bins - 1):
        left_v = profile[lo_idx - 1] if lo_idx > 0 else -1.0
        right_v = profile[hi_idx + 1] if hi_idx < bins - 1 else -1.0
        if left_v >= right_v:
            lo_idx -= 1
            cum_vol += float(profile[lo_idx])
        else:
            hi_idx += 1
            cum_vol += float(profile[hi_idx])

    return {
        "vah": round(float(centers[hi_idx]), 2),
        "poc": round(float(centers[poc_idx]), 2),
        "val": round(float(centers[lo_idx]), 2),
    }


def compute_avwap(bars: List[Dict[str, Any]], start_idx: int) -> float:
    sub = bars[start_idx:]
    pv = sum(((b["high"] + b["low"] + b["close"]) / 3.0) * b["base_vol"] for b in sub)
    v = sum(b["base_vol"] for b in sub)
    return round(pv / v, 2) if v > 0 else round(bars[-1]["close"], 2)


def sanitize(obj: Any) -> Any:
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return 0.0
        return obj
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    return obj


def next_pack_number() -> int:
    """Read previous pack_number from board_state.json and increment by 1 (starts at 1)."""
    if STATE_FILE.exists():
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as fh:
                prev_state = json.load(fh)
            prev_pack = prev_state.get("meta", {}).get("pack_number")
            if isinstance(prev_pack, int) and prev_pack >= 1:
                return prev_pack + 1
        except Exception:
            pass
    return 1


def build_board(smoke: bool = False) -> Dict[str, Any]:
    spot_bars = fetch_binance_spot_4h(limit=600)
    if len(spot_bars) < 200:
        raise RuntimeError(f"Insufficient Binance Spot 4H bars: {len(spot_bars)}")

    perp_taker = fetch_okx_perp_taker_4h(pages=4, smoke=smoke)
    oi_map = fetch_okx_oi_4h(pages=4, smoke=smoke)
    funding = fetch_okx_funding(smoke=smoke)

    # Align OKX perp metrics strictly onto closed Spot 4H timestamps
    aligned: List[Dict[str, Any]] = []
    for b in spot_bars:
        ts = b["ts"]
        pt = perp_taker.get(ts)
        oi = oi_map.get(ts)
        if pt is not None and oi is not None:
            row = dict(b)
            row.update(pt)
            row["oi_usd"] = oi
            aligned.append(row)

    if len(aligned) < 60:
        raise RuntimeError(f"Insufficient aligned Spot+Perp 4H bars: {len(aligned)}")

    # Rolling 30D (or max available up to 180 4H bars) anchored CVD series for clean visualization
    window_plot = min(180, len(aligned))
    plot_bars = aligned[-window_plot:]

    spot_cvd = np.cumsum([b["spot_delta_usd"] for b in plot_bars])
    perp_cvd = np.cumsum([b["perp_delta_usd"] for b in plot_bars])
    closes = np.array([b["close"] for b in plot_bars], dtype=float)
    oi_arr = np.array([b["oi_usd"] for b in plot_bars], dtype=float)

    # Rolling 7D (42 bars) and 30D (window_plot bars) normalized slopes
    w7 = min(42, len(plot_bars))
    w30 = len(plot_bars)

    def calc_metrics(w: int) -> Dict[str, float]:
        sub_bars = plot_bars[-w:]
        sub_spot_cvd = spot_cvd[-w:]
        sub_perp_cvd = perp_cvd[-w:]
        sub_closes = closes[-w:]
        sub_oi = oi_arr[-w:]

        avg_spot_vol = float(np.mean([b["quote_vol"] for b in sub_bars])) or 1.0
        avg_perp_vol = float(np.mean([b["perp_total_usd"] for b in sub_bars])) or 1.0

        spot_slope_norm = (ols_slope(sub_spot_cvd) / avg_spot_vol) * 100.0
        perp_slope_norm = (ols_slope(sub_perp_cvd) / avg_perp_vol) * 100.0
        price_slope_pct = ols_slope(np.log(sub_closes)) * w * 100.0
        oi_change_pct = ((sub_oi[-1] - sub_oi[0]) / sub_oi[0] * 100.0) if sub_oi[0] > 0 else 0.0
        price_change_pct = (sub_closes[-1] - sub_closes[0]) / sub_closes[0] * 100.0

        return {
            "spot_cvd_slope_norm": round(spot_slope_norm, 3),
            "perp_cvd_slope_norm": round(perp_slope_norm, 3),
            "spot_delta_sum_m": round(float(sum(b["spot_delta_usd"] for b in sub_bars)) / 1e6, 2),
            "perp_delta_sum_m": round(float(sum(b["perp_delta_usd"] for b in sub_bars)) / 1e6, 2),
            "price_slope_pct": round(price_slope_pct, 2),
            "price_change_pct": round(price_change_pct, 2),
            "oi_change_pct": round(oi_change_pct, 2),
        }

    m7 = calc_metrics(w7)
    m30 = calc_metrics(w30)

    # 24H (6 bars) OI quadrant
    oi_24h_pct = ((oi_arr[-1] - oi_arr[-7]) / oi_arr[-7] * 100.0) if len(oi_arr) >= 7 and oi_arr[-7] > 0 else 0.0
    price_24h_pct = ((closes[-1] - closes[-7]) / closes[-7] * 100.0) if len(closes) >= 7 else 0.0
    perp_24h_delta_m = sum(b["perp_delta_usd"] for b in plot_bars[-6:]) / 1e6

    if price_24h_pct >= 0 and oi_24h_pct >= 0:
        oi_quadrant = "NEW LONGS PILING IN"
    elif price_24h_pct >= 0 and oi_24h_pct < 0:
        oi_quadrant = "SHORT COVERING / SQUEEZE"
    elif price_24h_pct < 0 and oi_24h_pct < 0:
        oi_quadrant = "LONG FLUSH / DELEVERAGING"
    else:
        oi_quadrant = "NEW SHORTS PRESSING"

    # Structural Levels from full Binance Spot 4H history (30D=180 bars, 90D=540 bars)
    vp_30d = compute_volume_profile(spot_bars[-180:])
    vp_90d = compute_volume_profile(spot_bars[-min(540, len(spot_bars)) :])

    bars_90d = spot_bars[-min(540, len(spot_bars)) :]
    idx_90d_high = int(np.argmax([b["high"] for b in bars_90d]))
    idx_90d_low = int(np.argmin([b["low"] for b in bars_90d]))
    avwap_high = compute_avwap(bars_90d, idx_90d_high)
    avwap_low = compute_avwap(bars_90d, idx_90d_low)

    last = plot_bars[-1]
    price = last["close"]

    # Effort Without Result (last 6 closed 4H bars = 24H)
    avg_30d_vol = float(np.mean([b["quote_vol"] for b in spot_bars[-180:]])) or 1.0
    ewr_flags = []
    for b in plot_bars[-6:]:
        rng = max(b["high"] - b["low"], 1e-6)
        eff = abs(b["close"] - b["open"]) / rng
        vol_ratio = b["quote_vol"] / avg_30d_vol
        ewr_flags.append(vol_ratio >= 1.25 and eff <= 0.35)
    ewr_active = any(ewr_flags[-3:])
    last_vol_ratio = round(last["quote_vol"] / avg_30d_vol, 2)
    last_efficiency = round(abs(last["close"] - last["open"]) / max(last["high"] - last["low"], 1e-6), 2)

    # Closed-Candle Sweep-and-Failure (Bearish SFP) & Sweep-and-Reclaim (Bullish SFP)
    # Check last 3 closed 4H candles against prior 30-bar (5-day) swing high/low
    bearish_sfp = False
    bullish_reclaim = False
    swing_high_5d = max(b["high"] for b in spot_bars[-34:-4])
    swing_low_5d = min(b["low"] for b in spot_bars[-34:-4])

    for b in spot_bars[-3:]:
        if b["high"] > swing_high_5d and b["close"] < swing_high_5d:
            bearish_sfp = True
        if b["low"] < swing_low_5d and b["close"] > swing_low_5d:
            bullish_reclaim = True

    # Spot vs Perp Divergence Classification
    bearish_div = (
        m7["price_slope_pct"] > 0.5
        and m7["perp_cvd_slope_norm"] > 0.2
        and m7["spot_cvd_slope_norm"] <= 0.0
    )
    bullish_div = (
        m7["price_slope_pct"] < -0.5
        and m7["perp_cvd_slope_norm"] < -0.2
        and m7["spot_cvd_slope_norm"] >= 0.0
    )

    if bearish_div:
        divergence_status = "BEARISH DISTRIBUTION DIVERGENCE (Perp Pumping, Spot Selling)"
    elif bullish_div:
        divergence_status = "BULLISH ABSORPTION DIVERGENCE (Perp Flushing, Spot Holding)"
    elif m7["spot_cvd_slope_norm"] > 0.3 and m7["price_slope_pct"] > 0.5:
        divergence_status = "ALIGNED SPOT-LED DEMAND"
    elif m7["spot_cvd_slope_norm"] < -0.3 and m7["price_slope_pct"] < -0.5:
        divergence_status = "ALIGNED SPOT-LED SELLING"
    else:
        divergence_status = "NEUTRAL / CHOPPY FLOW"

    # 4-Regime Classifier
    above_poc_30d = price >= vp_30d["poc"]
    near_vah_30d = price >= vp_30d["vah"] * 0.985
    near_val_30d = price <= vp_30d["val"] * 1.015

    if (near_vah_30d or above_poc_30d) and (bearish_div or (bearish_sfp and m7["spot_cvd_slope_norm"] < 0)):
        regime = "DISTRIBUTION"
        posture = "SCALE OUT SWING BTC INTO STRENGTH / FAILED RETESTS"
    elif above_poc_30d and m7["spot_cvd_slope_norm"] > 0 and m30["price_slope_pct"] >= -1.0:
        regime = "HEALTHY MARKUP"
        posture = "HOLD SWING BTC — DO NOT FIGHT SPOT-LED UPTREND"
    elif (near_val_30d or not above_poc_30d) and (bullish_div or (bullish_reclaim and m7["spot_cvd_slope_norm"] >= -0.2)):
        regime = "ACCUMULATION / RECLAIM"
        posture = "PREPARE RE-ENTRY TRANCHE ON CONFIRMED CLOSED RECLAIM"
    else:
        regime = "MARKDOWN / CASCADE"
        posture = "DEFENSIVE USDT — AVOID EARLY DIP-BUYING"

    # 3-Tranche Distribution Exit Checklist
    t1_trigger = near_vah_30d and (bearish_div or ewr_active or funding["annualized_current_pct"] > 20.0)
    t2_trigger = (bearish_sfp or (not above_poc_30d and m7["spot_cvd_slope_norm"] < -0.2)) and m7["spot_cvd_slope_norm"] <= 0
    t3_trigger = (price < vp_30d["val"]) and m7["spot_cvd_slope_norm"] < -0.3 and m30["spot_cvd_slope_norm"] < 0

    distribution_matrix = [
        {
            "tranche": "Tranche 1 (25–30%)",
            "role": "Scale Into Strength",
            "status": "TRIGGERED" if t1_trigger else "WAIT",
            "rule": f"Price near/above 30D VAH (${vp_30d['vah']:,.0f}) + Spot lag / EWR / Hot Funding",
        },
        {
            "tranche": "Tranche 2 (35–40%)",
            "role": "Sweep-and-Failure / POC Loss",
            "status": "TRIGGERED" if t2_trigger else "WAIT",
            "rule": f"Closed 4H Bearish SFP or close below 30D POC (${vp_30d['poc']:,.0f}) with Spot CVD <= 0",
        },
        {
            "tranche": "Tranche 3 (Remaining)",
            "role": "Defensive Breakdown",
            "status": "TRIGGERED" if t3_trigger else "WAIT",
            "rule": f"Closed 4H below 30D VAL (${vp_30d['val']:,.0f}) with 7D & 30D Spot CVD accelerating down",
        },
    ]

    # 4-Stage Re-Entry Gate (Buying Exhaustion)
    g1_flush = oi_24h_pct <= -2.0 or m7["oi_change_pct"] <= -5.0 or (price <= vp_30d["val"])
    g2_funding_cool = funding["annualized_current_pct"] <= 10.0
    g3_spot_absorb = bullish_div or (m7["spot_cvd_slope_norm"] >= 0.0 and m7["spot_cvd_slope_norm"] > m30["spot_cvd_slope_norm"])
    g4_reclaim = bullish_reclaim and price > swing_low_5d

    reentry_gates = [
        {
            "gate": "1. Leverage Flush",
            "status": "PASS" if g1_flush else "WAIT",
            "detail": f"OI 24H: {oi_24h_pct:+.2f}% | OI 7D: {m7['oi_change_pct']:+.2f}%",
        },
        {
            "gate": "2. Retail Heat Cooled",
            "status": "PASS" if g2_funding_cool else "WAIT",
            "detail": f"Funding Ann.: {funding['annualized_current_pct']:+.2f}% (need <= +10%)",
        },
        {
            "gate": "3. Spot Absorption Inflection",
            "status": "PASS" if g3_spot_absorb else "WAIT",
            "detail": f"7D Spot Slope: {m7['spot_cvd_slope_norm']:+.2f} vs 30D: {m30['spot_cvd_slope_norm']:+.2f}",
        },
        {
            "gate": "4. Closed-Candle Reclaim",
            "status": "PASS" if g4_reclaim else "WAIT",
            "detail": f"5D Swing Low: ${swing_low_5d:,.0f} | Reclaim: {'YES' if bullish_reclaim else 'NO'}",
        },
    ]

    last_close_dt_utc = datetime.fromtimestamp(last["close_ts"] / 1000.0, tz=timezone.utc)
    last_close_dt_myt = last_close_dt_utc.astimezone(MYT)
    now_utc = datetime.now(timezone.utc)
    pack_number = next_pack_number()

    # Compact chart series (last 180 closed 4H bars = 30D)
    series = {
        "timestamps": [
            datetime.fromtimestamp(b["ts"] / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
            for b in plot_bars
        ],
        "close": [round(b["close"], 2) for b in plot_bars],
        "spot_cvd_m": [round(float(v) / 1e6, 2) for v in spot_cvd],
        "perp_cvd_m": [round(float(v) / 1e6, 2) for v in perp_cvd],
        "oi_b": [round(b["oi_usd"] / 1e9, 3) for b in plot_bars],
    }

    state = {
        "meta": {
            "pack_number": pack_number,
            "generated_utc": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
            "generated_myt": now_utc.astimezone(MYT).strftime("%Y-%m-%d %H:%M MYT"),
            "last_closed_bar_utc": last_close_dt_utc.strftime("%Y-%m-%d %H:%M UTC"),
            "last_closed_bar_myt": last_close_dt_myt.strftime("%Y-%m-%d %H:%M MYT"),
            "sources": {
                "spot": "Binance Vision (BTCUSDT 4H)",
                "perp": "OKX V5 Public (BTC-USDT-SWAP 4H)",
            },
            "aligned_bars": len(plot_bars),
        },
        "summary": {
            "price": round(price, 2),
            "price_24h_pct": round(price_24h_pct, 2),
            "regime": regime,
            "posture": posture,
            "divergence_status": divergence_status,
            "oi_usd_b": round(last["oi_usd"] / 1e9, 3),
            "oi_24h_pct": round(oi_24h_pct, 2),
            "oi_quadrant": oi_quadrant,
            "perp_24h_delta_m": round(perp_24h_delta_m, 2),
        },
        "slopes": {"d7": m7, "d30": m30},
        "funding": funding,
        "structure": {
            "vp_30d": vp_30d,
            "vp_90d": vp_90d,
            "avwap_from_90d_high": avwap_high,
            "avwap_from_90d_low": avwap_low,
            "swing_high_5d": round(swing_high_5d, 2),
            "swing_low_5d": round(swing_low_5d, 2),
            "bearish_sfp_3bar": bearish_sfp,
            "bullish_reclaim_3bar": bullish_reclaim,
            "ewr_active": ewr_active,
            "last_vol_ratio": last_vol_ratio,
            "last_efficiency": last_efficiency,
        },
        "distribution_matrix": distribution_matrix,
        "reentry_gates": reentry_gates,
        "series": series,
    }
    return sanitize(state)


def render_markdown_snapshot(state: Dict[str, Any]) -> str:
    s = state["summary"]
    m7 = state["slopes"]["d7"]
    m30 = state["slopes"]["d30"]
    st = state["structure"]
    f = state["funding"]
    lines = [
        f"# Pack #{state['meta'].get('pack_number', 1)} — BTC WHALE-FLOW SNAPSHOT — {state['meta']['last_closed_bar_utc']} ({state['meta']['last_closed_bar_myt']})",
        f"- **Spot Price:** ${s['price']:,.2f} ({s['price_24h_pct']:+.2f}% 24H)",
        f"- **Regime:** `{s['regime']}` | **Posture:** {s['posture']}",
        f"- **Lie Detector:** {s['divergence_status']}",
        f"- **7D Slopes (Norm):** Spot `{m7['spot_cvd_slope_norm']:+.2f}` ({m7['spot_delta_sum_m']:+.1f}M) | Perp `{m7['perp_cvd_slope_norm']:+.2f}` ({m7['perp_delta_sum_m']:+.1f}M) | Price `{m7['price_change_pct']:+.2f}%`",
        f"- **30D Slopes (Norm):** Spot `{m30['spot_cvd_slope_norm']:+.2f}` ({m30['spot_delta_sum_m']:+.1f}M) | Perp `{m30['perp_cvd_slope_norm']:+.2f}` ({m30['perp_delta_sum_m']:+.1f}M) | Price `{m30['price_change_pct']:+.2f}%`",
        f"- **Derivatives Fuel:** OKX OI `${s['oi_usd_b']:.3f}B` ({s['oi_24h_pct']:+.2f}% 24H) | Quadrant: `{s['oi_quadrant']}` | Funding Ann.: `{f['annualized_current_pct']:+.2f}%`",
        f"- **30D Structure:** VAH `${st['vp_30d']['vah']:,.0f}` | POC `${st['vp_30d']['poc']:,.0f}` | VAL `${st['vp_30d']['val']:,.0f}`",
        f"- **90D Anchors:** AVWAP High `${st['avwap_from_90d_high']:,.0f}` | AVWAP Low `${st['avwap_from_90d_low']:,.0f}`",
        f"- **Closed-Bar Triggers:** Bearish SFP `{st['bearish_sfp_3bar']}` | Bullish Reclaim `{st['bullish_reclaim_3bar']}` | Effort-No-Result `{st['ewr_active']}`",
        "",
        "## Distribution Exit Matrix",
    ]
    for row in state["distribution_matrix"]:
        lines.append(f"- **{row['tranche']} ({row['role']}):** `{row['status']}` — {row['rule']}")
    lines.append("")
    lines.append("## 4-Stage Re-Entry Gate")
    for g in state["reentry_gates"]:
        lines.append(f"- **{g['gate']}:** `{g['status']}` — {g['detail']}")
    return "\n".join(lines) + "\n"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", help="Print live raw API samples for verification")
    args = parser.parse_args()

    state = build_board(smoke=args.smoke_test)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(STATE_FILE, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, allow_nan=False)

    md = render_markdown_snapshot(state)
    with open(SNAPSHOT_FILE, "w", encoding="utf-8") as fh:
        fh.write(md)

    print(f"[OK] Wrote {STATE_FILE} and {SNAPSHOT_FILE}")
    print(md)


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"[ERROR] {err}", file=sys.stderr)
        sys.exit(1)
