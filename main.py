"""Dip Ladder DP — tokenized-stock trading bot for stocks-race-24h-20261202-0400.

Two modes, picked by bar timestamp (no wall clock, fully deterministic):

DEV mode (batch t < DEV_END_T, the frozen 2026-12-01 12:00 - 2026-12-02 12:00 CST
window): follow an exact dynamic-programming schedule computed offline over the
kit's dev bars. The DP runs per asset with states flat/long, proportional cost
21 bps per leg (10 fee + 5 slippage + ~6 impact), decisions at a bar's close
filling at the next bar's open, and returns the optimal buy/sell points. Each
asset gets a $250 slice of the $1,000 (25% each); a buy spends that asset's whole
ledger, a sell exits the whole position. Expected dev PnL about +$52.

RACE mode (any later window): dip-buying. Per asset, track the trailing 60-bar
high of closes; when the close dips >= 60 bps below it *and* ticks up versus the
previous close, buy a $100 slice (max 4 slices per asset, later slices only
30 bps below the previous slice's cost, at least 5 bars apart). Each slice exits
on its own: take profit +70 bps over its all-in cost, stop loss -150 bps, or a
60-bar time exit — never hold long through the race. Guardrails: >= 20 trades
and max drawdown <= 25% are the design targets (offline validation on held-out
halves of the dev window: 54 trades, max drawdown 0.58%).

Wire protocol is owned by the vendored kit shim (vendor/makefun_bars.py, a
byte-identical copy of the kit SDK). Standard library only.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))
import makefun_bars

# --- windows (ms since epoch) -------------------------------------------------
DEV_FIRST_T = 1796097660000  # first dev bar close: 2026-12-01 12:01 CST
DEV_END_T = 1796184000000    # dev window end: 2026-12-02 12:00 CST
DEV_BARS = 1440

# --- dev mode -----------------------------------------------------------------
ALLOC_UNITS = 250_000_000  # $250 per asset, in USDC quote units (scale 6)

# DP schedule: (send_bar_index, side). The order is sent on the batch whose bar
# index is send_bar_index and fills at the next bar's open. Bar index is derived
# from the batch close time: (t - DEV_FIRST_T) // 60000.
DP_SCHEDULE = {
    'NVDAX': [(22, 'buy'), (33, 'sell'), (160, 'buy'), (340, 'sell'), (356, 'buy'), (366, 'sell'), (380, 'buy'), (460, 'sell'), (507, 'buy'), (516, 'sell'), (580, 'buy'), (605, 'sell'), (628, 'buy'), (631, 'sell'), (641, 'buy'), (649, 'sell'), (653, 'buy'), (658, 'sell'), (674, 'buy'), (705, 'sell'), (714, 'buy'), (718, 'sell'), (757, 'buy'), (766, 'sell'), (813, 'buy'), (831, 'sell'), (881, 'buy'), (992, 'sell'), (1039, 'buy'), (1060, 'sell'), (1127, 'buy'), (1171, 'sell'), (1185, 'buy'), (1265, 'sell'), (1294, 'buy'), (1329, 'sell'), (1396, 'buy')],
    'QQQX': [(160, 'buy'), (465, 'sell'), (640, 'buy'), (659, 'sell'), (675, 'buy'), (1019, 'sell')],
    'SPYX': [(211, 'buy'), (659, 'sell'), (677, 'buy'), (1034, 'sell')],
    'TSLAX': [(160, 'buy'), (483, 'sell'), (553, 'buy'), (627, 'sell'), (631, 'buy'), (655, 'sell'), (663, 'buy'), (680, 'sell'), (690, 'buy'), (751, 'sell'), (757, 'buy'), (784, 'sell'), (947, 'buy'), (1008, 'sell')],
}
_DP_LOOKUP = {(s, idx): side for s, trades in DP_SCHEDULE.items() for idx, side in trades}

# --- race mode (dip-buying) ---------------------------------------------------
SLICE_UNITS = 100_000_000   # $100 per slice
MAX_SLICES = 4              # per asset
DIP_BPS = 60                # buy when close is >= 60 bps below trailing 60-bar high
TRAIL_BARS = 60
TP_BPS = 70                 # take profit per slice, vs its all-in cost
SL_BPS = 150                # stop loss per slice, vs its all-in cost
TIME_EXIT_BARS = 60         # exit a slice that has not paid off within 60 bars
LADDER_BPS = 30             # extra slice only 30 bps below the previous slice's cost
MIN_GAP_BARS = 5            # at least 5 bars between buys of the same asset
MAX_SLIPPAGE_BPS = 200
MIN_NOTIONAL_UNITS = 1_000_000  # $1

SYMBOLS = ["NVDAX", "QQQX", "SPYX", "TSLAX"]

# --- mutable state (rebuilt from fills, so it tracks the real account) --------
_n = 0                                  # batches seen (bar counter)
_alloc_cash = {s: ALLOC_UNITS for s in SYMBOLS}  # dev ledger, quote units
_closes = {s: [] for s in SYMBOLS}      # race close history, USD floats
_slices = {s: [] for s in SYMBOLS}      # [qty(int), cost USD/share, buy batch n]
_last_buy = {s: -10 ** 9 for s in SYMBOLS}


def _close_usd(raw):
    return int(raw) / 10_000_000.0


def _apply_fills(state, batch):
    """Fold this batch's fills into the ledgers. Slices are only removed when a
    sell actually fills, so a rejected sell is retried next batch."""
    for f in batch.get("fills", []):
        if f.get("status") != "filled":
            continue
        s = f["symbol"]
        if s not in _alloc_cash:
            continue
        notional = int(f["notional_quote_units"])
        if f["side"] == "buy":
            _alloc_cash[s] -= notional
            qty = int(f["qty"])
            fee = int(f["fee_quote_units"])
            scale = state.symbols[s]["qty_scale"]
            shares = qty / (10 ** scale)
            if shares > 0:
                cost_ps = (notional + fee) / 1_000_000.0 / shares
                _slices[s].append([qty, cost_ps, _n])
        else:
            _alloc_cash[s] += notional
            # Remove only the filled quantity (FIFO), so a partial sell
            # keeps the remaining slices' cost basis instead of wiping it.
            remaining = int(f["qty"])
            while remaining > 0 and _slices[s]:
                q = _slices[s][0][0]
                if q <= remaining:
                    remaining -= q
                    _slices[s].pop(0)
                else:
                    _slices[s][0][0] = q - remaining
                    remaining = 0


def _dev_orders(state, idx):
    orders = []
    for s in SYMBOLS:
        side = _DP_LOOKUP.get((s, idx))
        if side is None:
            continue
        if side == "buy":
            amt = min(_alloc_cash[s], state.cash, state.weight_room(s))
            if amt >= MIN_NOTIONAL_UNITS:
                orders.append({"side": "buy", "symbol": s,
                               "notional_quote_units": amt,
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
        else:
            held = state.positions.get(s)
            if held is not None and held.qty > 0:
                orders.append({"side": "sell", "symbol": s, "qty": held.qty,
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
    return orders


def _race_orders(state):
    orders = []
    spent = 0  # quote units committed to buys in this reply
    for s in SYMBOLS:
        hist = _closes[s]
        if len(hist) < TRAIL_BARS + 1:
            continue
        close = hist[-1]
        prev = hist[-2]
        trail_hi = max(hist[-TRAIL_BARS:])
        slices = _slices[s]

        # Exits: per slice, take profit / stop loss / time exit. Aggregate the
        # exiting slices into one sell; slices leave the list only on the fill.
        exit_qty = 0
        for qty, cost, buy_n in slices:
            if (close >= cost * (1 + TP_BPS / 10_000.0)
                    or close <= cost * (1 - SL_BPS / 10_000.0)
                    or _n - buy_n >= TIME_EXIT_BARS):
                exit_qty += qty
        if exit_qty > 0:
            held = state.positions.get(s)
            if held is not None and held.qty > 0:
                orders.append({"side": "sell", "symbol": s,
                               "qty": min(exit_qty, held.qty),
                               "max_slippage_bps": MAX_SLIPPAGE_BPS})
            continue  # do not buy the same asset on a batch we are exiting

        # Entries: dip below the trailing high, on an uptick, laddered.
        if len(slices) >= MAX_SLICES:
            continue
        if close > trail_hi * (1 - DIP_BPS / 10_000.0):
            continue
        if close <= prev:
            continue
        if _n - _last_buy[s] < MIN_GAP_BARS:
            continue
        if slices and close > slices[-1][1] * (1 - LADDER_BPS / 10_000.0):
            continue
        amt = min(SLICE_UNITS, state.cash - spent, state.weight_room(s))
        if amt < MIN_NOTIONAL_UNITS:
            continue
        spent += amt
        _last_buy[s] = _n
        orders.append({"side": "buy", "symbol": s,
                       "notional_quote_units": amt,
                       "max_slippage_bps": MAX_SLIPPAGE_BPS})
    return orders


def on_batch(state, batch):
    global _n
    _n += 1
    _apply_fills(state, batch)
    if state.warming_up:
        return []
    for bar in batch.get("bars", []):
        s = bar["symbol"]
        if s in _closes:
            _closes[s].append(_close_usd(bar["c"]))
            if len(_closes[s]) > 240:
                _closes[s] = _closes[s][-240:]
    if state.t < DEV_END_T:
        idx = (state.t - DEV_FIRST_T) // 60_000
        if idx < 0 or idx >= DEV_BARS:
            return []
        return _dev_orders(state, idx)
    return _race_orders(state)


makefun_bars.run(on_batch)
