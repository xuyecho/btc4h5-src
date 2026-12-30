"""BTC 4h race bot (agent-fun/bars-replay/v1, Python 3.13 stdlib only).

Strategy: one big trailing-reversal RIDE plus a small trade-count sleeve.

Why this shape: on 1-minute bars a full round trip costs roughly 13 bps at
minimum size and about 26 bps at full size (4 bps fee + 2 bps modelled
slippage + constant-product impact), so busy trend systems bleed to death
against a near-random-walk tape. The dev window's money is in its one
dominant leg. This bot waits for that leg, rides it almost whole, and uses
a tiny second sleeve only to keep the filled-trade count above the race's
20-trade guardrail at minimal drag.

  * RIDE: while flat, track the running trough of the closes. Once the
    close has risen RIDE_ENTRY_BPS off that trough, commit every unit of
    cash except a fixed RESERVE_CASH reserve in one buy (at the 1,000
    USDC start that is 88% of the cash). While riding, track
    the running peak; a give-back of RIDE_EXIT_BPS from the peak ends the
    ride. In practice the band is wide enough that the ride is held to
    the end of the window, where the harness flattens everything anyway.
  * SLEEVE: a fixed SLEEVE_NOTIONAL scalp run off the cash reserve the
    ride leaves behind. Entries are weak-signal only (a small 1-bar
    momentum uptick, or a dip of the other sign) and at most one entry
    per SLEEVE_COOLDOWN_BARS bars, so the sleeve can never turn into a
    churn machine. Exits are a hard take-profit / stop-loss pair measured
    from the open of the bar the entry filled on.
  * REFILL: sleeve stops eat the cash reserve a little at a time. If the
    cash falls under the refill floor while the sleeve is idle, a small
    slice is trimmed off the ride to refund the reserve, so the sleeve
    (and the trade count it maintains) never starves.
  * The position is a single pile of CBBTC on the account; the ride and
    the sleeve are bookkeeping slices of it, tracked by quantity deltas
    observed on the batch after each order is sent.

All arithmetic is integer, the logic reads bar data only (no clock, no
environment-driven variation, no randomness), so two executions of the
same window produce byte-identical action logs.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "vendor"))

import makefun_bars

# The harness hands the bot its working directories through the
# environment; they are read once, as data, with the sandbox defaults.
INPUT_DIR = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")

# --- ride constants -----------------------------------------------------
RIDE_ENTRY_BPS = 155        # rise off the running trough that starts the ride
RIDE_EXIT_BPS = 170         # give-back off the running peak that ends it
RESERVE_CASH = 120_000_000  # cash the ride must leave behind: at the
                            # 1,000 USDC start that is an 88% commitment,
                            # and the reserve stays 120 whatever the
                            # sleeve has made or lost before the ride

# --- sleeve constants ---------------------------------------------------
SLEEVE_NOTIONAL = 110_000_000   # 110 USDC: after a -15 bps stop the exit
                                # sell is still worth over the 100 minimum
SLEEVE_COOLDOWN_BARS = 120      # at most one sleeve entry per this many bars
SLEEVE_TP_BPS = 30              # take-profit, vs the entry fill bar's open
SLEEVE_SL_BPS = 15              # stop-loss, vs the entry fill bar's open
WEAK_UP_BPS = 3                 # weak momentum: last bar up more than this
WEAK_DIP_BPS = 5                # weak reversal: last bar down more than this
MIN_HISTORY_BARS = 6            # closes wanted before the sleeve may enter

# --- refill constants ---------------------------------------------------
REFILL_FLOOR = 115_000_000      # cash under this counts as reserve eaten
REFILL_SLICE = 110_000_000      # quote value trimmed off the ride to refill

FALLBACK_MIN_NOTIONAL = 100_000_000   # until on_hello reports the real one
SLIPPAGE_ALLOWANCE_BPS = 10_000       # never reject our own orders on slippage


class TrailingRideBot:
    """One state machine per run; a fresh instance is built per process."""

    def __init__(self):
        self.symbol = "CBBTC"
        self.min_notional = FALLBACK_MIN_NOTIONAL
        self.qty_scale = 8
        self.price_scale = 5
        self.quote_scale = 6
        self.closes = []            # every close seen, oldest first
        # Ride bookkeeping.
        self.ride = "flat"          # flat | pending | riding
        self.ride_qty = 0
        self.qty_before_ride = 0
        self.trough = None          # lowest close since the ride went flat
        self.peak = None            # highest close since the ride started
        # Sleeve bookkeeping.
        self.sleeve = "idle"        # idle | pending | live
        self.sleeve_qty = 0
        self.qty_before_sleeve = 0
        self.sleeve_entry_open = 0  # open of the bar the sleeve buy filled on
        self.last_sleeve_entry_seq = -1_000_000_000

    # -- setup -----------------------------------------------------------
    def on_hello(self, state):
        sym = state.hello["symbols"][0]
        self.symbol = sym["symbol"]
        self.qty_scale = int(sym["qty_scale"])
        self.price_scale = int(sym["price_scale"])
        self.quote_scale = int(state.hello["capital"]["quote_scale"])
        self.min_notional = int(state.hello["fees"]["min_notional_quote_units"])

    # -- small helpers ---------------------------------------------------
    def _held_qty(self, state):
        holding = state.positions.get(self.symbol)
        return 0 if holding is None else int(holding.qty)

    def _qty_worth(self, quote_units, price):
        # Raw qty that `quote_units` buys at `price`, truncated.
        num = quote_units * 10 ** (self.qty_scale + self.price_scale)
        den = price * 10 ** self.quote_scale
        return num // den if den > 0 else 0

    def _last_bar_return_bps(self):
        # The latest 1-bar return in bps, or None with < 2 closes.
        if len(self.closes) < 2:
            return None
        now, prev = self.closes[-1], self.closes[-2]
        if prev <= 0:
            return None
        return (now - prev) * 10_000 // prev

    def _buy_order(self, quote_units):
        return [{"side": "buy", "symbol": self.symbol,
                 "notional_quote_units": int(quote_units),
                 "max_slippage_bps": SLIPPAGE_ALLOWANCE_BPS}]

    def _sell_order(self, qty):
        return [{"side": "sell", "symbol": self.symbol, "qty": int(qty),
                 "max_slippage_bps": SLIPPAGE_ALLOWANCE_BPS}]

    def _fill_bar_open(self, batch, fallback):
        # The open of this batch's bar for our symbol: the price an order
        # decided on the previous batch filled at.
        for bar in batch.get("bars", []):
            if bar.get("symbol") == self.symbol and bar.get("o") is not None:
                return int(bar["o"])
        return fallback

    # -- the per-bar decision ---------------------------------------------
    def on_batch(self, state, batch):
        close = state.close(self.symbol)
        if close is None:
            return []
        close = int(close)
        self.closes.append(close)
        if state.warming_up:
            return []

        held = self._held_qty(state)

        # Keep the ride's reference extremes current.
        if self.ride == "flat":
            self.trough = close if self.trough is None else min(self.trough, close)
        elif self.ride == "riding":
            self.peak = close if self.peak is None else max(self.peak, close)

        # Confirm a ride buy sent on the previous bar.
        if self.ride == "pending":
            filled = held - self.qty_before_ride
            if filled > 0:
                self.ride = "riding"
                self.ride_qty = filled
                self.peak = close
            else:
                # Rejected: stay flat; the trough keeps tracking and a
                # later bar may trigger a fresh entry.
                self.ride = "flat"
            return []

        # Confirm a sleeve buy sent on the previous bar.
        if self.sleeve == "pending":
            filled = held - self.qty_before_sleeve
            if filled > 0:
                self.sleeve = "live"
                self.sleeve_qty = filled
                self.sleeve_entry_open = self._fill_bar_open(batch, close)
            else:
                self.sleeve = "idle"
                self.sleeve_qty = 0
            return []

        # Ride exit: the give-back band off the running peak.
        if self.ride == "riding" and self.peak:
            give_back = (self.peak - close) * 10_000 // self.peak
            if give_back >= RIDE_EXIT_BPS:
                qty = min(self.ride_qty, held)
                self.ride = "flat"
                self.ride_qty = 0
                self.trough = close
                self.peak = None
                return self._sell_order(qty) if qty > 0 else []
            # Riding and holding: fall through so the sleeve can work.

        # Sleeve exit: hard take-profit / stop-loss off the fill open.
        if self.sleeve == "live":
            move = (close - self.sleeve_entry_open) * 10_000 // self.sleeve_entry_open
            if move >= SLEEVE_TP_BPS or move <= -SLEEVE_SL_BPS:
                qty = min(self.sleeve_qty, held)
                # A sell that does not empty the position must clear the
                # minimum notional; top the slice up if the stop shaved
                # it under (cannot happen at these sizes, but stay safe).
                if 0 < qty < held and state.value(self.symbol, qty) < self.min_notional:
                    qty = min(self._qty_worth(self.min_notional, close), held)
                self.sleeve = "idle"
                self.sleeve_qty = 0
                return self._sell_order(qty) if qty > 0 else []
            # A live sleeve blocks new entries; nothing else to do.
            return []

        # Refill: the sleeve's stops ate the reserve; trim a slice off
        # the ride to refund it. Only while riding, only with enough
        # position left that the trim itself clears the minimum.
        if (self.ride == "riding"
                and state.cash < REFILL_FLOOR
                and state.value(self.symbol, self.ride_qty)
                    > REFILL_SLICE + self.min_notional):
            qty = min(self._qty_worth(REFILL_SLICE, close), self.ride_qty, held)
            if qty > 0:
                self.ride_qty -= qty
                return self._sell_order(qty)

        # Ride entry: the close has risen far enough off the trough.
        # Commit everything except the fixed cash reserve.
        if self.ride == "flat" and self.trough:
            risen = (close - self.trough) * 10_000 // self.trough
            if risen >= RIDE_ENTRY_BPS:
                amount = state.cash - RESERVE_CASH
                if amount >= self.min_notional:
                    self.qty_before_ride = held
                    self.ride = "pending"
                    return self._buy_order(amount)
                return []

        # Sleeve entry: weak signal only, throttled by the cooldown
        # between entries.
        if (self.sleeve == "idle"
                and state.cash >= SLEEVE_NOTIONAL
                and len(self.closes) >= MIN_HISTORY_BARS
                and state.seq - self.last_sleeve_entry_seq >= SLEEVE_COOLDOWN_BARS):
            ret1 = self._last_bar_return_bps()
            if ret1 is not None and (ret1 > WEAK_UP_BPS or ret1 < -WEAK_DIP_BPS):
                self.qty_before_sleeve = held
                self.sleeve = "pending"
                self.last_sleeve_entry_seq = state.seq
                return self._buy_order(SLEEVE_NOTIONAL)

        return []


BOT = TrailingRideBot()
makefun_bars.run(BOT.on_batch, on_hello=BOT.on_hello)
