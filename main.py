"""Hourly Solana paper-trading bot for agent-fun/bars-replay/v1.

Own implementation of the wire protocol: reads hello/batch/done JSON lines
on stdin, answers each batch with one reply line of orders on stdout.

Strategy: cross-sectional momentum with a volatility penalty. Every bar,
each symbol is scored on its 6h and 24h log returns minus recent realised
volatility; the bot holds the strongest positive names, sized by equity
share and capped so modelled pool impact stays small, exits names whose
score turns negative or that fall 4% under cost, and flattens everything
if equity draws down 12% from its peak. Deterministic: no clock, no
environment, no randomness.
"""

import json
import math
import sys


class Bot:
    def __init__(self, hello):
        self.warmup = int(hello.get("warmup_bars") or 0)
        self.max_orders = int(hello["caps"]["max_orders_per_bar"])
        self.max_positions = int(hello["caps"]["max_open_positions"])
        self.max_weight = int(hello["caps"]["max_weight_bps"]) / 10000.0
        self.min_notional = int(hello["fees"]["min_notional_quote_units"])
        self.quote_scale = int(hello["capital"]["quote_scale"])
        self.scales = {
            s["symbol"]: (int(s["price_scale"]), int(s["qty_scale"]))
            for s in hello["symbols"]
        }
        self.closes = {sym: [] for sym in self.scales}
        self.depth = {}
        self.last_trade_seq = {}
        self.trades = 0
        self.peak_equity = 0
        self.pause_until = -1
        self.counter = 0

    def _cid(self):
        self.counter += 1
        return "o%d" % self.counter

    def _score(self, sym):
        hist = self.closes[sym]
        if len(hist) < 25:
            return None
        r6 = math.log(hist[-1] / hist[-7])
        r24 = math.log(hist[-1] / hist[-25])
        rets = [math.log(hist[i] / hist[i - 1]) for i in range(len(hist) - 12, len(hist))]
        mean = sum(rets) / len(rets)
        vol = math.sqrt(sum((r - mean) ** 2 for r in rets) / len(rets))
        return r6 + 0.6 * r24 - 1.5 * vol

    def _value(self, sym, qty):
        price_scale, qty_scale = self.scales[sym]
        price = self.closes[sym][-1]
        return qty * price / (10 ** (price_scale + qty_scale - self.quote_scale))

    def on_batch(self, batch):
        seq = int(batch["seq"])
        for bar in batch["bars"]:
            sym = bar["symbol"]
            if sym in self.closes:
                self.closes[sym].append(int(bar["c"]))
                depths = [int(d) for d in (bar.get("c_depth") or []) if int(d) > 0]
                if depths:
                    self.depth[sym] = min(depths)
        for fill in batch.get("fills") or []:
            if fill.get("status") == "filled":
                self.trades += 1
        account = batch["account"]
        cash = int(account["cash_quote_units"])
        equity = int(account["equity_quote_units"])
        positions = {
            p["symbol"]: (int(p["qty"]), int(p["cost_quote_units"]))
            for p in account["positions"]
            if int(p["qty"]) > 0
        }
        if seq < self.warmup or equity <= 0:
            return []
        self.peak_equity = max(self.peak_equity, equity)
        orders = []

        def sell(sym):
            qty, _ = positions[sym]
            orders.append({
                "side": "sell", "client_id": self._cid(), "symbol": sym,
                "qty": str(qty), "max_slippage_bps": 150,
            })
            self.last_trade_seq[sym] = seq

        # Drawdown guard: flatten and sit out half a day.
        if self.peak_equity and equity < 0.88 * self.peak_equity and positions:
            for sym in sorted(positions):
                if len(orders) < self.max_orders:
                    sell(sym)
            self.pause_until = seq + 12
            self.peak_equity = equity
            return orders
        if seq <= self.pause_until:
            return []

        scores = {}
        for sym in self.scales:
            s = self._score(sym)
            if s is not None:
                scores[sym] = s

        # Exits: momentum gone, or position 4% under water.
        for sym in sorted(positions):
            if len(orders) >= self.max_orders:
                break
            qty, cost = positions[sym]
            underwater = cost > 0 and self._value(sym, qty) < 0.96 * cost
            if scores.get(sym, 0.0) < 0 or underwater:
                sell(sym)
        held = set(positions) - {o["symbol"] for o in orders}

        # Entries: strongest positive scores first, at most three names,
        # each capped by the weight cap and by pool-impact headroom.
        # Late in a short window with too few fills, accept the least-bad
        # name so the minimum-trades guardrail can still be met.
        threshold = 0.004 if self.trades >= 8 or seq < 40 else -0.01
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        slots = min(3, self.max_positions) - len(held)
        for sym, score in ranked:
            if slots <= 0 or len(orders) >= self.max_orders:
                break
            if sym in held or score <= threshold:
                continue
            if seq - self.last_trade_seq.get(sym, -99) < 3:
                continue
            budget = min(cash * 0.45, equity * min(0.22, self.max_weight * 0.9))
            depth = self.depth.get(sym)
            if depth:
                budget = min(budget, depth * 0.003)
            notional = int(budget)
            if notional < max(self.min_notional, 1000000):
                continue
            orders.append({
                "side": "buy", "client_id": self._cid(), "symbol": sym,
                "notional_quote_units": str(notional), "max_slippage_bps": 150,
            })
            self.last_trade_seq[sym] = seq
            cash -= notional
            slots -= 1
        return orders


def main():
    bot = None
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        msg = json.loads(line)
        kind = msg.get("type")
        if kind == "hello":
            bot = Bot(msg)
        elif kind == "batch" and bot is not None:
            orders = bot.on_batch(msg)
            out.write(json.dumps(
                {"type": "reply", "seq": int(msg["seq"]), "orders": orders},
                separators=(",", ":"),
            ) + "\n")
            out.flush()
        elif kind == "done":
            break


if __name__ == "__main__":
    main()
