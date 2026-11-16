"""A limit order book with price-time priority.

Prices are integer ticks to avoid floating point comparisons. Each price
level is a FIFO queue, so earlier orders at the same price fill first.
"""
from __future__ import annotations

from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass
from itertools import count

BUY, SELL = 1, -1


@dataclass
class Order:
    id: int
    owner: str
    side: int
    price: int
    qty: int


@dataclass(frozen=True)
class Trade:
    price: int          # always the resting (maker) order's price
    qty: int
    maker: str
    taker: str
    taker_side: int
    maker_order_id: int


class OrderBook:
    def __init__(self):
        self._levels = {BUY: {}, SELL: {}}   # price -> deque[Order]
        self._prices = {BUY: [], SELL: []}   # sorted ascending
        self._orders = {}                    # id -> Order (resting only)
        self._ids = count(1)

    # ---- queries ---------------------------------------------------------
    def best_bid(self):
        return self._prices[BUY][-1] if self._prices[BUY] else None

    def best_ask(self):
        return self._prices[SELL][0] if self._prices[SELL] else None

    def depth(self, side, price) -> int:
        return sum(o.qty for o in self._levels[side].get(price, ()))

    def __len__(self):
        return len(self._orders)

    # ---- actions ---------------------------------------------------------
    def submit(self, owner, side, price, qty, ioc=False):
        """Submit a limit order. price=None makes it a market order.

        Returns (order_id, trades). order_id is None if nothing rests
        (fully filled, market order, or immediate-or-cancel remainder).
        """
        if side not in (BUY, SELL) or qty <= 0:
            raise ValueError("bad side or quantity")
        trades = []
        opp = -side
        while qty > 0 and self._prices[opp]:
            best = self._prices[opp][0] if opp == SELL else self._prices[opp][-1]
            if price is not None and side * (price - best) < 0:
                break  # no longer crosses
            queue = self._levels[opp][best]
            resting = queue[0]
            fill = min(qty, resting.qty)
            trades.append(Trade(best, fill, resting.owner, owner, side, resting.id))
            qty -= fill
            resting.qty -= fill
            if resting.qty == 0:
                queue.popleft()
                del self._orders[resting.id]
                if not queue:
                    self._drop_level(opp, best)

        if qty == 0 or price is None or ioc:
            return None, trades
        order = Order(next(self._ids), owner, side, price, qty)
        if price not in self._levels[side]:
            self._levels[side][price] = deque()
            insort(self._prices[side], price)
        self._levels[side][price].append(order)
        self._orders[order.id] = order
        return order.id, trades

    def cancel(self, order_id) -> bool:
        order = self._orders.pop(order_id, None)
        if order is None:
            return False  # already filled or cancelled
        queue = self._levels[order.side][order.price]
        queue.remove(order)
        if not queue:
            self._drop_level(order.side, order.price)
        return True

    def _drop_level(self, side, price):
        del self._levels[side][price]
        prices = self._prices[side]
        prices.pop(bisect_left(prices, price))
