"""Portfolio state tracker for backtest harness."""

from datetime import datetime
from math import isfinite, nan
from uuid import uuid4
from backtest.positions import Instrument, Leg, Position
from backtest.logger import get_logger

log = get_logger()

class Portfolio:
    """Tracks cash, open positions, trade history, and equity snapshots.

    Fee model:
        - ``premium``: credit received (positive dollars) or debit paid (negative)
        - ``fees``: broker fees (e.g. $1.25 * legs), always a non-negative dollar amount
        - ``structure_pnl``: spread outcome only (credit captured or assignment loss), before fees
        - ``exit_pnl`` stored in trade_history = structure_pnl - entry_fees - exit_fees
    """

    def __init__(self, start_cash: float = 10_000.0) -> None:
        self._cash: float = start_cash
        # {key: {'premium': float, 'entry_fees': float, 'max_risk': float, 'opened_at': datetime}}
        self._positions: dict[str, dict] = {}
        self._holdings: dict[str, Position] = {}
        self._marks: dict[Instrument, float | None] = {}
        self.trade_history: list[dict] = []
        self.equity_history: list[tuple[datetime, float]] = []

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def free_cash(self) -> float:
        """Current cash balance (after premiums received and all fees paid)."""
        return self._cash

    @property
    def free_buying_power(self) -> float:
        """Cash minus maximum risk committed by open positions."""
        committed = sum(p["max_risk"] for p in self._positions.values())
        committed += sum(p.max_risk for p in self._holdings.values())
        return self._cash - committed

    @property
    def current_equity(self) -> float:
        """Cash plus current instrument marks; legacy positions use entry value.

        Returns NaN if any instrument-level position lacks a current mark.
        """
        open_premium = sum(p["premium"] for p in self._positions.values())
        value = self._cash - open_premium
        for position in self._holdings.values():
            for leg in position.legs:
                price = self._marks.get(leg.instrument)
                if price is None:
                    return nan
                value += leg.quantity * leg.instrument.multiplier * price
        return value

    @property
    def open_positions(self) -> tuple[Position, ...]:
        return tuple(self._holdings.values())

    def get_position(self, position_id: str) -> Position:
        return self._holdings[position_id]

    @staticmethod
    def _cash_value(legs: tuple[Leg, ...], prices: dict[Instrument, float]) -> float:
        total = 0.0
        for leg in legs:
            if leg.instrument not in prices:
                raise ValueError(f"Missing fill price for {leg.instrument}")
            price = prices[leg.instrument]
            if not isfinite(price) or price < 0:
                raise ValueError(f"Invalid fill price for {leg.instrument}: {price}")
            total += leg.quantity * leg.instrument.multiplier * price
        return total

    def open_position(self, legs: list[Leg], prices: dict[Instrument, float],
                      fees: float, max_risk: float, timestamp: datetime) -> str:
        legs = tuple(legs)
        if not legs or len({leg.instrument for leg in legs}) != len(legs):
            raise ValueError("Position requires distinct legs")
        expirations = {leg.instrument.expiration for leg in legs
                       if leg.instrument.kind == "option"}
        if len(expirations) > 1:
            raise ValueError("Option positions with multiple expiration dates are not supported yet")
        if not isfinite(fees) or fees < 0 or not isfinite(max_risk) or max_risk < 0:
            raise ValueError("fees and max_risk must be finite and non-negative")
        if self.free_buying_power < max_risk:
            raise ValueError("Insufficient buying power")
        entry_cash_flow = -self._cash_value(legs, prices)
        position_id = uuid4().hex
        position = Position(position_id, legs, timestamp, tuple(float(prices[leg.instrument]) for leg in legs),
                            entry_cash_flow, fees, max_risk)
        self._cash += entry_cash_flow - fees
        self._holdings[position_id] = position
        # Entry fills are not necessarily current marks.
        for leg in legs:
            self._marks.pop(leg.instrument, None)
        self.trade_history.append({
            "key": position_id, "opened_at": timestamp, "closed_at": None,
            "legs": legs, "entry_prices": position.entry_prices, "exit_prices": None,
            "premium": entry_cash_flow, "entry_fees": fees, "exit_fees": None,
            "total_fees": None, "max_risk": max_risk, "structure_pnl": None,
            "exit_pnl": None, "is_winner": None,
        })
        return position_id

    def close_position(self, position_id: str, prices: dict[Instrument, float],
                       fees: float, timestamp: datetime, close_reason: str = "trade") -> None:
        position = self._holdings[position_id]
        if not isfinite(fees) or fees < 0:
            raise ValueError("fees must be finite and non-negative")
        close_cash_flow = self._cash_value(position.legs, prices)
        record = next(t for t in self.trade_history
                      if t["key"] == position_id and t["closed_at"] is None)
        net_pnl = position.entry_cash_flow + close_cash_flow - position.entry_fees - fees
        self._cash += close_cash_flow - fees
        del self._holdings[position_id]
        record.update(closed_at=timestamp, exit_fees=fees, close_reason=close_reason,
                      exit_prices=tuple(float(prices[leg.instrument]) for leg in position.legs),
                      total_fees=position.entry_fees + fees,
                      structure_pnl=close_cash_flow, exit_pnl=net_pnl,
                      is_winner=net_pnl > 0)

        log.info(
            "Closed position %s at %s: reason=%s, net P&L=$%.2f, result=%s",
            position_id,
            timestamp,
            close_reason,
            net_pnl,
            "win" if net_pnl > 0 else "loss" if net_pnl < 0 else "breakeven",
        )


    def close_position_legs(
        self,
        position_id: str,
        instruments: list[Instrument],
        prices: dict[Instrument, float],
        fees: float,
        timestamp: datetime,
        remaining_max_risk: float,
        close_reason: str = "trade",
    ) -> None:
        """Close selected legs while retaining the rest of the position."""
        position = self._holdings[position_id]
        selected = set(instruments)
        position_instruments = {leg.instrument for leg in position.legs}

        if not selected or len(selected) != len(instruments):
            raise ValueError("Select one or more distinct instruments")
        if not selected < position_instruments:
            raise ValueError("Selected instruments must be a proper subset of the position")
        if not isfinite(fees) or fees < 0:
            raise ValueError("fees must be finite and non-negative")
        if not isfinite(remaining_max_risk) or remaining_max_risk < 0:
            raise ValueError("remaining_max_risk must be finite and non-negative")

        closed_legs = tuple(leg for leg in position.legs if leg.instrument in selected)
        remaining_legs = tuple(leg for leg in position.legs if leg.instrument not in selected)
        close_cash_flow = self._cash_value(closed_legs, prices)

        entry_prices = dict(zip(
            (leg.instrument for leg in position.legs),
            position.entry_prices,
        ))

        closed_entry_cash_flow = -self._cash_value(closed_legs, entry_prices)
        remaining_entry_cash_flow = -self._cash_value(remaining_legs, entry_prices)

        total_contracts = sum(abs(leg.quantity) for leg in position.legs)
        closed_contracts = sum(abs(leg.quantity) for leg in closed_legs)
        closed_entry_fees = position.entry_fees * closed_contracts / total_contracts
        remaining_entry_fees = position.entry_fees - closed_entry_fees

        closed_pnl = closed_entry_cash_flow + close_cash_flow - closed_entry_fees - fees

        record = next(
            trade for trade in self.trade_history
            if trade["key"] == position_id and trade["closed_at"] is None
        )

        remaining_position = Position(
            id=position_id,
            legs=remaining_legs,
            opened_at=position.opened_at,
            entry_prices=tuple(entry_prices[leg.instrument] for leg in remaining_legs),
            entry_cash_flow=remaining_entry_cash_flow,
            entry_fees=remaining_entry_fees,
            max_risk=remaining_max_risk,
        )

        closed_record = {
            "key": uuid4().hex,
            "opened_at": position.opened_at,
            "closed_at": timestamp,
            "legs": closed_legs,
            "entry_prices": tuple(entry_prices[leg.instrument] for leg in closed_legs),
            "exit_prices": tuple(float(prices[leg.instrument]) for leg in closed_legs),
            "premium": closed_entry_cash_flow,
            "entry_fees": closed_entry_fees,
            "exit_fees": fees,
            "total_fees": closed_entry_fees + fees,
            "max_risk": position.max_risk,
            "structure_pnl": close_cash_flow,
            "exit_pnl": closed_pnl,
            "is_winner": closed_pnl > 0,
            "close_reason": close_reason,
        }

        self._cash += close_cash_flow - fees
        self._holdings[position_id] = remaining_position
        record.update(
            legs=remaining_legs,
            entry_prices=remaining_position.entry_prices,
            premium=remaining_entry_cash_flow,
            entry_fees=remaining_entry_fees,
            max_risk=remaining_max_risk,
        )
        self.trade_history.append(closed_record)


    def mark_positions(self, price_provider, data_slice, timestamp: datetime) -> None:
        """Replace all marks from the injected provider for this step.

        A provider returns a finite non-negative price or None for each instrument.
        Missing marks are never carried forward implicitly.
        """
        instruments = {leg.instrument for p in self._holdings.values() for leg in p.legs}
        marks = {}
        for instrument in instruments:
            price = None if price_provider is None else price_provider(instrument, data_slice, timestamp)
            if price is not None:
                if not isfinite(price) or price < 0:
                    raise ValueError(f"Invalid mark for {instrument}: {price}")
                price = float(price)
            marks[instrument] = price
        self._marks = marks

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------

    def enter_position(
        self,
        key: str,
        premium: float,
        fees: float,
        max_risk: float,
        timestamp: datetime,
    ) -> None:
        """Open a position.

        Args:
            key: Unique identifier for this position (e.g. ``'condor_2026-01-15'``).
            premium: Credit received (positive) or debit paid (negative), in dollars.
            fees: Entry-side broker fees in dollars (non-negative).
            max_risk: Maximum possible loss in dollars (e.g. spread_width * 100).
            date: Trade date.

        Raises:
            ValueError: If ``key`` is already open.
            ValueError: If ``free_buying_power < max_risk``.
        """
        if key in self._positions:
            raise ValueError(f"Position '{key}' is already open -- cannot enter twice")
        if fees < 0:
            raise ValueError(f"fees must be non-negative, got {fees}")
        if max_risk < 0:
            raise ValueError(f"max_risk must be non-negative, got {max_risk}")
        if self.free_buying_power < max_risk:
            raise ValueError(
                f"Insufficient buying power for '{key}': "
                f"need ${max_risk:,.2f}, have ${self.free_buying_power:,.2f}"
            )

        self._cash += premium
        self._cash -= fees
        self._positions[key] = {
            "premium": premium,
            "entry_fees": fees,
            "max_risk": max_risk,
            "opened_at": timestamp,
        }
        self.trade_history.append({
            "key": key,
            "opened_at": timestamp,
            "closed_at": None,
            "premium": premium,
            "entry_fees": fees,
            "exit_fees": None,
            "total_fees": None,
            "max_risk": max_risk,
            "structure_pnl": None,
            "exit_pnl": None,
            "is_winner": None,
        })

    def exit_position(
        self,
        key: str,
        structure_pnl: float,
        fees: float,
        timestamp: datetime,
    ) -> None:
        """Close an open position.

        Args:
            key: Position identifier matching a prior ``enter_position`` call.
            structure_pnl: Spread P&L before fees (e.g. credit * 100 or -(assignment * 100)).
            fees: Exit-side broker fees in dollars (0 if expiring worthless).
            date: Trade date.

        Raises:
            KeyError: If ``key`` is not currently open.
            ValueError: If ``fees`` is negative.
        """
        if key not in self._positions:
            raise KeyError(f"Cannot exit '{key}' -- position not found in open positions")
        if fees < 0:
            raise ValueError(f"fees must be non-negative, got {fees}")

        pos = self._positions.pop(key)
        self._cash += structure_pnl
        self._cash -= fees

        entry_fees = pos["entry_fees"]
        total_fees = entry_fees + fees
        # structure_pnl is the cash delta at close (e.g. assignment losses only for credit spreads).
        # The premium was already added to cash at enter_position, so full net P&L includes it.
        net_pnl = pos["premium"] + structure_pnl - total_fees

        # Update the matching open record in trade_history
        for record in reversed(self.trade_history):
            if record["key"] == key and record["closed_at"] is None:
                record["closed_at"] = timestamp
                record["exit_fees"] = fees
                record["total_fees"] = total_fees
                record["structure_pnl"] = structure_pnl
                record["exit_pnl"] = net_pnl
                record["is_winner"] = net_pnl > 0
                break
        else:
            raise RuntimeError(
                f"trade_history has no open record for '{key}' -- this is a bug"
            )

    def record_equity(self, timestamp: datetime) -> None:
        """Snapshot current equity at this bar's timestamp."""
        self.equity_history.append((timestamp, self.current_equity))
