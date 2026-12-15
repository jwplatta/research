"""Instrument identities and grouped positions for backtest accounting."""

from dataclasses import dataclass
from datetime import date, datetime


@dataclass(frozen=True)
class Instrument:
    symbol: str
    kind: str = "equity"
    expiration: date | None = None
    strike: float | None = None
    option_type: str | None = None
    multiplier: float = 1.0
    settlement: str | None = None

    def __post_init__(self):
        import math

        if not self.symbol or self.kind not in ("equity", "option"):
            raise ValueError("Instrument requires a symbol and a valid kind")
        if not math.isfinite(self.multiplier) or self.multiplier <= 0:
            raise ValueError("multiplier must be positive and finite")
        if self.kind == "option":
            if (self.expiration is None or self.strike is None
                    or not math.isfinite(self.strike) or self.strike <= 0
                    or self.option_type not in ("CALL", "PUT")):
                raise ValueError("Option requires expiration, strike, and CALL or PUT")
            if self.settlement not in (None, "cash", "physical"):
                raise ValueError("Invalid option settlement type")
        elif any(value is not None for value in (self.expiration, self.strike, self.option_type, self.settlement)):
            raise ValueError("Equity must not have option fields")


@dataclass(frozen=True)
class Leg:
    instrument: Instrument
    quantity: int

    def __post_init__(self):
        if isinstance(self.quantity, bool) or not isinstance(self.quantity, int) or self.quantity == 0:
            raise ValueError("Leg quantity must be a nonzero integer")


@dataclass(frozen=True)
class Position:
    id: str
    legs: tuple[Leg, ...]
    opened_at: datetime
    entry_prices: tuple[float, ...]
    entry_cash_flow: float
    entry_fees: float
    max_risk: float
