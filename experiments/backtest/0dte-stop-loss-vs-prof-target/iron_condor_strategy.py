from datetime import time
from backtest import Strategy, Instrument, Leg
from src.datasets.candles.dataset import Spx1MinCandles
from src.datasets.spxw_options_intraday.dataset import SpxwOptionsIntraday

class IronCondorStrategy(Strategy):
    def __init__(self, stop_loss_multiple=None, profit_target=None):
        super().__init__()
        self.name = "0dte_iron_condor"
        self.name = "0dte_iron_condor"
        self.stop_loss_multiple = stop_loss_multiple
        self.profit_target = profit_target
        self.entry_date = None
        self.position_id = None
        self.entry_credit = None
        self.start_portfolio_amt = 100_000.0

        self.datasets = {
            "options": SpxwOptionsIntraday(root="SPXW", provider="massive"),
            "spx_1min": Spx1MinCandles(),
        }


    def is_done_for_day(self, timestamp):
        return (
            self.entry_date == timestamp.date()
            and self.position_id is None
            and not self.portfolio.open_positions
        )


    def hold_until_close(self, timestamp):
        return (
            self.position_id is not None
            and self.stop_loss_multiple is None
            and self.profit_target is None
        )


    def needs_option_chain(self, timestamp):
        return bool(self.portfolio.open_positions) or timestamp.time() >= time(9, 0)


    def _step(self, data_slice, timestamp):
        # NOTE: exit block
        if self.position_id is not None:
            position = next(
                (p for p in self.portfolio.open_positions if p.id == self.position_id),
                None,
            )

            if position is None:
                self.position_id = None
            else:
                prices = self._position_prices(position, data_slice, timestamp)
                close_cost = -sum(
                    leg.quantity * prices[leg.instrument]
                    for leg in position.legs
                )
                stop_hit = (
                    self.stop_loss_multiple is not None
                    and close_cost >= self.entry_credit * self.stop_loss_multiple
                )

                target_hit = (
                    self.profit_target is not None
                    and close_cost <= self.entry_credit * (1 - self.profit_target)
                )
                # self.log.info("Condor close cost: %.2f points", close_cost)

                if stop_hit or target_hit:
                    reason = "stop_loss" if stop_hit else "profit_target"
                    self.execution.close_position(
                        position_id=self.position_id,
                        prices=prices,
                        fees=5.00,
                        timestamp=timestamp,
                        close_reason=reason,
                    )
                    self.position_id = None
                    self.log.info("Closed condor: %s", reason)


        # NOTE: entry window
        if (time(9, 0) <= timestamp.time() < time(9, 30) and self.entry_date != timestamp.date()):
            chain = data_slice["options"]
            self.log.info("Entry step: %s option rows", len(chain))

            puts = chain[chain["contract_type"] == "PUT"].dropna(subset=["delta"])
            calls = chain[chain["contract_type"] == "CALL"].dropna(subset=["delta"])

            if puts.empty or calls.empty:
                self.log.info("No usable put or call deltas at entry")
                return

            short_put = puts.loc[(puts["delta"] + 0.15).abs().idxmin()]
            short_call = calls.loc[(calls["delta"] - 0.15).abs().idxmin()]

            put_wing = chain[
                (chain["contract_type"] == "PUT")
                & (chain["strike"] == short_put["strike"] - 20)
            ]
            call_wing = chain[
                (chain["contract_type"] == "CALL")
                & (chain["strike"] == short_call["strike"] + 20)
            ]

            if put_wing.empty or call_wing.empty:
                self.log.info("A 20-point wing is unavailable; retrying next step")
                return

            long_put = put_wing.iloc[0]
            long_call = call_wing.iloc[0]

            credit = short_put["mark"] + short_call["mark"] - long_put["mark"] - long_call["mark"]

            if credit <= 0:
                self.log.info("Condor has no positive credit; retrying next step")
                return
            else:
                self.log.info(
                    "Credit=%.2f | Call spread  short=%s long=%s | Put spread short=%s long=%s",
                    credit,
                    short_call["strike"],
                    long_call["strike"],
                    short_put["strike"],
                    long_put["strike"],
                )

            short_put_contract = self._option(short_put, timestamp.date())
            long_put_contract = self._option(long_put, timestamp.date())
            short_call_contract = self._option(short_call, timestamp.date())
            long_call_contract = self._option(long_call, timestamp.date())

            legs = [
                Leg(short_put_contract, quantity=-1),
                Leg(long_put_contract, quantity=1),
                Leg(short_call_contract, quantity=-1),
                Leg(long_call_contract, quantity=1),
            ]
            prices = {
                short_put_contract: float(short_put["mark"]),
                long_put_contract: float(long_put["mark"]),
                short_call_contract: float(short_call["mark"]),
                long_call_contract: float(long_call["mark"]),
            }

            self.position_id = self.execution.open_position(
                legs=legs,
                prices=prices,
                fees=5.00,
                # NOTE: we want like a brokerage module to tell
                # the portfolio what the max risk is. Not the strategy
                max_risk=2000.00,
                timestamp=timestamp,
            )
            self.entry_credit = credit
            self.entry_date = timestamp.date()


    def _option(self, row, expiration):
        return Instrument(
            symbol="SPXW",
            kind="option",
            expiration=expiration,
            strike=float(row["strike"]),
            option_type=row["contract_type"],
            multiplier=100,
            settlement="cash",
        )


    def _position_prices(self, position, data_slice, timestamp):
        return {
            leg.instrument: self.price_provider(leg.instrument, data_slice, timestamp)
            for leg in position.legs
        }
