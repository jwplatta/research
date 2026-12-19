class ExecutionSimulator:
    def __init__(self, portfolio):
        self.portfolio = portfolio


    def open_position(self, legs, prices, fees, max_risk, timestamp):
        return self.portfolio.open_position(
            legs=legs,
            prices=prices,
            fees=fees,
            max_risk=max_risk,
            timestamp=timestamp,
        )


    def close_position(self, position_id, prices, fees, timestamp, close_reason="trade"):
        return self.portfolio.close_position(
            position_id=position_id,
            prices=prices,
            fees=fees,
            timestamp=timestamp,
            close_reason=close_reason,
        )


    def close_position_legs(
        self, position_id, instruments, prices, fees, timestamp,
        remaining_max_risk, close_reason="trade",
    ):
        return self.portfolio.close_position_legs(
            position_id=position_id,
            instruments=instruments,
            prices=prices,
            fees=fees,
            timestamp=timestamp,
            remaining_max_risk=remaining_max_risk,
            close_reason=close_reason,
        )