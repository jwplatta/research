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