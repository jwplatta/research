"""Compose generated option marks with another instrument price provider."""


class ChainMarkProvider:
    def __init__(self, option_dataset, symbol="SPXW", fallback=None):
        self.option_dataset = option_dataset
        self.symbol = symbol
        self.fallback = fallback

    def __call__(self, instrument, data_slice, timestamp):
        if instrument.kind != "option" or instrument.symbol != self.symbol:
            return (
                None if self.fallback is None else self.fallback(instrument, data_slice, timestamp)
            )
        chain = data_slice[self.option_dataset]
        rows = chain[
            (chain.expiration_date == instrument.expiration)
            & (chain.strike == instrument.strike)
            & (chain.contract_type == instrument.option_type)
        ]
        if len(rows) != 1:
            raise ValueError(f"Expected one generated mark for {instrument}; found {len(rows)}")
        return float(rows.iloc[0]["mark"])
