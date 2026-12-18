"""Generate modeled chains from completed European option trade bars."""

import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .cache import CurveCache
from .constraints import CurveProjectionError, assert_no_arbitrage
from .fitting import fit_curve
from .pricing import implied_vol, implied_vol_array, price_greeks, price_greeks_array
from .quotes import  estimate_quotes, estimate_quotes_array
from backtest.market_calendar import session_close


ET = ZoneInfo("America/New_York")
VERSION = 1


@dataclass(frozen=True)
class ChainConfig:
    option_dataset: str
    underlying_dataset: str
    provider: str
    method: str = "direct_price"
    symbol: str = "SPXW"
    dtes: tuple[int, ...] = (0,)
    width: float = 150.0
    step: float = 5.0
    rate: float = 0.04
    minimum_spread: float = 0.05
    neighbors: int = 5
    cache_path: str | Path = "~/.research/backtest/option_curves.sqlite"
    exercise: str = "european"
    settlement: str = "cash"

    def __post_init__(self):
        if not all((self.option_dataset, self.underlying_dataset, self.provider, self.symbol)):
            raise ValueError(
                "option dataset, underlying dataset, provider, and symbol are required"
            )
        if self.method not in ("direct_price", "iv_curve"):
            raise ValueError(f"Unsupported option-chain fitting method: {self.method!r}")
        if self.exercise != "european" or self.settlement != "cash":
            raise ValueError("Only European, cash-settled options are supported")
        if (
            not math.isfinite(self.width)
            or self.width <= 0
            or not math.isfinite(self.step)
            or self.step <= 0
            or not math.isfinite(self.rate)
        ):
            raise ValueError("width and step must be positive and finite; rate must be finite")
        if not math.isfinite(self.minimum_spread) or self.minimum_spread < 0:
            raise ValueError("minimum_spread must be finite and nonnegative")
        if (
            isinstance(self.neighbors, bool)
            or not isinstance(self.neighbors, int)
            or self.neighbors < 1
        ):
            raise ValueError("neighbors must be a positive integer")
        if not self.dtes or any(
            isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in self.dtes
        ):
            raise ValueError("dtes must contain nonnegative integer calendar days")


class NoUsableForwardError(ValueError):
    """No usable call/put pairs are available to estimate the forward."""


def estimate_forward(frame, spot, years, rate):
    call = frame[frame.contract_type == "CALL"][["strike", "close"]]
    put = frame[frame.contract_type == "PUT"][["strike", "close"]]
    pairs = call.merge(put, on="strike", suffixes=("_call", "_put"), validate="one_to_one")
    pairs = pairs[(pairs.close_call > 0) & (pairs.close_put > 0)].copy()
    pairs["distance"] = (pairs.strike - spot).abs()
    pairs = pairs.sort_values(["distance", "strike"]).head(5)
    forwards = pairs.strike + math.exp(rate * years) * (pairs.close_call - pairs.close_put)
    forwards = forwards[np.isfinite(forwards) & (forwards > 0)]
    if forwards.empty:
        raise NoUsableForwardError(
            "No usable matched call/put pairs for implied forward"
        )

    return float(forwards.median())


class NoOptionBarsError(ValueError):
    """No completed option bars are available for the requested window."""


def completed_option_window(options, timestamp):
    stamps = options["sampled_at"]
    if not isinstance(stamps.dtype, pd.DatetimeTZDtype):
        stamps = pd.to_datetime(stamps)

    if stamps.dt.tz is None:
        raise ValueError("Option sampled_at must be timezone-aware")

    end = pd.Timestamp(timestamp).tz_convert("UTC") - pd.Timedelta(minutes=1)
    if stamps.is_monotonic_increasing:
        start = stamps.searchsorted(end - pd.Timedelta(minutes=10), side="right")
        stop = stamps.searchsorted(end, side="right")
        result = options.iloc[start:stop].copy()
        result["sampled_at"] = stamps.iloc[start:stop].dt.tz_convert("UTC")
    else:
        mask = (stamps <= end) & (stamps > end - pd.Timedelta(minutes=10))
        result = options.loc[mask].copy()
        result["sampled_at"] = stamps.loc[mask].dt.tz_convert("UTC")

    return result


class OptionChainGenerator:
    """An injected, provider-specific adapter with independent persistent cache."""

    def __init__(self, config: ChainConfig, cache=None):
        self.config = config
        self.cache = cache if cache is not None else CurveCache(config.cache_path)

    def transform(self, data_slice, timestamp, portfolio):
        cfg = self.config
        context = f"provider={cfg.provider} method={cfg.method} time={timestamp}"
        try:
            return self._transform(data_slice, timestamp, portfolio)
        except (NoOptionBarsError, NoUsableForwardError, CurveProjectionError):
            raise
        except Exception as exc:
            raise ValueError(f"Option chain generation failed ({context}): {exc}") from exc

    def _transform(self, data_slice, timestamp, portfolio):
        cfg = self.config
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("Decision time must be timezone-aware")
        if cfg.option_dataset not in data_slice or cfg.underlying_dataset not in data_slice:
            raise ValueError(
                f"Required datasets: {cfg.option_dataset!r}, {cfg.underlying_dataset!r}"
            )
        options = data_slice[cfg.option_dataset]
        required = {
            "sampled_at",
            "expiration_date",
            "contract_type",
            "strike",
            "open",
            "high",
            "low",
            "close",
        }
        if not required.issubset(options.columns):
            raise ValueError(
                f"Option data is missing columns: {sorted(required - set(options.columns))}"
            )

        options = completed_option_window(options, timestamp)

        for name in ("strike", "open", "high", "low", "close"):
            options[name] = pd.to_numeric(options[name], errors="coerce")
        options["contract_type"] = options.contract_type.str.upper()
        options["expiration_date"] = pd.to_datetime(options.expiration_date).dt.date
        local_date = timestamp.astimezone(ET).date()
        # Minute timestamps denote bar starts; only completed bars are usable.
        end = pd.Timestamp(timestamp).tz_convert("UTC") - pd.Timedelta(minutes=1)
        candles = data_slice[cfg.underlying_dataset]
        if (
            not isinstance(candles.index, pd.DatetimeIndex)
            or candles.index.tz is None
            or "close" not in candles
        ):
            raise ValueError(
                "Underlying data requires a timezone-aware DatetimeIndex and close column"
            )
        completed = candles[candles.index <= end].sort_index()
        if completed.empty:
            raise ValueError("No completed underlying candle is available")
        spot = float(completed.iloc[-1]["close"])
        if not math.isfinite(spot) or spot <= 0:
            raise ValueError("Underlying close must be positive and finite")
        held = {}
        if portfolio is not None:
            for position in portfolio.open_positions:
                for leg in position.legs:
                    inst = leg.instrument
                    if inst.kind != "option" or inst.symbol != cfg.symbol:
                        continue
                    if inst.settlement != "cash":
                        raise ValueError(
                            f"Unsupported settlement for held option {inst}: expected cash"
                        )
                    held.setdefault(inst.expiration, set()).add(float(inst.strike))
        expirations = {local_date + timedelta(days=d) for d in cfg.dtes} | set(held)
        frames = []
        for expiry in sorted(expirations):
            expiry_time = session_close(expiry).to_pydatetime()

            years = (
                expiry_time.astimezone(timezone.utc) - timestamp.astimezone(timezone.utc)
            ).total_seconds() / (365 * 86400)
            if years <= 0:
                continue
            window = 1 if expiry == local_date else 10
            data = options[
                (options.expiration_date == expiry)
                & (options.sampled_at > end - pd.Timedelta(minutes=window))
            ].copy()
            if data.empty:
                raise NoOptionBarsError(f"No completed option bars for expiry={expiry}, window={window} minutes")

            data = data.sort_values("sampled_at").drop_duplicates(
                ["contract_type", "strike"], keep="last"
            )
            data = data[
                data.contract_type.isin(("CALL", "PUT"))
                & np.isfinite(data.strike)
                & (data.strike > 0)
                & np.isfinite(data.close)
            ]
            try:
                frames.append(
                    self._chain(data, spot, years, expiry, timestamp, sorted(held.get(expiry, ())))
                )
            except (NoUsableForwardError, CurveProjectionError):
                raise
            except Exception as exc:
                raise ValueError(f"expiry={expiry}: {exc}") from exc
        result = dict(data_slice)
        result[cfg.option_dataset] = (
            pd.concat(frames, ignore_index=True)
            if frames
            else pd.DataFrame(
                columns=[
                    "sampled_at",
                    "expiration_date",
                    "contract_type",
                    "strike",
                    "mark",
                    "bid",
                    "ask",
                    "iv",
                    "delta",
                ]
            )
        )
        return result

    def _chain(self, data, spot, years, expiry, timestamp, held):
        cfg = self.config
        forward = estimate_forward(data, spot, years, cfg.rate)
        dividend = cfg.rate - math.log(forward / spot) / years
        data = data.copy()
        observed_iv = np.full(len(data), np.nan)

        for side in ("CALL", "PUT"):
            mask = data["contract_type"].eq(side).to_numpy()
            observed_iv[mask] = implied_vol_array(
                data.loc[mask, "close"].to_numpy(),
                spot,
                data.loc[mask, "strike"].to_numpy(),
                years,
                cfg.rate,
                dividend,
                side,
            )

        data["observed_iv"] = observed_iv
        observed_delta = np.full(len(data), np.nan)
        for side in ("CALL", "PUT"):
            mask = (
                data["contract_type"].eq(side).to_numpy()
                & np.isfinite(observed_iv)
            )
            observed_delta[mask] = price_greeks_array(
                spot,
                data.loc[mask, "strike"].to_numpy(),
                years,
                cfg.rate,
                dividend,
                observed_iv[mask],
                side,
            )[1]

        data["observed_delta"] = observed_delta
        valid = data[np.isfinite(data.observed_iv)].copy()
        for side in ("CALL", "PUT"):
            if valid[valid.contract_type == side].empty:
                raise ValueError(f"No usable {side} observations for fitting and quotes")
        low = min([max(cfg.step, spot - cfg.width), *held])
        high = max([spot + cfg.width, *held])
        grid = np.arange(math.ceil(low / cfg.step) * cfg.step, high + 1e-9, cfg.step)
        strikes = np.unique(np.r_[grid, held, data.loc[data.strike.between(low, high), "strike"]])
        if len(strikes) < 4:
            raise ValueError("At least four strike nodes are required")
        fingerprint = (
            data[["sampled_at", "contract_type", "strike", "close"]]
            .sort_values(["contract_type", "strike", "sampled_at"])
            .to_json(date_format="iso", orient="records", double_precision=15)
        )
        inputs = {
            "version": VERSION,
            "provider": cfg.provider,
            "symbol": cfg.symbol,
            "method": cfg.method,
            "expiry": expiry.isoformat(),
            "decision": timestamp.isoformat(),
            "spot": spot,
            "rate": cfg.rate,
            "dividend": dividend,
            "years": years,
            "width": cfg.width,
            "step": cfg.step,
            "strikes": strikes.tolist(),
            "data": hashlib.sha256(fingerprint.encode()).hexdigest(),
        }
        key = CurveCache.key(inputs)
        cached = self.cache.get(key)
        if cached is None:
            calls = fit_curve(valid, strikes, spot, years, cfg.rate, dividend, cfg.method)
            self.cache.put(key, strikes, calls)
        else:
            if not np.array_equal(strikes, np.asarray(cached["strikes"])):
                raise ValueError("Cached strike nodes do not match requested strike grid")
            calls = np.asarray(cached["calls"], dtype=float)
        puts = calls - spot * math.exp(-dividend * years) + strikes * math.exp(-cfg.rate * years)
        assert_no_arbitrage(strikes, calls, puts, spot, years, cfg.rate, dividend)
        rows = []
        raw = {(r.contract_type, float(r.strike)): r for r in data.itertuples()}

        # NOTE: batch IV
        modeled_iv = np.full(len(strikes), np.nan)
        for side, mask, prices in (
            ("PUT", strikes < spot, puts),
            ("CALL", strikes >= spot, calls),
        ):
            modeled_iv[mask] = implied_vol_array(
                prices[mask],
                spot,
                strikes[mask],
                years,
                cfg.rate,
                dividend,
                side,
            )

        # NOTE: batch modeled greeks
        modeled_greeks = {}
        for side in ("CALL", "PUT"):
            values = np.full((len(strikes), 5), np.nan)
            mask = np.isfinite(modeled_iv)

            values[mask] = np.column_stack(
                price_greeks_array(
                    spot,
                    strikes[mask],
                    years,
                    cfg.rate,
                    dividend,
                    modeled_iv[mask],
                    side,
                )[1:]
            )
            modeled_greeks[side] = values

        modeled_quotes = {}
        for side, prices in (("CALL", calls), ("PUT", puts)):
            modeled_quotes[side] = estimate_quotes_array(
                strikes,
                side,
                np.maximum(0.0, prices),
                valid,
                cfg.neighbors,
                cfg.minimum_spread,
            )

        for i, strike in enumerate(strikes):
            iv = modeled_iv[i]

            if strike in held and not math.isfinite(iv):
                raise ValueError(f"Cannot calculate IV/Greeks for held strike {strike}")
            for side, price in (("CALL", calls[i]), ("PUT", puts[i])):
                price = max(0.0, float(price))
                greeks = modeled_greeks[side][i]
                bids, asks = modeled_quotes[side]
                bid, ask = bids[i], asks[i]
                obs = raw.get((side, float(strike)))
                row = dict(
                    sampled_at=timestamp,
                    expiration_date=expiry,
                    contract_type=side,
                    strike=float(strike),
                    symbol=cfg.symbol,
                    mark=price,
                    model_price=price,
                    bid=bid,
                    ask=ask,
                    iv=iv,
                    delta=greeks[0],
                    gamma=greeks[1],
                    vega=greeks[2],
                    theta=greeks[3],
                    rho=greeks[4],
                    underlying_price=spot,
                    implied_forward=forward,
                    quote_source="modeled_ohlc_range",
                    model_region=(
                        "interpolated"
                        if valid.strike.min() <= strike <= valid.strike.max()
                        else "extrapolated"
                    ),
                    observation_status=(
                        "absent"
                        if obs is None
                        else ("accepted" if math.isfinite(obs.observed_iv) else "rejected")
                    ),
                )
                for field in (
                    "open",
                    "high",
                    "low",
                    "close",
                    "sampled_at",
                    "total_volume",
                    "transactions",
                ):
                    row["observed_" + field] = (
                        getattr(obs, field, None) if obs is not None else None
                    )
                rows.append(row)
        return pd.DataFrame(rows)
