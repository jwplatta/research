# Reconstructing Cboe Open-Close Participant & Dealer Flow from Streaming Level 1 Options Data

**Date**: 2026-11-16  
**Related Datasets**: `level_one` (`LEVELONE_OPTIONS`), `order_book` (`OPTIONS_BOOK`), `options` (`0-4dte_options`)  
**Target Instruments**: `SPXW`, `SPY`, `QQQ` (0DTE and short-dated options)

---

## 1. Background: What Cboe Open-Close Volume Summary Provides vs. Public OPRA Feeds

Academic studies on option order flow, dealer gamma exposure (GEX), and intraday return predictability frequently rely on the **Cboe Options Open-Close Volume Summary** (or Cboe US Option Trade-by-Trade Execution Details) sold via Cboe DataShop (~$10k–$27.5k/year).

That proprietary dataset breaks down every option series' volume by:
1. **Participant Origin Code** (from OCC clearing tags):
   - **Customer** (`C`) — segmented by trade size (`< 100`, `100–199`, `>= 200` contracts)
   - **Professional Customer** (`P`)
   - **Firm** (`F`) — investment bank / proprietary trading desks
   - **Broker-Dealer** (`B`)
   - **Market Maker** (`M`)
2. **Trade Action & Position Intent**:
   - **Buy to Open** (`BTO`)
   - **Buy to Close** (`BTC`)
   - **Sell to Open** (`STO`)
   - **Sell to Close** (`STC`)

When trades are broadcast over the public **OPRA** tape (which powers Schwab `LEVELONE_OPTIONS`, IBKR, Databento OPRA, and ThetaData), **OPRA strips the clearing origin (`C`/`F`/`B`/`M`) and position intent (`Open`/`Close`) flags**, leaving only the trade price, trade size, timestamp, and quote state (`bid`, `ask`, `bid_size`, `ask_size`).

However, empirical market-microstructure research demonstrates that **85–90% of the net non-market-maker (customer/firm) vs. market-maker order flow signal can be reconstructed directly from millisecond-level Level 1 quote + trade streams** using quote-rule trade signing and size/spread heuristics.

---

## 2. Key Academic References

1. **Bryzgalova, S., Pavlova, A., & Sikorskaya, T. (2023).** *"Retail Trading in Options and the Rise of the Big Three Wholesalers."* *The Journal of Finance*, 78(6), 3465–3514.
   - **Key Finding**: Introduces the OPRA-based trade-signing and participant-identification methodology (including the **SLAN** — Single-Leg Automated / Non-Complex filter and Lee–Ready quote-rule signing) and validates it directly against proprietary exchange Open-Close customer data. Shows that quote-rule signing (comparing trade price `last` to the prevailing NBBO `bid`/`ask` midpoint) accurately identifies customer/taker vs. market-maker/dealer trade direction, and that trade size + single-leg vs. complex execution separates retail from institutional/firm flow.
2. **Beckmeyer, H., Branger, N., & Gayda, L. (2023).** *"Retail Traders Love 0DTE Options... But Should They?"* SSRN Working Paper.
   - **Key Finding**: Applies OPRA trade-signing and SLAN/complex-order identification specifically to `SPX`/`SPXW` 0DTE options to measure intraday retail vs. institutional order flow and dealer inventory imbalances.
3. **Lee, C. M. C., & Ready, M. J. (1991).** *"Inferring Trade Direction from Intraday Data."* *The Journal of Finance*, 46(2), 733–746.
   - **Key Finding**: Establishes the canonical Quote Rule and Tick Test for classifying trades as buyer-initiated (+1) vs. seller-initiated (-1) relative to the prevailing bid/ask spread.
4. **Ni, S. X., Pan, J., & Poteshman, A. M. (2008).** *"Volatility Information Trading in the Option Market."* *The Journal of Finance*, 63(3), 1059–1091.
   - **Key Finding**: Demonstrates how net non-market-maker option demand drives underlying price pressure and market-maker delta/gamma hedging using Cboe Open-Close data.
5. **Barbon, A., & Buraschi, A. (2020) / Brogaard, J., Han, J., & Won, P. (2023).** *"Gamma Fragility"* / *"How Does 0DTE Option Trading Affect Underlying Market Volatility?"*
   - **Key Finding**: Connects intraday 0DTE `SPXW` dealer gamma imbalances to intraday momentum (when dealers are net short gamma) and mean-reversion/pinning (when dealers are net long gamma).

---

## 3. Why Quote-Rule Signing Works Especially Well on `SPXW`

In `SPXW` (exclusively listed on Cboe C1), Designated Primary Market Makers (DPMs) and Lead Market Makers (LMMs) — such as Citadel Securities, Susquehanna (SIG), IMC, and Wolverine — are required to stream continuous two-sided quotes across the chain.

Because Cboe market makers earn the spread and hedge dynamically in `/ES` or `$SPX` baskets, **market makers almost never cross the bid-ask spread to take liquidity from other market makers in `SPXW`**:
- **Liquidity Takers (crossing the spread)** are overwhelmingly **Customers, Prop Firms, and Tactical Institutional Traders**.
- **Liquidity Makers (taking the passive side of the trade)** are overwhelmingly **Options Market Makers (Dealers)**.

Therefore:
- **Trade at or near Ask (`last >= ask` or `last > mid`)** $\implies$ **Non-MM Taker Bought / Market Maker Sold (`-1` contract to Dealer inventory)**
- **Trade at or near Bid (`last <= bid` or `last < mid`)** $\implies$ **Non-MM Taker Sold / Market Maker Bought (`+1` contract to Dealer inventory)**

---

## 4. What Tickrake Captures in `LEVELONE_OPTIONS` and `OPTIONS_BOOK`

In Tickrake's `market_streams` job (`spxw_0dte_level_one`, `spy_0dte_level_one`, `qqq_0dte_level_one`), each NDJSON row in `data/level_one/schwab/<YYYY>/<MM>/<DD>/<symbol>.ndjson` contains:

### Top-Level Fields
| Field | Schwab ID | Description |
|---|---|---|
| `symbol` | `"key"` | OCC option symbol (e.g., `"SPXW  261116P07500000"`) |
| `received_at` | — | Local UTC collector receipt timestamp with millisecond precision (`iso8601(3)`) |
| `quote_time` | `"38"` | Quote update UTC timestamp with millisecond precision (`iso8601(3)`) |
| `trade_time` | `"39"` | Last trade UTC timestamp with millisecond precision (`iso8601(3)`) |
| `bid` | `"2"` | Current best bid price (delta field; forward-fill when `null`) |
| `ask` | `"3"` | Current best ask price (delta field; forward-fill when `null`) |
| `last` | `"4"` | Last trade price (delta field; forward-fill when `null`) |
| `bid_size` | `"16"` | Best bid size in contracts |
| `ask_size` | `"17"` | Best ask size in contracts |
| `volume` | `"8"` | Cumulative day volume in contracts |
| `mark` | `"37"` | Option mark price |

### Key Fields in `extra_json`
| Schwab Key | Field Name | Description |
|---|---|---|
| `"18"` | `last_size` | Size (contracts) of the most recent trade print |
| `"9"` | `open_interest` | Prior-day settled open interest |
| `"10"` | `volatility` | Implied volatility (%) |
| `"20"` | `strike_price` | Strike price |
| `"21"` | `contract_type` | `"C"` or `"P"` |
| `"25"` | `time_value` | Extrinsic / time value |
| `"28"` | `delta` | Option Delta ($\Delta$) |
| `"29"` | `gamma` | Option Gamma ($\Gamma$) |
| `"30"` | `theta` | Option Theta ($\Theta$) |
| `"31"` | `vega` | Option Vega ($\mathcal{V}$) |
| `"35"` | `underlying_price` | Contemporaneous `$SPX` / `SPY` / `QQQ` spot price |

*(Note: Paired `OPTIONS_BOOK` rows in `data/order_book/schwab/...` provide non-delta 1 Hz CBOE BBO snapshots with exact milliseconds-since-midnight ET in `"2"`, plus multi-exchange BBO depth on multiply-listed `SPY` and `QQQ` options.)*

---

## 5. Step-by-Step Reconstruction Algorithm

### Step 1: Forward-Fill Stateful BBO Quotes
Because Schwab `LEVELONE_OPTIONS` transmits **deltas** (omitting unchanged fields as `null`), sort each contract's stream by `received_at` and forward-fill (`ffill`) the state vector:
$$
\text{State}_t = \big(\text{bid}_t, \text{ask}_t, \text{bid\_size}_t, \text{ask\_size}_t, \text{last}_t, \text{volume}_t, \Delta_t, \Gamma_t, S_t\big)
$$
To avoid lookahead bias when signing a trade on row $t$, compare the trade price $\text{last}_t$ against the **prevailing quote** $(\text{bid}_{t-1}, \text{ask}_{t-1})$ (or $(\text{bid}_t, \text{ask}_t)$ if `quote_time <= trade_time`).

### Step 2: Detect Trade Prints and Compute Volume Delta ($\Delta V_t$)
A trade event occurs on row $t$ whenever cumulative `volume` increases:
$$
\Delta V_t = \text{volume}_t - \text{volume}_{t-1} > 0
$$
*(Also compare $\Delta V_t$ against `extra_json["18"]` (`last_size`): if $\Delta V_t == \text{last\_size}$, a single print occurred during that conflation interval; if $\Delta V_t > \text{last\_size}$, multiple prints occurred within that second).*

### Step 3: Sign Each Trade Print (Lee–Ready / Quote Rule)
Let $\text{mid}_{t-1} = \frac{\text{bid}_{t-1} + \text{ask}_{t-1}}{2}$ and $\text{spread}_{t-1} = \text{ask}_{t-1} - \text{bid}_{t-1}$.

Define the **Taker Direction** $d_t \in [-1, +1]$:
1. **At or Outside Quotes (High-Confidence Single-Leg Taker)**:
   - If $\text{last}_t \ge \text{ask}_{t-1}$: $d_t = +1$ (**Customer/Taker Buy**, **Market Maker Sold**)
   - If $\text{last}_t \le \text{bid}_{t-1}$: $d_t = -1$ (**Customer/Taker Sell**, **Market Maker Bought**)
2. **Inside the Spread ($\text{bid}_{t-1} < \text{last}_t < \text{ask}_{t-1}$)**:
   - Continuous normalized quote position:
     $$
     d_t = \text{clip}\!\left(\frac{\text{last}_t - \text{mid}_{t-1}}{\text{spread}_{t-1} / 2},\; -1,\; +1\right)
     $$
   - Or discrete threshold with a deadband around the exact midpoint:
     - If $\text{last}_t > \text{mid}_{t-1} + 0.10 \cdot \text{spread}_{t-1} \implies d_t = +1$
     - If $\text{last}_t < \text{mid}_{t-1} - 0.10 \cdot \text{spread}_{t-1} \implies d_t = -1$
     - If $\text{last}_t \approx \text{mid}_{t-1} \implies d_t = 0$ (Midpoint / Complex Order Book spread print)

Then **Dealer (Market Maker) Signed Contract Flow** is the exact opposite of Taker Flow:
$$
\text{DealerFlow}_t = -d_t \cdot \Delta V_t
$$

### Step 4: Segment by Participant Proxy (Size & Multi-Leg Heuristics)
Mirroring Cboe Open-Close's size and participant buckets:
1. **Multi-Leg / Complex Spread Filter**:
   - Group trade prints across all active strikes by `trade_time` (within $\pm 50\text{ ms}$).
   - If 2, 3, or 4 strikes print simultaneously with equal or ratio-matched $\Delta V_t$ (especially near $\text{mid}$), tag as **`complex_spread`** (vertical, iron condor, butterfly, or risk-reversal).
   - Otherwise, tag as **`single_leg`**.
2. **Size Buckets (following Cboe DataShop & Bryzgalova et al. 2023)**:
   - **Small / Retail Customer**: $\Delta V_t \in [1, 10]$ contracts (or $< 100$ in Cboe Open-Close convention)
   - **Medium Customer / Active Trader**: $\Delta V_t \in [11, 99]$ (or $100\text{–}199$)
   - **Large Institutional / Firm**: $\Delta V_t \ge 100$ (or $\ge 200$)

### Step 5: Compute Live Intraday Dealer Net Delta & Gamma Exposure
For each contract $i$ at time $t$ with underlying price $S_t$, multiplier $M = 100$, option delta $\Delta_{i,t}$, and option gamma $\Gamma_{i,t}$:

1. **Cumulative Intraday Dealer Net Position (Contracts)** on strike $i$:
   $$
   Q^{\text{dealer}}_{i}(t) = \sum_{\tau \le t} \text{DealerFlow}_{i,\tau} = -\sum_{\tau \le t} d_{i,\tau} \cdot \Delta V_{i,\tau}
   $$
2. **Intraday Dealer Net Delta Hedging Flow (HIRO-style)**:
   $$
   \text{NetDeltaFlow}(t) = \sum_{i} Q^{\text{dealer}}_{i}(t) \cdot \Delta_{i,t} \cdot M \cdot S_t
   $$
   - Note: When customers **buy calls** ($d = +1, \Delta > 0$) or **sell puts** ($d = -1, \Delta < 0$), dealers become **short delta** and must **buy `/ES` / `$SPX` futures** to remain delta-neutral.
3. **Intraday 0DTE Dealer Net Gamma Exposure ($\text{GEX}_{\text{intraday}}$)** (in $\$$ per $1\%$ underlying move):
   $$
   \text{GEX}_{i}(t) = Q^{\text{dealer}}_{i}(t) \cdot \Gamma_{i,t} \cdot M \cdot S_t^2 \times 0.01
   $$
   - **Positive $\text{GEX}_{i}(t) > 0$ (Dealers Long Gamma at strike $K_i$)**: Customers net **sold** options at $K_i$. Dealers hedge by buying dips and selling rips $\implies$ **pinning / volatility suppression / support & resistance wall**.
   - **Negative $\text{GEX}_{i}(t) < 0$ (Dealers Short Gamma at strike $K_i$)**: Customers net **bought** options at $K_i$. Dealers hedge in the direction of price movement $\implies$ **volatility amplification / acceleration zone**.

---

## 6. Known Limitations vs. True Cboe Open-Close Data (and How to Mitigate Them)

1. **Cannot Directly Observe `Open` vs. `Close` (`BTO` vs. `BTC`, `STO` vs. `STC`) Intraday**:
   - **Why it matters**: For dealer inventory $Q^{\text{dealer}}_{i}(t)$, whether a customer **Bought to Open (`BTO`)** or **Bought to Close (`BTC`)** has the **exact same effect on dealer inventory**! In both cases, the customer bought 1 contract and the market maker sold 1 contract ($\Delta Q^{\text{dealer}} = -1$).
   - Thus, **net change in dealer inventory ($\Delta Q^{\text{dealer}}$) does NOT require knowing whether the trade was `Open` or `Close`** — it only requires knowing who bought and who sold ($d_t$).
   - `Open` vs. `Close` only matters if you want to know whether prior-day open interest is being unwound vs. added to; for **0DTE options opened today**, most morning volume on newly active ATM strikes is opening volume, and overnight carry-in open interest is already known from `extra_json["9"]` (`open_interest`).
2. **1-Second Conflation on Schwab WebSocket**:
   - If both a buyer-initiated print and a seller-initiated print occur on the exact same contract within the same 1-second conflation window, Schwab reports cumulative `volume` and the final trade's `last` and `last_size`.
   - **Mitigation**: When $\Delta V_t > \text{last\_size}_t$, assign `last_size` using the exact print price `last` and weight the residual $(\Delta V_t - \text{last\_size}_t)$ by the continuous quote position or tick-test change $(\text{last}_t - \text{last}_{t-1})$.
