#!/user/bin/env bash

set -u

start_date=2015-01-01
end_date=2026-12-22

symbols=(
  'IWM'
  'QQQ'
  'SPY'
  'GLD'
  'SLV'
  'AAPL'
  'TSLA'
  'META'
  'MSFT'
  'NVDA'
  'GOOGL'
  'GOOG'
  'AMZN'
  'SOXX'
  'DIA'
  'RSP'
  'IBB'
  'TLT'
  'AVGO'
  'AMD'
)

for symbol in "${symbols[@]}"; do
  echo "Fetching forward atm iv for $symbol from $start_date to $end_date"

  if ! tractatus fetch iv \
    --symbol "$symbol" \
    --freq daily \
    --start-date "$start_date" \
    --end-date "$end_date" \
    --verbose; then
    echo "!!!Fetch command failed for $symbol" >&2
  fi
done