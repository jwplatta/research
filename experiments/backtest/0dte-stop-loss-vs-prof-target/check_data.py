from datetime import date
from pathlib import Path

from dotenv import load_dotenv
import os

load_dotenv(Path(__file__).resolve().parents[3] / ".env")
os.environ["MINIO_ENDPOINT"] = os.environ["MINIO_ENDPOINT"].removeprefix("http://")


from src.datasets.candles.dataset import Spx1MinCandles

candles = Spx1MinCandles()
candles.open(date(2024, 6, 3), date(2024, 6, 8))

print(candles.df.groupby(candles.df.index.date).size())
