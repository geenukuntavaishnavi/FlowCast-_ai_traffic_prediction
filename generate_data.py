"""Create a clearly labelled demo traffic dataset for development and testing."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
OUT = DATA_DIR / "traffic_data.csv"

def main(n_rows=6000, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_rows, freq="h")
    hour = dates.hour.to_numpy()
    day_of_week = dates.dayofweek.to_numpy()
    month = dates.month.to_numpy()
    is_weekend = (day_of_week >= 5).astype(int)
    is_holiday = (rng.random(n_rows) < 0.035).astype(int)
    temperature = rng.normal(27, 5, n_rows).clip(12, 42)
    rain_mm = rng.gamma(1.2, 1.4, n_rows)
    rain_mm[rng.random(n_rows) < 0.72] = 0

    morning_peak = 420 * np.exp(-0.5 * ((hour - 8) / 2.0) ** 2)
    evening_peak = 560 * np.exp(-0.5 * ((hour - 18) / 2.5) ** 2)
    daytime = 180 + 100 * np.sin((hour - 6) * np.pi / 12).clip(0, None)
    weekly_factor = np.where(is_weekend == 1, 0.72, 1.0)
    holiday_factor = np.where(is_holiday == 1, 0.65, 1.0)
    weather_factor = np.maximum(0.55, 1 - rain_mm * 0.025)
    noise = rng.normal(0, 55, n_rows)

    traffic_volume = (daytime + morning_peak + evening_peak) * weekly_factor * holiday_factor * weather_factor + noise
    traffic_volume = np.clip(traffic_volume, 40, 1600).round().astype(int)

    df = pd.DataFrame({
        "timestamp": dates,
        "hour": hour,
        "day_of_week": day_of_week,
        "month": month,
        "is_weekend": is_weekend,
        "is_holiday": is_holiday,
        "temperature_c": temperature.round(1),
        "rain_mm": rain_mm.round(1),
        "traffic_volume": traffic_volume
    })
    df.to_csv(OUT, index=False)
    print(f"Created {OUT} with {len(df)} demo rows.")
    print("Note: this is synthetic demo data, not real sensor measurements.")

if __name__ == "__main__":
    main()
