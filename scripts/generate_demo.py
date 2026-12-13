"""Воспроизводимые синтетические данные с тремя заданными эпизодами."""

import csv
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

destination = Path(__file__).resolve().parents[1] / "data" / "demo-sensors.csv"
stations = ["Лесной участок", "Речной берег", "Городская окраина"]
with destination.open("w", encoding="utf-8", newline="") as output:
    writer = csv.writer(output)
    writer.writerow(["timestamp", "station", "pm25", "water_ph", "temperature"])
    for day in range(30):
        for site, station in enumerate(stations):
            timestamp = datetime(2026, 9, 1, 9, tzinfo=timezone.utc) + timedelta(
                days=day
            )
            pulse = 35 if site == 2 and 22 <= day <= 25 else 0
            pm25 = 10 + site * 5 + math.sin(day * 0.8 + site) * 2 + pulse
            ph = (
                7.2
                + math.cos(day * 0.5 + site) * 0.12
                + (2 if site == 1 and day == 19 else 0)
            )
            temperature = (
                19
                - day * 0.12
                + math.sin(day * 0.4) * 3
                + (15 if site == 0 and day == 24 else 0)
            )
            writer.writerow(
                [
                    timestamp.isoformat().replace("+00:00", "Z"),
                    station,
                    f"{pm25:.2f}",
                    f"{ph:.2f}",
                    f"{temperature:.2f}",
                ]
            )
print("Создано 90 синтетических измерений.")
