
import requests
import pandas as pd
import json
import time

from pathlib import Path
from config import (
    CITIES,
    START_DATE,
    END_DATE,
    OPEN_METEO_URL,
    NASA_POWER_URL,
    TIMEZONE
)

# Project directories
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)


def collect_open_meteo(city, coordinates):

    print(f"Collecting Open-Meteo data: {city}")

    params = {
        "latitude": coordinates["latitude"],
        "longitude": coordinates["longitude"],
        "start_date": START_DATE,
        "end_date": END_DATE,

        "daily": [
            "temperature_2m_max",
            "temperature_2m_min",
            "temperature_2m_mean",
            "relative_humidity_2m_mean",
            "dew_point_2m_mean",
            "wind_speed_10m_max",
            "precipitation_sum",
            "cloud_cover_mean"
        ],

        "hourly": [
            "temperature_2m",
            "relative_humidity_2m"
        ],

        "timezone": TIMEZONE
    }

    response = requests.get(
        OPEN_METEO_URL,
        params=params,
        timeout=120
    )

    response.raise_for_status()
    data = response.json()

    # Save original API response
    output_file = RAW_DIR / f"{city.lower()}_openmeteo.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    # Daily DataFrame
    daily = pd.DataFrame(data["daily"])

    daily.rename(columns={
        "time": "Date",
        "temperature_2m_max": "Temperature_Max",
        "temperature_2m_min": "Temperature_Min",
        "temperature_2m_mean": "Temperature_Mean",
        "relative_humidity_2m_mean": "Relative_Humidity",
        "dew_point_2m_mean": "Dew_Point",
        "wind_speed_10m_max": "Wind_Speed_Max",
        "precipitation_sum": "Precipitation",
        "cloud_cover_mean": "Cloud_Cover"
    }, inplace=True)

    # Hourly DataFrame
    hourly = pd.DataFrame(data["hourly"])

    hourly.rename(columns={
        "time": "DateTime",
        "temperature_2m": "Temperature",
        "relative_humidity_2m": "Humidity"
    }, inplace=True)

    daily["Date"] = pd.to_datetime(daily["Date"])
    hourly["DateTime"] = pd.to_datetime(hourly["DateTime"])

    daily["City"] = city
    hourly["City"] = city

    daily.to_csv(
        RAW_DIR / f"{city.lower()}_daily.csv",
        index=False
    )

    hourly.to_csv(
        RAW_DIR / f"{city.lower()}_hourly.csv",
        index=False
    )

    return daily, hourly


def collect_nasa_power(city, coordinates):

    print(f"Collecting NASA POWER data: {city}")

    params = {
        "parameters": "ALLSKY_SFC_SW_DWN",
        "community": "RE",
        "longitude": coordinates["longitude"],
        "latitude": coordinates["latitude"],
        "start": START_DATE.replace("-", ""),
        "end": END_DATE.replace("-", ""),
        "format": "JSON"
    }

    response = requests.get(
        NASA_POWER_URL,
        params=params,
        timeout=120
    )

    response.raise_for_status()
    data = response.json()

    # Save original response
    output_file = RAW_DIR / f"{city.lower()}_nasa.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    values = data["properties"]["parameter"][
        "ALLSKY_SFC_SW_DWN"
    ]

    solar = pd.DataFrame(
        list(values.items()),
        columns=["Date", "Solar_Radiation"]
    )

    solar["Date"] = pd.to_datetime(
        solar["Date"],
        format="%Y%m%d"
    )

    solar["Solar_Radiation"] = pd.to_numeric(
        solar["Solar_Radiation"],
        errors="coerce"
    )

    solar["City"] = city

    solar.to_csv(
        RAW_DIR / f"{city.lower()}_solar.csv",
        index=False
    )

    return solar


def main():

    for city, coordinates in CITIES.items():

        try:
            collect_open_meteo(city, coordinates)

            collect_nasa_power(city, coordinates)

            print(f"{city} completed successfully.\n")

            time.sleep(1)

        except Exception as error:

            print(f"Error collecting {city}: {error}")

    print("Data collection process completed.")


if __name__ == "__main__":
    main()
