"""Weather provider adapters (OpenWeatherMap, Open-Meteo fallback, and UCI historical climatology)
for real-time hourly bike-sharing demand forecasting.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import pandas as pd
import requests

TEMP_MAX_C = 41.0
ATEMP_MAX_C = 50.0
HUM_MAX_PCT = 100.0
WINDSPEED_MAX_KMH = 67.0

WEATHER_LABELS = {
    1: "Quang đãng / Ít mây",
    2: "Có mây / Sương mù",
    3: "Mưa nhẹ / Tuyết nhẹ",
    4: "Mưa lớn / Thời tiết xấu",
}

BUILTIN_CITIES = {
    "hanoi": (21.0285, 105.8542, "Hà Nội, VN"),
    "ha noi": (21.0285, 105.8542, "Hà Nội, VN"),
    "hồ chí minh": (10.8231, 106.6297, "TP. Hồ Chí Minh, VN"),
    "ho chi minh": (10.8231, 106.6297, "TP. Hồ Chí Minh, VN"),
    "ho chi minh city": (10.8231, 106.6297, "TP. Hồ Chí Minh, VN"),
    "saigon": (10.8231, 106.6297, "TP. Hồ Chí Minh, VN"),
    "da nang": (16.0544, 108.2022, "Đà Nẵng, VN"),
    "đà nẵng": (16.0544, 108.2022, "Đà Nẵng, VN"),
    "washington": (38.9072, -77.0369, "Washington, D.C., US"),
    "washington,us": (38.9072, -77.0369, "Washington, D.C., US"),
}


def map_owm_id_to_weathersit(owm_id: int) -> int:
    """Map OpenWeatherMap condition code (200-804) to UCI weathersit (1-4)."""
    if owm_id in (800, 801, 802):
        return 1
    if owm_id in (803, 804) or (700 <= owm_id <= 771):
        return 2
    if (300 <= owm_id <= 321) or owm_id in (500, 501, 520, 600, 601, 611, 612, 615):
        return 3
    return 4


def map_wmo_to_weathersit(code: int) -> tuple[int, str]:
    """Map WMO weather code (Open-Meteo) to UCI weathersit (1-4) and Vietnamese text."""
    if code in (0, 1, 2):
        return 1, "Trời quang / Ít mây"
    if code in (3, 45, 48):
        return 2, "Nhiều mây / Sương mù"
    if code in (51, 53, 55, 56, 57, 61, 63, 71, 73, 80, 81):
        return 3, "Mưa nhẹ / Mưa vừa"
    return 4, "Mưa lớn / Dông bão"


def build_climatology_table(frame: pd.DataFrame) -> dict[tuple[int, int], dict[str, Any]]:
    """Precompute average physical weather per (month, hour) from data/hour.csv."""
    df = frame.dropna(subset=["temp", "atemp", "hum", "windspeed", "weathersit"]).copy()
    df["month"] = df.index.month
    df["hr"] = df.index.hour
    table: dict[tuple[int, int], dict[str, Any]] = {}

    grouped = df.groupby(["month", "hr"])
    for (m, h), grp in grouped:
        ws_mode = int(round(float(grp["weathersit"].mode().iloc[0])))
        table[(int(m), int(h))] = {
            "temp_c": round(float(grp["temp"].mean() * TEMP_MAX_C), 1),
            "atemp_c": round(float(grp["atemp"].mean() * ATEMP_MAX_C), 1),
            "hum_pct": round(float(grp["hum"].mean() * HUM_MAX_PCT), 0),
            "windspeed_kmh": round(float(grp["windspeed"].mean() * WINDSPEED_MAX_KMH), 1),
            "weathersit": ws_mode,
            "description": f"{WEATHER_LABELS.get(ws_mode, '')} (TB lịch sử T{m} {h:02d}h)",
            "source": "climatology",
        }
    return table


def _interpolate_hourly_points(
    points: list[dict[str, Any]],
    target_hours: pd.DatetimeIndex,
    source_name: str,
    location_label: str,
) -> dict[str, Any]:
    """Interpolate sparse weather forecast points onto an exact hourly DatetimeIndex."""
    if not points:
        raise ValueError("Không có điểm dữ liệu thời tiết để nội suy theo giờ.")

    df = pd.DataFrame(points).sort_values("dt").drop_duplicates("dt").set_index("dt")
    union_idx = df.index.union(target_hours).sort_values()
    numeric_cols = ["temp_c", "atemp_c", "hum_pct", "windspeed_kmh"]
    df_num = df[numeric_cols].reindex(union_idx).interpolate(method="time").ffill().bfill()
    df_ws = df[["weathersit", "description"]].reindex(union_idx).ffill().bfill()

    hourly_list: list[dict[str, Any]] = []
    for ts in target_hours:
        ws = int(np.clip(round(float(df_ws.loc[ts, "weathersit"])), 1, 4))
        hourly_list.append(
            {
                "datetime": ts.strftime("%Y-%m-%d %H:%M"),
                "temp_c": round(float(df_num.loc[ts, "temp_c"]), 1),
                "atemp_c": round(float(df_num.loc[ts, "atemp_c"]), 1),
                "hum_pct": round(float(np.clip(df_num.loc[ts, "hum_pct"], 0, 100)), 0),
                "windspeed_kmh": round(float(max(df_num.loc[ts, "windspeed_kmh"], 0.0)), 1),
                "weathersit": ws,
                "weathersit_label": WEATHER_LABELS.get(ws, ""),
                "description": str(df_ws.loc[ts, "description"]),
                "source": source_name,
            }
        )

    return {
        "source": source_name,
        "location": location_label,
        "current": hourly_list[0] if hourly_list else None,
        "hourly": hourly_list,
    }


def fetch_openweathermap_hourly(
    city: str,
    api_key: str | None,
    start_dt: pd.Timestamp,
    horizon: int,
) -> dict[str, Any]:
    """Fetch current + 5-day/3h forecast from OpenWeatherMap and interpolate hourly."""
    key = (api_key or os.environ.get("OPENWEATHER_API_KEY") or "").strip()
    if not key:
        raise ValueError(
            "Chưa có OpenWeatherMap API Key. Hãy nhập API key hoặc chọn nguồn 'Open-Meteo' / 'Mặc định lịch sử'."
        )

    city_q = (city or "Hanoi").strip()
    params_base = {"appid": key, "units": "metric", "lang": "vi"}
    if "," in city_q and all(
        part.strip().replace(".", "", 1).replace("-", "", 1).isdigit()
        for part in city_q.split(",", 1)
    ):
        lat, lon = [p.strip() for p in city_q.split(",", 1)]
        params_base["lat"] = lat
        params_base["lon"] = lon
    else:
        params_base["q"] = city_q

    try:
        r_cur = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params=params_base,
            timeout=10,
        )
        if r_cur.status_code == 401:
            raise ValueError("OpenWeatherMap API Key không hợp lệ hoặc chưa được kích hoạt.")
        if r_cur.status_code == 404:
            raise ValueError(f"OpenWeatherMap không tìm thấy thành phố: '{city_q}'.")
        r_cur.raise_for_status()
        cur_json = r_cur.json()

        r_fc = requests.get(
            "https://api.openweathermap.org/data/2.5/forecast",
            params=params_base,
            timeout=10,
        )
        r_fc.raise_for_status()
        fc_json = r_fc.json()
    except requests.RequestException as exc:
        raise ValueError(f"Không thể kết nối OpenWeatherMap API: {exc}") from exc

    tz_offset = int(cur_json.get("timezone", 0))
    loc_name = cur_json.get("name") or city_q
    country = (cur_json.get("sys") or {}).get("country", "")
    location_label = f"{loc_name}, {country}".strip(", ")

    def parse_owm_item(item: dict[str, Any]) -> dict[str, Any]:
        ts = pd.to_datetime(item["dt"] + tz_offset, unit="s").floor("h")
        main = item["main"]
        wind = item.get("wind", {})
        w0 = (item.get("weather") or [{}])[0]
        owm_id = int(w0.get("id", 800))
        desc = str(w0.get("description", "Quang đãng")).capitalize()
        return {
            "dt": ts,
            "temp_c": float(main["temp"]),
            "atemp_c": float(main.get("feels_like", main["temp"])),
            "hum_pct": float(main["humidity"]),
            "windspeed_kmh": float(wind.get("speed", 0.0)) * 3.6,
            "weathersit": map_owm_id_to_weathersit(owm_id),
            "description": desc,
        }

    points = [parse_owm_item(cur_json)]
    for item in fc_json.get("list", []):
        points.append(parse_owm_item(item))

    # Build hourly grid covering [start_dt - 1h, start_dt + horizon - 1h]
    target_hours = pd.date_range(
        start=start_dt - pd.Timedelta(hours=1), periods=horizon + 1, freq="h"
    )
    return _interpolate_hourly_points(points, target_hours, "openweathermap", location_label)


def fetch_openmeteo_hourly(
    city: str,
    start_dt: pd.Timestamp,
    horizon: int,
) -> dict[str, Any]:
    """Fetch free hourly weather forecast from Open-Meteo (no API key needed)."""
    city_q = (city or "Hanoi").strip()
    key_lower = city_q.lower()
    if key_lower in BUILTIN_CITIES:
        lat, lon, loc_label = BUILTIN_CITIES[key_lower]
    else:
        try:
            geo = requests.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": city_q, "count": 1, "language": "vi", "format": "json"},
                timeout=8,
            )
            geo.raise_for_status()
            results = geo.json().get("results") or []
            if not results:
                raise ValueError(f"Không tìm thấy địa điểm '{city_q}' trên Open-Meteo.")
            g0 = results[0]
            lat, lon = float(g0["latitude"]), float(g0["longitude"])
            loc_label = f"{g0.get('name', city_q)}, {g0.get('country_code', '')}".strip(", ")
        except requests.RequestException as exc:
            raise ValueError(f"Lỗi tra cứu địa điểm Open-Meteo: {exc}") from exc

    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "hourly": "temperature_2m,apparent_temperature,relative_humidity_2m,wind_speed_10m,weather_code",
                "forecast_days": 8,
                "timezone": "auto",
            },
            timeout=10,
        )
        r.raise_for_status()
        data = r.json()
    except requests.RequestException as exc:
        raise ValueError(f"Không thể kết nối Open-Meteo API: {exc}") from exc

    hr = data["hourly"]
    times = pd.to_datetime(hr["time"])
    points = []
    for i, ts in enumerate(times):
        ws, desc = map_wmo_to_weathersit(int(hr["weather_code"][i]))
        points.append(
            {
                "dt": ts,
                "temp_c": float(hr["temperature_2m"][i]),
                "atemp_c": float(hr["apparent_temperature"][i]),
                "hum_pct": float(hr["relative_humidity_2m"][i]),
                "windspeed_kmh": float(hr["wind_speed_10m"][i]),
                "weathersit": ws,
                "description": desc,
            }
        )

    target_hours = pd.date_range(
        start=start_dt - pd.Timedelta(hours=1), periods=horizon + 1, freq="h"
    )
    return _interpolate_hourly_points(points, target_hours, "openmeteo", loc_label)
