"""Open-Meteo MCP server (stdio)."""

from __future__ import annotations

import logging
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
WTTR_URL = "https://wttr.in/{query}"
TIMEOUT = httpx.Timeout(10.0, connect=5.0)

WMO_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    56: "Light freezing drizzle", 57: "Dense freezing drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Light freezing rain", 67: "Heavy freezing rain",
    71: "Slight snowfall", 73: "Moderate snowfall", 75: "Heavy snowfall", 77: "Snow grains",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
}

logging.getLogger("httpx").setLevel(logging.WARNING)

mcp = MCPServer(
    log_level="WARNING",
    name="open-meteo-weather",
    instructions="Current weather and up to 16-day forecasts for any place name, via Open-Meteo. No API key.",
)

_geocode_cache: dict[str, dict] = {}


def _http_get(url: str, params: dict) -> httpx.Response:
    """GET with one retry on transient network errors (timeouts, dropped connections)."""
    for attempt in range(2):
        try:
            response = httpx.get(url, params=params, timeout=TIMEOUT)
            response.raise_for_status()
            return response
        except (httpx.TimeoutException, httpx.NetworkError):
            if attempt == 1:
                raise
    raise AssertionError("unreachable")


def describe(code: int | None) -> str:
    return WMO_CODES.get(int(code), f"Unknown ({code})") if code is not None else "Unknown"


def _geocode(name: str) -> dict:
    """Resolve 'Paris', 'Paris, France' or 'Springfield, US' to one location."""
    key = name.strip().lower()
    if key in _geocode_cache:
        return _geocode_cache[key]
    city, _, qualifier = (p.strip() for p in name.partition(","))
    if not city:
        raise ToolError("Location name is empty.")
    response = _http_get(GEOCODING_URL, {"name": city, "count": 10, "language": "en", "format": "json"})
    results = response.json().get("results") or []
    if qualifier:
        q = qualifier.lower()
        matching = [r for r in results if q in {str(r.get("country", "")).lower(),
                                                 str(r.get("country_code", "")).lower(),
                                                 str(r.get("admin1", "")).lower()}]
        results = matching or results
    if not results:
        raise ToolError(f"Location '{name}' was not found. Try a larger nearby city or add the country.")
    r = results[0]
    location = {
        "name": r["name"], "country": r.get("country", ""), "region": r.get("admin1", ""),
        "latitude": r["latitude"], "longitude": r["longitude"], "timezone": r.get("timezone", "auto"),
    }
    _geocode_cache[key] = location
    return location


def _open_meteo(location: dict, days: int) -> dict:
    params = {
        "latitude": location["latitude"], "longitude": location["longitude"], "timezone": "auto",
        "forecast_days": days,
        "current": "temperature_2m,apparent_temperature,relative_humidity_2m,precipitation,"
                   "weather_code,wind_speed_10m,wind_direction_10m,is_day",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,"
                 "precipitation_probability_max,wind_speed_10m_max,sunrise,sunset",
    }
    response = _http_get(FORECAST_URL, params)
    data = response.json()
    cur, daily = data["current"], data["daily"]
    return {
        "current": {
            "time": cur["time"],
            "temperature_c": cur["temperature_2m"],
            "feels_like_c": cur["apparent_temperature"],
            "humidity_pct": cur["relative_humidity_2m"],
            "precipitation_mm": cur["precipitation"],
            "wind_speed_kmh": cur["wind_speed_10m"],
            "wind_direction_deg": cur["wind_direction_10m"],
            "conditions": describe(cur["weather_code"]),
            "is_day": bool(cur["is_day"]),
        },
        "daily": [
            {
                "date": daily["time"][i],
                "conditions": describe(daily["weather_code"][i]),
                "temp_max_c": daily["temperature_2m_max"][i],
                "temp_min_c": daily["temperature_2m_min"][i],
                "precipitation_mm": daily["precipitation_sum"][i],
                "precipitation_probability_pct": daily["precipitation_probability_max"][i],
                "wind_max_kmh": daily["wind_speed_10m_max"][i],
                "sunrise": daily["sunrise"][i],
                "sunset": daily["sunset"][i],
            }
            for i in range(len(daily["time"]))
        ],
        "timezone": data.get("timezone", location["timezone"]),
        "units": {"temperature": "°C", "wind": "km/h", "precipitation": "mm"},
    }


def _wttr(location: dict, days: int) -> dict:
    """Fallback provider: wttr.in JSON (max 3 forecast days)."""
    query = f"{location['latitude']},{location['longitude']}"
    response = _http_get(WTTR_URL.format(query=query), {"format": "j1"})
    data = response.json()
    cur = data["current_condition"][0]
    return {
        "current": {
            "time": cur.get("localObsDateTime", ""),
            "temperature_c": float(cur["temp_C"]),
            "feels_like_c": float(cur["FeelsLikeC"]),
            "humidity_pct": float(cur["humidity"]),
            "precipitation_mm": float(cur["precipMM"]),
            "wind_speed_kmh": float(cur["windspeedKmph"]),
            "wind_direction_deg": float(cur["winddirDegree"]),
            "conditions": cur["weatherDesc"][0]["value"],
            "is_day": True,
        },
        "daily": [
            {
                "date": d["date"],
                "conditions": d["hourly"][4]["weatherDesc"][0]["value"],
                "temp_max_c": float(d["maxtempC"]),
                "temp_min_c": float(d["mintempC"]),
                "precipitation_mm": sum(float(h["precipMM"]) for h in d["hourly"]),
                "precipitation_probability_pct": max(int(h["chanceofrain"]) for h in d["hourly"]),
                "wind_max_kmh": max(float(h["windspeedKmph"]) for h in d["hourly"]),
                "sunrise": d["astronomy"][0]["sunrise"],
                "sunset": d["astronomy"][0]["sunset"],
            }
            for d in data["weather"][:days]
        ],
        "timezone": location["timezone"],
        "units": {"temperature": "°C", "wind": "km/h", "precipitation": "mm"},
    }


@mcp.tool()
def geocode_location(name: str) -> dict[str, Any]:
    """Find coordinates, country and timezone for a place name such as 'Paris' or 'Almaty, Kazakhstan'."""
    try:
        return _geocode(name)
    except httpx.HTTPError as exc:
        raise ToolError(f"Open-Meteo geocoding service is unavailable: {exc}") from exc


@mcp.tool()
def get_weather(location: str, forecast_days: int = 3) -> dict[str, Any]:
    """Current weather and a daily forecast for a place name.

    Args:
        location: City or place name, optionally with country, e.g. "Berlin" or "Paris, France".
        forecast_days: Number of forecast days including today (1-16). Use 2+ for "tomorrow", 7 for "this week".
    """
    days = max(1, min(int(forecast_days), 16))
    try:
        place = _geocode(location)
    except httpx.HTTPError as exc:
        raise ToolError(f"Open-Meteo geocoding service is unavailable: {exc}") from exc

    errors: list[str] = []
    try:
        weather, source = _open_meteo(place, days), "open-meteo.com"
    except (httpx.HTTPError, KeyError, ValueError) as exc:
        errors.append(f"open-meteo: {exc}")
        try:
            weather, source = _wttr(place, min(days, 3)), "wttr.in (fallback)"
        except (httpx.HTTPError, KeyError, ValueError, IndexError) as exc2:
            errors.append(f"wttr.in: {exc2}")
            raise ToolError("All weather providers are unavailable: " + "; ".join(errors)) from exc2
    return {"location": place, **weather, "source": source,
            "fallback_used": bool(errors), "provider_errors": errors}


if __name__ == "__main__":
    mcp.run("stdio")
