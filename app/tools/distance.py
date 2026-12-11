"""Free OpenStreetMap geocoding (Nominatim) and driving route distance (OSRM)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import httpx

from app.config import get_settings


@dataclass
class GeocodedPlace:
    """Geocoded location returned by Nominatim."""

    query: str
    lat: float
    lon: float
    display_name: str
    state: str


def _format_duration(minutes: float) -> str:
    total_mins = max(1, round(minutes))
    hours, rem = divmod(total_mins, 60)
    if hours == 0:
        return f"{rem} mins"
    if rem == 0:
        return f"{hours} hrs"
    return f"{hours} hrs {rem} mins"


def geocode_location(
    place: str,
    client: Optional[httpx.Client] = None,
) -> GeocodedPlace:
    """Geocode a city or address in India using OpenStreetMap Nominatim."""
    settings = get_settings()
    cleaned = place.strip()
    if not cleaned:
        raise ValueError("Location name cannot be empty.")

    search_query = cleaned if "india" in cleaned.lower() else f"{cleaned}, India"
    headers = {"User-Agent": settings.osm_user_agent}
    params = {
        "q": search_query,
        "format": "json",
        "limit": 1,
        "addressdetails": 1,
        "countrycodes": "in",
    }

    owns_client = client is None
    active_client = client or httpx.Client(timeout=15.0, headers=headers)
    try:
        resp = active_client.get(
            f"{settings.nominatim_base_url}/search",
            params=params,
            headers=headers,
        )
        resp.raise_for_status()
        results = resp.json()
    finally:
        if owns_client:
            active_client.close()

    if not results:
        raise ValueError(f"Could not geocode location: {place}")

    top = results[0]
    address = top.get("address") or {}
    state = (
        address.get("state")
        or address.get("state_district")
        or ""
    )
    return GeocodedPlace(
        query=cleaned,
        lat=float(top["lat"]),
        lon=float(top["lon"]),
        display_name=str(top.get("display_name", cleaned)),
        state=str(state),
    )


def get_distance(
    pickup: str,
    delivery: str,
    client: Optional[httpx.Client] = None,
) -> Dict[str, Any]:
    """Return driving distance (km) and duration between pickup and delivery via OSM Nominatim + OSRM."""
    settings = get_settings()
    headers = {"User-Agent": settings.osm_user_agent}
    owns_client = client is None
    active_client = client or httpx.Client(timeout=15.0, headers=headers)

    try:
        origin = geocode_location(pickup, client=active_client)
        destination = geocode_location(delivery, client=active_client)

        coords = f"{origin.lon},{origin.lat};{destination.lon},{destination.lat}"
        route_url = f"{settings.osrm_base_url}/route/v1/driving/{coords}"
        resp = active_client.get(
            route_url,
            params={"overview": "false"},
            headers=headers,
        )
        resp.raise_for_status()
        data = resp.json()
    finally:
        if owns_client:
            active_client.close()

    routes = data.get("routes") or []
    if data.get("code") != "Ok" or not routes:
        raise ValueError(f"No driving route found between {pickup} and {delivery}.")

    route = routes[0]
    distance_km = round(float(route["distance"]) / 1000.0, 1)
    duration_minutes = round(float(route["duration"]) / 60.0, 1)

    return {
        "pickup": pickup.strip(),
        "delivery": delivery.strip(),
        "pickup_display": origin.display_name,
        "delivery_display": destination.display_name,
        "pickup_state": origin.state,
        "delivery_state": destination.state,
        "distance_km": distance_km,
        "duration_minutes": duration_minutes,
        "duration_text": _format_duration(duration_minutes),
        "source": "OpenStreetMap Nominatim + OSRM",
    }
