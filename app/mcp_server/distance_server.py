"""MCPServer providing get_distance(pickup, delivery) using Nominatim + OSRM."""

from __future__ import annotations

from typing import Any, Dict

from mcp.server.mcpserver import MCPServer

from app.tools.distance import get_distance as _osm_get_distance
from app.tools.pricing import check_service_location

mcp = MCPServer("tamilnadu-transport-distance")


@mcp.tool()
def get_distance(pickup: str, delivery: str) -> Dict[str, Any]:
    """Get driving distance in km and estimated duration between pickup and delivery locations."""
    return _osm_get_distance(pickup=pickup, delivery=delivery)


@mcp.tool()
def check_route_coverage(pickup: str, delivery: str) -> Dict[str, Any]:
    """Check whether both pickup and delivery locations are within the Tamil Nadu service area."""
    return check_service_location(pickup=pickup, delivery=delivery)


if __name__ == "__main__":
    mcp.run()
