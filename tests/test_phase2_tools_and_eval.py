"""Phase 2 tests: MCP distance server, OSM distance client, deterministic pricing, LangGraph agent, and 12-question evaluation."""

from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest
from fastapi.testclient import TestClient

from app.agent.booking_agent import TransportAgentService
from app.main import create_app
from app.mcp_server.distance_server import get_distance as mcp_get_distance, mcp
from app.rag.ingest import ingest_documents
from app.rag.qa import KnowledgeRetriever
from app.tools.distance import get_distance
from app.tools.pricing import (
    calculate_price,
    check_restricted_goods,
    check_service_location,
    suggest_vehicle_for_weight,
    sync_rate_cards_to_db,
)


class FakeLLMResponse:
    def __init__(self, content: str) -> None:
        self.content = content


class MockPhase2LLM:
    """Mock Groq LLM verifying tools handle distance/price while LLM only extracts & formats."""

    def invoke(self, messages):
        system_msg = messages[0].content
        user_msg = messages[-1].content

        # Intent extraction pass
        if "Return ONLY valid JSON" in system_msg:
            lower = user_msg.lower()
            if "coimbatore to chennai" in lower:
                return FakeLLMResponse(
                    json.dumps(
                        {
                            "intent": "quote_or_booking",
                            "pickup": "Coimbatore",
                            "delivery": "Chennai",
                            "weight_tons": 10.0,
                            "vehicle_type": None,
                            "goods_type": "garments",
                        }
                    )
                )
            if "chennai to kanpur" in lower:
                return FakeLLMResponse(
                    json.dumps(
                        {
                            "intent": "quote_or_booking",
                            "pickup": "Chennai",
                            "delivery": "Kanpur",
                            "weight_tons": 5.0,
                            "vehicle_type": None,
                            "goods_type": "textiles",
                        }
                    )
                )
            if "30 tons" in lower:
                return FakeLLMResponse(
                    json.dumps(
                        {
                            "intent": "quote_or_booking",
                            "pickup": "Salem",
                            "delivery": "Chennai",
                            "weight_tons": 30.0,
                            "vehicle_type": None,
                            "goods_type": "steel",
                        }
                    )
                )
            return FakeLLMResponse(
                json.dumps(
                    {
                        "intent": "faq",
                        "pickup": None,
                        "delivery": None,
                        "weight_tons": None,
                        "vehicle_type": None,
                        "goods_type": None,
                    }
                )
            )

        # Synthesis pass: strictly echoes tool outputs without inventing numbers
        marker = "RETRIEVED_DOCUMENTS:"
        tool_json_str = user_msg.split("TOOL_RESULTS (authoritative deterministic tool outputs):\n", 1)[1].split(f"\n\n{marker}", 1)[0]
        tools = json.loads(tool_json_str)

        if tools.get("restricted_check", {}).get("restricted"):
            return FakeLLMResponse(
                f"Sorry, we cannot transport that: {tools['restricted_check']['reason']}"
            )
        if tools.get("service_check") and not tools["service_check"]["served"]:
            return FakeLLMResponse(tools["service_check"]["message"])
        if tools.get("vehicle_suggestion") and tools["vehicle_suggestion"].get("overweight"):
            return FakeLLMResponse(tools["vehicle_suggestion"]["message"])
        if tools.get("price_result") and tools.get("distance_result"):
            d = tools["distance_result"]
            p = tools["price_result"]
            return FakeLLMResponse(
                f"Route {d['pickup']} to {d['delivery']} is {d['distance_km']} km ({d['duration_text']}). "
                f"Suggested vehicle: {p['vehicle_type']}. "
                f"Approximate price: Rs {p['total_approximate_price']:.0f} "
                f"(base freight Rs {p['base_freight']:.0f}, loading Rs {p['loading_charge']:.0f}, "
                f"unloading Rs {p['unloading_charge']:.0f}, toll estimate Rs {p['toll_estimate']:.0f}). "
                f"{p['disclaimer']}"
            )
        return FakeLLMResponse(
            "Answered strictly from retrieved documents. Prices are approximate and our team will confirm final pricing."
        )


def _mock_osm_client() -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "nominatim.openstreetmap.org/search" in url:
            q = request.url.params.get("q", "").lower()
            if "coimbatore" in q:
                return httpx.Response(
                    200,
                    json=[
                        {
                            "lat": "11.0168",
                            "lon": "76.9558",
                            "display_name": "Coimbatore, Tamil Nadu, India",
                            "address": {"state": "Tamil Nadu"},
                        }
                    ],
                )
            if "chennai" in q:
                return httpx.Response(
                    200,
                    json=[
                        {
                            "lat": "13.0827",
                            "lon": "80.2707",
                            "display_name": "Chennai, Tamil Nadu, India",
                            "address": {"state": "Tamil Nadu"},
                        }
                    ],
                )
            if "kanpur" in q:
                return httpx.Response(
                    200,
                    json=[
                        {
                            "lat": "26.4499",
                            "lon": "80.3319",
                            "display_name": "Kanpur, Uttar Pradesh, India",
                            "address": {"state": "Uttar Pradesh"},
                        }
                    ],
                )
            return httpx.Response(200, json=[])

        if "router.project-osrm.org/route" in url:
            return httpx.Response(
                200,
                json={
                    "code": "Ok",
                    "routes": [
                        {
                            "distance": 506400.0,  # 506.4 km
                            "duration": 31800.0,   # 530 mins = 8 hrs 50 mins
                        }
                    ],
                },
            )
        return httpx.Response(404)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_osm_distance_client_mocked():
    with _mock_osm_client() as client:
        res = get_distance("Coimbatore", "Chennai", client=client)
    assert res["distance_km"] == 506.4
    assert res["duration_minutes"] == 530.0
    assert res["duration_text"] == "8 hrs 50 mins"
    assert res["pickup_state"] == "Tamil Nadu"
    assert res["delivery_state"] == "Tamil Nadu"


def test_mcp_server_registers_get_distance_tool():
    tools = asyncio.run(mcp.list_tools())
    tool_names = {t.name for t in tools}
    assert "get_distance" in tool_names
    assert "check_route_coverage" in tool_names

    # Verify MCP tool wraps the service check cleanly
    coverage = check_service_location("Coimbatore", "Chennai")
    assert coverage["served"] is True
    assert callable(mcp_get_distance)


def test_worked_example_600km_at_45_rs_per_km():
    quote = calculate_price(distance_km=600, vehicle_type="10-Ton Truck")
    assert quote["vehicle_type"] == "10-Ton Truck (Closed Container)"
    assert quote["rate_per_km"] == 45.0
    assert quote["base_freight"] == 27000.0
    assert quote["loading_charge"] == 1500.0
    assert quote["unloading_charge"] == 1500.0
    assert quote["toll_estimate"] == 1800.0
    assert quote["total_approximate_price"] == 31800.0
    assert quote["is_approximate"] is True
    assert "team will confirm" in quote["disclaimer"].lower()


def test_minimum_charge_and_sqlite_sync(tmp_path: Path):
    db_file = tmp_path / "test_rates.db"
    count = sync_rate_cards_to_db(db_path=db_file)
    assert count == 7
    with sqlite3.connect(db_file) as conn:
        row = conn.execute(
            "SELECT rate_per_km, minimum_charge FROM rate_cards WHERE vehicle_type = ?",
            ("10-Ton Truck (Closed Container)",),
        ).fetchone()
    assert row == (45.0, 4500.0)

    short_quote = calculate_price(distance_km=20, vehicle_type="10-Ton Truck")
    assert short_quote["minimum_charge_applied"] is True
    assert short_quote["base_freight"] == 4500.0
    assert short_quote["total_approximate_price"] == 4500.0 + 1500.0 + 1500.0 + 60.0


def test_langgraph_booking_agent_quote_out_of_service_and_overweight(tmp_path: Path):
    docs_dir = Path(__file__).resolve().parent.parent / "documents"
    chroma_dir = tmp_path / "chroma_p2"
    ingest_documents(documents_dir=docs_dir, persist_dir=chroma_dir, collection_name="p2_test", reset=True)
    retriever = KnowledgeRetriever(persist_dir=chroma_dir, documents_dir=docs_dir, collection_name="p2_test")

    def fake_distance(pickup: str, delivery: str) -> Dict[str, Any]:
        with _mock_osm_client() as client:
            return get_distance(pickup, delivery, client=client)

    agent = TransportAgentService(retriever=retriever, distance_fn=fake_distance, llm=MockPhase2LLM())
    app = create_app(agent_service=agent)
    client = TestClient(app)

    # 1. Standard Tamil Nadu quote
    res = client.post(
        "/api/chat",
        json={"message": "I want to transport 10 tons of garments from Coimbatore to Chennai"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["distance_result"]["distance_km"] == 506.4
    assert body["price_result"]["vehicle_type"] == "10-Ton Truck (Closed Container)"
    assert body["price_result"]["rate_per_km"] == 45.0
    expected_total = round(506.4 * 45 + 1500 + 1500 + round(506.4 * 3.0, 2), 2)
    assert body["price_result"]["total_approximate_price"] == expected_total
    assert "approximate" in body["answer"].lower()
    assert "confirm" in body["answer"].lower()

    # 2. Out-of-service route (Chennai to Kanpur)
    oos = client.post(
        "/api/chat",
        json={"message": "Transport 5 tons of textiles from Chennai to Kanpur"},
    )
    assert oos.status_code == 200
    assert oos.json()["service_check"]["served"] is False
    assert "do not serve" in oos.json()["answer"].lower()

    # 3. Overweight > 25 tons
    heavy = client.post(
        "/api/chat",
        json={"message": "Transport 30 tons of steel from Salem to Chennai"},
    )
    assert heavy.status_code == 200
    assert heavy.json()["vehicle_suggestion"]["overweight"] is True
    assert "manual quotation" in heavy.json()["answer"].lower()


def test_ten_plus_rag_and_tool_evaluation_questions():
    """Evaluate 12 questions against real ChromaDB documents and deterministic tools."""
    retriever = KnowledgeRetriever()

    eval_cases = [
        # (question, expected_source, expected_substrings_in_retrieved_context)
        ("What is the per km rate and minimum charge for Tata Ace?", "pricing.md", ["Tata Ace", "22", "1200"]),
        ("What is the rate per km for a 10-Ton Truck?", "pricing.md", ["10-Ton Truck", "45"]),
        ("What is the rate and minimum charge for a 25-Ton Multi-Axle Trailer?", "pricing.md", ["25-Ton Multi-Axle Trailer", "78", "9500"]),
        ("What is the maximum payload capacity of an Eicher 17ft truck?", "vehicle_capacity.md", ["Eicher 17ft", "6.0"]),
        ("Which vehicle is recommended for 10 tons of garments?", "vehicle_capacity.md", ["10-Ton Truck", "Garments"]),
        ("What happens if a shipment weighs more than 25 tons?", "vehicle_capacity.md", ["25.0 tons", "manual quotation"]),
        ("Are fireworks or explosives allowed?", "policies.md", ["Explosives", "fireworks"]),
        ("Do you transport frozen cold-chain goods or live animals?", "policies.md", ["Live animals", "frozen"]),
        ("What are the waiting and detention charges per hour?", "policies.md", ["600 per hour", "detention"]),
        ("Do you serve Tiruppur, Hosur, and Tuticorin?", "service_locations.md", ["Tiruppur", "Hosur", "Tuticorin"]),
        ("Do you serve routes like Chennai to Kanpur?", "service_locations.md", ["Chennai to Kanpur", "not served yet"]),
        ("What is the sample calculation for 600 km at Rs 45 per km?", "pricing.md", ["600", "27,000", "31,800"]),
    ]

    failures: List[str] = []
    for question, expected_source, expected_terms in eval_cases:
        hits = retriever.retrieve(question, top_k=6)
        combined = "\n".join(h["content"] for h in hits)
        sources = {h["source"] for h in hits}
        missing = [term for term in expected_terms if term.lower() not in combined.lower()]
        if expected_source not in sources or missing:
            failures.append(f"Q='{question}' | sources={sources} | missing={missing}")

    assert not failures, "RAG evaluation failures:\n" + "\n".join(failures)

    # Also verify deterministic tool checks on those scenarios
    assert check_service_location("Tiruppur", "Hosur")["served"] is True
    assert check_service_location("Chennai", "Kanpur")["served"] is False
    assert check_restricted_goods("Sivakasi fireworks")["restricted"] is True
    assert check_restricted_goods("frozen fish")["restricted"] is True
    assert suggest_vehicle_for_weight(10.0, "garments")["suggested_vehicle"] == "10-Ton Truck (Closed Container)"
    assert suggest_vehicle_for_weight(28.0)["overweight"] is True
    assert calculate_price(600, "10-Ton Truck")["total_approximate_price"] == 31800.0
