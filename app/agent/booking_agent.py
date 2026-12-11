"""Phase 2 LangGraph booking & quote workflow keeping tools separate from the LLM."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from app.config import get_settings
from app.rag.qa import KnowledgeRetriever
from app.tools.distance import get_distance as default_get_distance
from app.tools.pricing import (
    calculate_price,
    check_restricted_goods,
    check_service_location,
    suggest_vehicle_for_weight,
)

INTENT_EXTRACTION_PROMPT = """Extract structured transport enquiry details from the user's message.
Return ONLY valid JSON with these keys (use null if not mentioned):
{
  "intent": "quote_or_booking" | "faq" | "out_of_scope",
  "pickup": string or null,
  "delivery": string or null,
  "weight_tons": number or null,
  "vehicle_type": string or null,
  "goods_type": string or null
}

Rules:
- Set intent="quote_or_booking" if the user mentions transporting goods between two places, asks for a price/quote/distance for a route, or gives route + weight/vehicle.
- Set intent="faq" if the user is asking general questions about rates per km, vehicle capacities, service cities, loading/unloading/toll/waiting policies, or restricted goods.
- Output ONLY JSON, with no markdown fences or extra text."""

RESPONSE_SYNTHESIS_PROMPT = """You are the customer support assistant for SRK Transport in Tamil Nadu, India.

STRICT RULES:
1. NEVER invent or alter any distance, duration, price, rate, or vehicle capacity. Use ONLY the exact numbers returned in TOOL_RESULTS and RETRIEVED_DOCUMENTS.
2. Always clearly state that any quoted price is an **approximate estimate** and that our **operations team will confirm availability and final pricing**.
3. If the route is outside our Tamil Nadu service network, politely state we do not serve that route yet and offer a callback from our team.
4. If the weight exceeds 25 tons, explain that it exceeds our largest single vehicle and must go to our team for a manual quotation.
5. If the goods are restricted, politely refuse transport citing the restricted goods policy.
6. If information is missing from both TOOL_RESULTS and RETRIEVED_DOCUMENTS, say our team will confirm."""


class BookingAgentState(TypedDict):
    """State for the Phase 2 LangGraph agent."""

    message: str
    parsed: Dict[str, Any]
    retrieved_docs: List[Dict[str, Any]]
    service_check: Optional[Dict[str, Any]]
    restricted_check: Optional[Dict[str, Any]]
    distance_result: Optional[Dict[str, Any]]
    vehicle_suggestion: Optional[Dict[str, Any]]
    price_result: Optional[Dict[str, Any]]
    tool_error: Optional[str]
    answer: str


def _heuristic_extract(message: str) -> Dict[str, Any]:
    """Deterministic fallback extractor used if LLM JSON parsing fails or in offline heuristics."""
    lower = message.lower()
    route_match = re.search(
        r"\bfrom\s+([A-Za-z][A-Za-z\s]{1,30}?)\s+to\s+([A-Za-z][A-Za-z\s]{1,30}?)(?:[.,?!]|$|\s+(?:for|with|on|by|in)\b)",
        message,
        flags=re.I,
    )
    weight_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:tons?|tonnes?|t\b)", lower)
    goods_match = re.search(r"(?:tons?|tonnes?)\s+of\s+([A-Za-z\s]{2,30}?)(?:\s+from|\s+to|[.,?!]|$)", lower)

    vehicle_type = None
    for candidate in [
        "tata ace",
        "pickup 8ft",
        "bolero pickup",
        "eicher 14ft",
        "eicher 17ft",
        "10-ton truck",
        "10 ton truck",
        "16-ton taurus",
        "25-ton multi-axle trailer",
    ]:
        if candidate in lower:
            vehicle_type = candidate
            break

    pickup = route_match.group(1).strip() if route_match else None
    delivery = route_match.group(2).strip() if route_match else None
    weight_tons = float(weight_match.group(1)) if weight_match else None
    goods_type = goods_match.group(1).strip() if goods_match else None

    is_quote = bool(pickup and delivery)
    return {
        "intent": "quote_or_booking" if is_quote else "faq",
        "pickup": pickup,
        "delivery": delivery,
        "weight_tons": weight_tons,
        "vehicle_type": vehicle_type,
        "goods_type": goods_type,
    }


def _extract_json_dict(raw: str) -> Optional[Dict[str, Any]]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        match = re.search(r"\{.*\}", cleaned, flags=re.S)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    return parsed
            except Exception:
                return None
    return None


def build_transport_agent_graph(
    retriever: KnowledgeRetriever,
    distance_fn: Callable[[str, str], Dict[str, Any]] = default_get_distance,
    llm: Optional[Any] = None,
):
    """Build the Phase 2 LangGraph workflow separating LLM reasoning from deterministic tools."""

    def _get_llm():
        if llm is not None:
            return llm
        settings = get_settings()
        if not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here":
            raise RuntimeError(
                "GROQ_API_KEY is not configured. Set GROQ_API_KEY in your .env file."
            )
        return ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=0.0,
        )

    def parse_intent_node(state: BookingAgentState) -> Dict[str, Any]:
        heuristic = _heuristic_extract(state["message"])
        try:
            active_llm = _get_llm()
            resp = active_llm.invoke(
                [
                    SystemMessage(content=INTENT_EXTRACTION_PROMPT),
                    HumanMessage(content=state["message"]),
                ]
            )
            content = resp.content if hasattr(resp, "content") else str(resp)
            parsed = _extract_json_dict(content)
            if parsed:
                # Merge with heuristic if LLM omitted obvious fields
                for key in ("pickup", "delivery", "weight_tons", "vehicle_type", "goods_type"):
                    if parsed.get(key) is None and heuristic.get(key) is not None:
                        parsed[key] = heuristic[key]
                return {"parsed": parsed}
        except Exception:
            pass
        return {"parsed": heuristic}

    def retrieve_knowledge_node(state: BookingAgentState) -> Dict[str, Any]:
        docs = retriever.retrieve(state["message"], top_k=6)
        return {"retrieved_docs": docs}

    def run_tools_node(state: BookingAgentState) -> Dict[str, Any]:
        parsed = state.get("parsed") or {}
        pickup = parsed.get("pickup")
        delivery = parsed.get("delivery")
        weight_tons = parsed.get("weight_tons")
        vehicle_type = parsed.get("vehicle_type")
        goods_type = parsed.get("goods_type") or state["message"]

        restricted = check_restricted_goods(str(goods_type))
        if restricted["restricted"]:
            return {
                "restricted_check": restricted,
                "service_check": None,
                "distance_result": None,
                "vehicle_suggestion": None,
                "price_result": None,
                "tool_error": None,
            }

        if not pickup or not delivery:
            # No route specified; check if weight was given so we can suggest vehicle deterministically
            suggestion = None
            if weight_tons:
                try:
                    suggestion = suggest_vehicle_for_weight(float(weight_tons), str(goods_type))
                except Exception as exc:
                    return {"restricted_check": restricted, "tool_error": str(exc)}
            return {
                "restricted_check": restricted,
                "service_check": None,
                "distance_result": None,
                "vehicle_suggestion": suggestion,
                "price_result": None,
                "tool_error": None,
            }

        # Check service location first (city list) and also geocode via distance_fn
        pre_service = check_service_location(pickup, delivery)
        if not pre_service["served"]:
            return {
                "restricted_check": restricted,
                "service_check": pre_service,
                "distance_result": None,
                "vehicle_suggestion": None,
                "price_result": None,
                "tool_error": None,
            }

        # Check weight / vehicle capacity before quoting
        suggestion = None
        chosen_vehicle = vehicle_type
        if weight_tons is not None:
            suggestion = suggest_vehicle_for_weight(float(weight_tons), str(goods_type))
            if suggestion.get("overweight"):
                return {
                    "restricted_check": restricted,
                    "service_check": pre_service,
                    "distance_result": None,
                    "vehicle_suggestion": suggestion,
                    "price_result": None,
                    "tool_error": None,
                }
            if not chosen_vehicle:
                chosen_vehicle = suggestion["suggested_vehicle"]

        try:
            dist = distance_fn(pickup, delivery)
        except Exception as exc:
            return {
                "restricted_check": restricted,
                "service_check": pre_service,
                "distance_result": None,
                "vehicle_suggestion": suggestion,
                "price_result": None,
                "tool_error": f"Distance lookup failed: {exc}",
            }

        # Validate geocoded state coverage too
        state_service = check_service_location(
            pickup,
            delivery,
            pickup_state=dist.get("pickup_state", ""),
            delivery_state=dist.get("delivery_state", ""),
        )
        if not state_service["served"]:
            return {
                "restricted_check": restricted,
                "service_check": state_service,
                "distance_result": dist,
                "vehicle_suggestion": suggestion,
                "price_result": None,
                "tool_error": None,
            }

        price_res = None
        if chosen_vehicle:
            try:
                price_res = calculate_price(dist["distance_km"], chosen_vehicle)
            except Exception as exc:
                return {
                    "restricted_check": restricted,
                    "service_check": state_service,
                    "distance_result": dist,
                    "vehicle_suggestion": suggestion,
                    "price_result": None,
                    "tool_error": str(exc),
                }

        return {
            "restricted_check": restricted,
            "service_check": state_service,
            "distance_result": dist,
            "vehicle_suggestion": suggestion,
            "price_result": price_res,
            "tool_error": None,
        }

    def generate_response_node(state: BookingAgentState) -> Dict[str, Any]:
        tool_payload = {
            "parsed": state.get("parsed"),
            "restricted_check": state.get("restricted_check"),
            "service_check": state.get("service_check"),
            "vehicle_suggestion": state.get("vehicle_suggestion"),
            "distance_result": state.get("distance_result"),
            "price_result": state.get("price_result"),
            "tool_error": state.get("tool_error"),
        }
        docs = state.get("retrieved_docs") or []
        context_text = "\n\n".join(
            f"[Source: {d['source']} | Section: {d['section']}]\n{d['content']}"
            for d in docs
        )
        prompt = (
            f"TOOL_RESULTS (authoritative deterministic tool outputs):\n"
            f"{json.dumps(tool_payload, indent=2)}\n\n"
            f"RETRIEVED_DOCUMENTS:\n{context_text}\n\n"
            f"CUSTOMER_MESSAGE:\n{state['message']}"
        )
        active_llm = _get_llm()
        resp = active_llm.invoke(
            [
                SystemMessage(content=RESPONSE_SYNTHESIS_PROMPT),
                HumanMessage(content=prompt),
            ]
        )
        answer = resp.content if hasattr(resp, "content") else str(resp)
        return {"answer": answer.strip()}

    graph = StateGraph(BookingAgentState)
    graph.add_node("parse_intent", parse_intent_node)
    graph.add_node("retrieve_knowledge", retrieve_knowledge_node)
    graph.add_node("run_tools", run_tools_node)
    graph.add_node("generate_response", generate_response_node)

    graph.add_edge(START, "parse_intent")
    graph.add_edge("parse_intent", "retrieve_knowledge")
    graph.add_edge("retrieve_knowledge", "run_tools")
    graph.add_edge("run_tools", "generate_response")
    graph.add_edge("generate_response", END)
    return graph.compile()


class TransportAgentService:
    """High-level Phase 2 service combining RAG, OSM distance tool, and deterministic pricing."""

    def __init__(
        self,
        retriever: Optional[KnowledgeRetriever] = None,
        distance_fn: Callable[[str, str], Dict[str, Any]] = default_get_distance,
        llm: Optional[Any] = None,
    ) -> None:
        self.retriever = retriever or KnowledgeRetriever()
        self.distance_fn = distance_fn
        self.llm = llm
        self._graph = build_transport_agent_graph(
            retriever=self.retriever,
            distance_fn=self.distance_fn,
            llm=self.llm,
        )

    def handle_message(self, message: str) -> Dict[str, Any]:
        """Process a customer query or transport quote request."""
        result = self._graph.invoke(
            {
                "message": message,
                "parsed": {},
                "retrieved_docs": [],
                "service_check": None,
                "restricted_check": None,
                "distance_result": None,
                "vehicle_suggestion": None,
                "price_result": None,
                "tool_error": None,
                "answer": "",
            }
        )
        sources = [
            {
                "source": d["source"],
                "section": d["section"],
                "distance": round(d["distance"], 4),
            }
            for d in result.get("retrieved_docs", [])
        ]
        return {
            "answer": result.get("answer", ""),
            "sources": sources,
            "distance_result": result.get("distance_result"),
            "vehicle_suggestion": result.get("vehicle_suggestion"),
            "price_result": result.get("price_result"),
            "service_check": result.get("service_check"),
            "restricted_check": result.get("restricted_check"),
        }
