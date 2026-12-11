"""LangGraph inbound phone-call booking agent (one question at a time, Indian English)."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph

from app.config import get_settings
from app.db.bookings import BookingStore
from app.rag.qa import KnowledgeRetriever
from app.tools.distance import get_distance as default_get_distance
from app.tools.pricing import (
    calculate_price,
    check_restricted_goods,
    check_service_location,
    resolve_vehicle_type,
    suggest_vehicle_for_weight,
)

SLOT_ORDER = [
    "pickup_location",
    "delivery_location",
    "goods_type",
    "weight_tons",
    "vehicle_type",
    "preferred_pickup_date",
]

YES_WORDS = {"yes", "yeah", "yep", "sure", "ok", "okay", "proceed", "confirm", "book", "go ahead", "please", "fine", "correct"}
NO_WORDS = {"no", "nope", "cancel", "stop", "don't", "do not", "not now", "never mind"}


class VoiceTurnState(TypedDict):
    """LangGraph state for a single turn of an inbound phone call."""

    call_sid: str
    customer_phone: str
    user_utterance: str
    session: Dict[str, Any]
    reply_text: str
    hangup: bool
    booking_record: Optional[Dict[str, Any]]


def _is_affirmative(text: str) -> bool:
    lower = text.strip().lower()
    if any(w in lower.split() for w in NO_WORDS):
        return False
    return any(w in lower for w in YES_WORDS)


def _is_negative(text: str) -> bool:
    lower = text.strip().lower()
    return any(w in lower.split() or w == lower for w in NO_WORDS)


def _extract_weight(text: str) -> Optional[float]:
    match = re.search(r"(\d+(?:\.\d+)?)", text)
    if match:
        val = float(match.group(1))
        if val > 0:
            return val
    return None


def _extract_slot_value(
    slot_name: str,
    utterance: str,
    llm: Optional[Any] = None,
    suggested_vehicle: Optional[str] = None,
) -> Any:
    """Extract a clean slot value from caller speech using LLM or deterministic fallback."""
    cleaned = utterance.strip()
    if not cleaned:
        return None

    if slot_name == "weight_tons":
        w = _extract_weight(cleaned)
        if w is not None:
            return w

    if slot_name == "vehicle_type":
        if suggested_vehicle and (
            _is_affirmative(cleaned)
            or any(k in cleaned.lower() for k in ("suggest", "recommend", "default", "same", "that"))
        ):
            return suggested_vehicle
        try:
            rule = resolve_vehicle_type(cleaned)
            return rule.vehicle_type
        except Exception:
            pass

    if llm is not None:
        try:
            prompt = (
                f"Extract ONLY the value for '{slot_name}' from this phone caller reply: '{cleaned}'. "
                "Return JSON: {\"value\": <extracted value or null>}. No extra text."
            )
            resp = llm.invoke([SystemMessage(content="You extract phone call booking fields."), HumanMessage(content=prompt)])
            raw = resp.content if hasattr(resp, "content") else str(resp)
            match = re.search(r"\{.*\}", raw, flags=re.S)
            if match:
                data = json.loads(match.group(0))
                val = data.get("value")
                if val is not None and str(val).strip():
                    if slot_name == "weight_tons":
                        return float(val)
                    return str(val).strip()
        except Exception:
            pass

    # Clean deterministic fallback for city / goods / date
    cleaned_val = re.sub(
        r"^(?:it is|its|from|to|around|about|on|for|we have|i want|pickup is|delivery is|date is)\s+",
        "",
        cleaned,
        flags=re.I,
    ).strip(" .,!?")
    return cleaned_val or cleaned


def _initial_session(call_sid: str, customer_phone: str) -> Dict[str, Any]:
    return {
        "call_sid": call_sid,
        "customer_phone": customer_phone,
        "stage": "collecting",
        "current_slot": "pickup_location",
        "slots": {
            "pickup_location": None,
            "delivery_location": None,
            "goods_type": None,
            "weight_tons": None,
            "vehicle_type": None,
            "preferred_pickup_date": None,
        },
        "suggested_vehicle": None,
        "distance_result": None,
        "price_result": None,
        "rag_context_used": [],
        "enquiry_type": "standard_quote",
        "notes": "",
    }


def _question_for_slot(slot_name: str, session: Dict[str, Any]) -> str:
    slots = session["slots"]
    if slot_name == "pickup_location":
        return "First, what is your pickup location?"
    if slot_name == "delivery_location":
        return f"Got it, pickup from {slots['pickup_location']}. What is your delivery location?"
    if slot_name == "goods_type":
        return "Thank you. What type of goods are you transporting?"
    if slot_name == "weight_tons":
        return f"Understood, {slots['goods_type']}. What is the approximate weight in tons?"
    if slot_name == "vehicle_type":
        suggested = session.get("suggested_vehicle")
        if suggested:
            return (
                f"For {slots['weight_tons']} tons of {slots['goods_type']}, I recommend our {suggested}. "
                "Would you like to go with this vehicle, or do you prefer another vehicle type?"
            )
        return "What type of vehicle do you need, or would you like me to recommend one?"
    if slot_name == "preferred_pickup_date":
        return "And what is your preferred pickup date?"
    return "Could you please repeat that detail?"


class VoiceBookingAgent:
    """Stateful LangGraph phone call booking agent."""

    def __init__(
        self,
        store: Optional[BookingStore] = None,
        retriever: Optional[KnowledgeRetriever] = None,
        distance_fn: Callable[[str, str], Dict[str, Any]] = default_get_distance,
        llm: Optional[Any] = None,
        use_llm_extraction: bool = True,
    ) -> None:
        self.store = store or BookingStore()
        self.retriever = retriever or KnowledgeRetriever()
        self.distance_fn = distance_fn
        self.llm = llm
        self.use_llm_extraction = use_llm_extraction
        self._graph = self._build_graph()

    def _get_llm_if_available(self) -> Optional[Any]:
        if self.llm is not None:
            return self.llm
        if not self.use_llm_extraction:
            return None
        settings = get_settings()
        if not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here":
            return None
        return ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=0.0,
        )

    def start_call(self, call_sid: str, customer_phone: str = "") -> Dict[str, Any]:
        """Initialize a new inbound call and return the AI assistant greeting."""
        session = _initial_session(call_sid=call_sid, customer_phone=customer_phone)
        self.store.save_call_session(call_sid, session)
        greeting = (
            "Vanakkam! Welcome to SRK Transport. "
            "I am an AI assistant for our Tamil Nadu goods transport booking desk. "
            "I can help calculate an approximate estimate and submit a booking request for our team to confirm. "
            "First, what is your pickup location?"
        )
        return {
            "call_sid": call_sid,
            "reply_text": greeting,
            "hangup": False,
            "session": session,
            "booking_record": None,
        }

    def process_turn(
        self,
        call_sid: str,
        user_utterance: str,
        customer_phone: str = "",
    ) -> Dict[str, Any]:
        """Run one voice conversation turn through the LangGraph workflow."""
        session = self.store.get_call_session(call_sid)
        if session is None:
            session = _initial_session(call_sid=call_sid, customer_phone=customer_phone)

        result = self._graph.invoke(
            {
                "call_sid": call_sid,
                "customer_phone": customer_phone or session.get("customer_phone", ""),
                "user_utterance": user_utterance,
                "session": session,
                "reply_text": "",
                "hangup": False,
                "booking_record": None,
            }
        )
        self.store.save_call_session(call_sid, result["session"])
        return {
            "call_sid": call_sid,
            "reply_text": result["reply_text"],
            "hangup": result["hangup"],
            "session": result["session"],
            "booking_record": result.get("booking_record"),
        }

    def _build_graph(self):
        def process_input_node(state: VoiceTurnState) -> Dict[str, Any]:
            session = json.loads(json.dumps(state["session"]))
            utterance = (state.get("user_utterance") or "").strip()
            stage = session.get("stage", "collecting")
            active_llm = self._get_llm_if_available()

            if not utterance:
                if stage == "collecting":
                    return {
                        "session": session,
                        "reply_text": f"I didn't catch that. {_question_for_slot(session['current_slot'], session)}",
                        "hangup": False,
                    }
                return {
                    "session": session,
                    "reply_text": "Could you please confirm with a yes or no?",
                    "hangup": False,
                }

            # Handle confirmation stages
            if stage in {"awaiting_callback_confirm", "awaiting_manual_quote_confirm", "awaiting_booking_confirm"}:
                if _is_affirmative(utterance):
                    slots = session["slots"]
                    dist = session.get("distance_result") or {}
                    price = session.get("price_result") or {}
                    record = self.store.create_booking(
                        call_sid=state["call_sid"],
                        customer_phone=state.get("customer_phone") or session.get("customer_phone", ""),
                        pickup_location=slots.get("pickup_location") or "",
                        delivery_location=slots.get("delivery_location") or "",
                        goods_type=slots.get("goods_type") or "",
                        weight_tons=slots.get("weight_tons"),
                        vehicle_type=slots.get("vehicle_type") or "",
                        preferred_pickup_date=slots.get("preferred_pickup_date") or "",
                        distance_km=dist.get("distance_km"),
                        duration_text=dist.get("duration_text", ""),
                        approx_price_inr=price.get("total_approximate_price"),
                        enquiry_type=session.get("enquiry_type", "standard_quote"),
                        notes=session.get("notes", ""),
                    )
                    session["stage"] = "completed"
                    return {
                        "session": session,
                        "booking_record": record,
                        "hangup": True,
                        "reply_text": (
                            f"Thank you! I have saved your request with reference {record['reference_code']} "
                            "and status pending approval. Please remember I cannot confirm availability or a final price; "
                            "our operations team will call you back shortly. Have a great day!"
                        ),
                    }
                if _is_negative(utterance):
                    session["stage"] = "closed"
                    return {
                        "session": session,
                        "hangup": True,
                        "reply_text": "No problem at all. Thank you for calling SRK Transport. Goodbye!",
                    }
                return {
                    "session": session,
                    "hangup": False,
                    "reply_text": "Sorry, please say yes if you want our team to call you back, or no to cancel.",
                }

            # Slot collection stage (one question at a time)
            current_slot = session["current_slot"]
            extracted = _extract_slot_value(
                current_slot,
                utterance,
                llm=active_llm,
                suggested_vehicle=session.get("suggested_vehicle"),
            )
            if extracted is None:
                return {
                    "session": session,
                    "hangup": False,
                    "reply_text": f"Sorry, I couldn't understand that. {_question_for_slot(current_slot, session)}",
                }

            if current_slot == "vehicle_type":
                try:
                    resolved = resolve_vehicle_type(str(extracted))
                    extracted = resolved.vehicle_type
                except Exception:
                    return {
                        "session": session,
                        "hangup": False,
                        "reply_text": (
                            "I didn't recognize that vehicle type. "
                            f"We have Tata Ace, Pickup 8ft, Eicher 14ft, Eicher 17ft, 10-Ton Truck, "
                            "16-Ton Taurus, or 25-Ton Trailer. Which one would you like?"
                        ),
                    }

            session["slots"][current_slot] = extracted

            # Guard 1: Check service area once both pickup & delivery are known
            if current_slot == "delivery_location":
                pickup = session["slots"]["pickup_location"]
                delivery = session["slots"]["delivery_location"]
                coverage = check_service_location(pickup, delivery)
                if not coverage["served"]:
                    session["stage"] = "awaiting_callback_confirm"
                    session["enquiry_type"] = "out_of_service_callback"
                    session["notes"] = f"Out-of-service route requested: {pickup} to {delivery}"
                    return {
                        "session": session,
                        "hangup": False,
                        "reply_text": (
                            f"Sorry, we do not serve {pickup} to {delivery} yet, as we currently operate "
                            "only within Tamil Nadu. Would you like our team to call you back to check partner options?"
                        ),
                    }

            # Guard 2: Check restricted goods immediately
            if current_slot == "goods_type":
                restricted = check_restricted_goods(str(extracted))
                if restricted["restricted"]:
                    session["stage"] = "closed"
                    return {
                        "session": session,
                        "hangup": True,
                        "reply_text": (
                            f"Sorry, we cannot transport {extracted}. {restricted['reason']} "
                            "Thank you for calling SRK Transport."
                        ),
                    }

            # Guard 3: Check overweight (>25 tons) and compute suggested vehicle
            if current_slot == "weight_tons":
                weight_val = float(extracted)
                suggestion = suggest_vehicle_for_weight(
                    weight_val,
                    goods_type=str(session["slots"].get("goods_type") or ""),
                )
                if suggestion.get("overweight"):
                    session["stage"] = "awaiting_manual_quote_confirm"
                    session["enquiry_type"] = "manual_quote_overweight"
                    session["notes"] = f"Overweight shipment: {weight_val} tons (> 25 tons max single vehicle)"
                    return {
                        "session": session,
                        "hangup": False,
                        "reply_text": (
                            f"Your load of {weight_val} tons is above our largest 25-ton vehicle capacity. "
                            "We need to send this to our team for a manual quotation. "
                            "Would you like me to log a callback request for our team?"
                        ),
                    }
                session["suggested_vehicle"] = suggestion["suggested_vehicle"]

            # Advance to next missing slot
            idx = SLOT_ORDER.index(current_slot)
            if idx + 1 < len(SLOT_ORDER):
                next_slot = SLOT_ORDER[idx + 1]
                session["current_slot"] = next_slot
                return {
                    "session": session,
                    "hangup": False,
                    "reply_text": _question_for_slot(next_slot, session),
                }

            # All 6 details collected -> run tools (distance + RAG + calculate_price)
            session["stage"] = "ready_for_quote"
            return {"session": session, "hangup": False}

        def route_after_input(state: VoiceTurnState) -> str:
            if state["session"].get("stage") == "ready_for_quote":
                return "calculate_quote"
            return END

        def calculate_quote_node(state: VoiceTurnState) -> Dict[str, Any]:
            session = json.loads(json.dumps(state["session"]))
            slots = session["slots"]
            pickup = slots["pickup_location"]
            delivery = slots["delivery_location"]
            vehicle = slots["vehicle_type"]

            try:
                dist = self.distance_fn(pickup, delivery)
            except Exception as exc:
                session["stage"] = "awaiting_callback_confirm"
                session["enquiry_type"] = "distance_lookup_fallback"
                session["notes"] = f"Distance lookup error for {pickup} -> {delivery}: {exc}"
                return {
                    "session": session,
                    "hangup": False,
                    "reply_text": (
                        f"I could not verify the exact driving distance from {pickup} to {delivery} right now. "
                        "Would you like our team to call you back with a manual quote?"
                    ),
                }

            # Double-check geocoded states
            coverage = check_service_location(
                pickup,
                delivery,
                pickup_state=dist.get("pickup_state", ""),
                delivery_state=dist.get("delivery_state", ""),
            )
            if not coverage["served"]:
                session["stage"] = "awaiting_callback_confirm"
                session["enquiry_type"] = "out_of_service_callback"
                session["notes"] = f"Out-of-service geocoded route: {pickup} ({dist.get('pickup_state')}) to {delivery} ({dist.get('delivery_state')})"
                return {
                    "session": session,
                    "hangup": False,
                    "reply_text": (
                        f"Sorry, we do not serve {pickup} to {delivery} yet, as it is outside our Tamil Nadu network. "
                        "Would you like a callback from our team?"
                    ),
                }

            # Retrieve pricing rules with RAG
            rag_hits = self.retriever.retrieve(
                f"pricing rate minimum charge loading unloading toll for {vehicle}",
                top_k=4,
            )
            session["rag_context_used"] = [
                {"source": h["source"], "section": h["section"]} for h in rag_hits
            ]

            price = calculate_price(dist["distance_km"], vehicle)
            session["distance_result"] = dist
            session["price_result"] = price
            session["stage"] = "awaiting_booking_confirm"

            reply = (
                f"Thank you! For {slots['weight_tons']} tons of {slots['goods_type']} from {pickup} to {delivery} "
                f"on {slots['preferred_pickup_date']}: the driving distance is {dist['distance_km']} kilometres "
                f"(about {dist['duration_text']}). "
                f"The selected vehicle is {price['vehicle_type']}, and the approximate estimated cost is "
                f"Rupees {price['total_approximate_price']:,.0f}, which includes base freight, loading, unloading, "
                "and estimated toll charges. "
                "Please note this is only an approximate price, and I cannot confirm vehicle availability or a final price. "
                "Would you like me to save this booking request so our team can call you back?"
            )
            return {
                "session": session,
                "hangup": False,
                "reply_text": reply,
            }

        graph = StateGraph(VoiceTurnState)
        graph.add_node("process_input", process_input_node)
        graph.add_node("calculate_quote", calculate_quote_node)
        graph.add_edge(START, "process_input")
        graph.add_conditional_edges(
            "process_input",
            route_after_input,
            {"calculate_quote": "calculate_quote", END: END},
        )
        graph.add_edge("calculate_quote", END)
        return graph.compile()
