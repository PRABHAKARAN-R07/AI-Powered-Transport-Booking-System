"""Phase 3 tests: Twilio voice webhook flow, one-question-at-a-time LangGraph agent, STT/TTS, and admin review."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from fastapi.testclient import TestClient

from app.agent.voice_agent import VoiceBookingAgent
from app.db.bookings import BookingStore
from app.main import create_app
from app.rag.ingest import ingest_documents
from app.rag.qa import KnowledgeRetriever
from app.voice.tts import build_twiml_response


def _fake_distance(pickup: str, delivery: str) -> Dict[str, Any]:
    return {
        "pickup": pickup,
        "delivery": delivery,
        "pickup_display": f"{pickup}, Tamil Nadu, India",
        "delivery_display": f"{delivery}, Tamil Nadu, India",
        "pickup_state": "Tamil Nadu",
        "delivery_state": "Tamil Nadu",
        "distance_km": 506.4,
        "duration_minutes": 530.0,
        "duration_text": "8 hrs 50 mins",
        "source": "OpenStreetMap Nominatim + OSRM",
    }


def _build_test_client(tmp_path: Path) -> tuple[TestClient, BookingStore]:
    docs_dir = Path(__file__).resolve().parent.parent / "documents"
    chroma_dir = tmp_path / "chroma_p3"
    db_path = tmp_path / "transport_p3.db"
    ingest_documents(
        documents_dir=docs_dir,
        persist_dir=chroma_dir,
        collection_name="p3_test",
        reset=True,
    )
    retriever = KnowledgeRetriever(
        persist_dir=chroma_dir,
        documents_dir=docs_dir,
        collection_name="p3_test",
    )
    store = BookingStore(db_path=db_path)
    voice_agent = VoiceBookingAgent(
        store=store,
        retriever=retriever,
        distance_fn=_fake_distance,
        use_llm_extraction=False,
    )

    def fake_stt(audio_bytes: bytes, filename: str) -> str:
        return "Coimbatore"

    app = create_app(
        voice_agent=voice_agent,
        booking_store=store,
        stt_fn=fake_stt,
        enable_tts_audio=False,
    )
    return TestClient(app), store


def test_twilio_inbound_and_full_sequential_booking_flow(tmp_path: Path):
    client, store = _build_test_client(tmp_path)

    # 1. Inbound greeting says it is an AI assistant and asks pickup location
    inbound = client.post("/voice/inbound", data={"CallSid": "CA1001", "From": "+919876543210"})
    assert inbound.status_code == 200
    assert "application/xml" in inbound.headers["content-type"]
    assert 'language="en-IN"' in inbound.text
    assert "ai assistant" in inbound.text.lower()
    assert "pickup location" in inbound.text.lower()

    # 2. Pickup -> asks delivery
    t1 = client.post("/voice/gather", data={"CallSid": "CA1001", "SpeechResult": "Coimbatore", "From": "+919876543210"})
    assert "delivery location" in t1.text.lower()

    # 3. Delivery -> asks goods type
    t2 = client.post("/voice/gather", data={"CallSid": "CA1001", "SpeechResult": "Chennai"})
    assert "type of goods" in t2.text.lower()

    # 4. Goods -> asks weight in tons
    t3 = client.post("/voice/gather", data={"CallSid": "CA1001", "SpeechResult": "garments"})
    assert "weight in tons" in t3.text.lower()

    # 5. Weight -> recommends 10-Ton Truck and asks vehicle confirmation
    t4 = client.post("/voice/gather", data={"CallSid": "CA1001", "SpeechResult": "10 tons"})
    assert "10-Ton Truck (Closed Container)" in t4.text

    # 6. Vehicle confirmation -> asks preferred pickup date
    t5 = client.post("/voice/gather", data={"CallSid": "CA1001", "SpeechResult": "Yes, go with that"})
    assert "preferred pickup date" in t5.text.lower()

    # 7. Pickup date -> calls distance + RAG + calculate_price and reads approximate quote
    t6 = client.post("/voice/gather", data={"CallSid": "CA1001", "SpeechResult": "Next Monday"})
    assert "506.4 kilometres" in t6.text
    assert "10-Ton Truck (Closed Container)" in t6.text
    assert "approximate" in t6.text.lower()
    assert "cannot confirm vehicle availability or a final price" in t6.text.lower()

    # 8. Customer confirms -> saves pending approval booking and hangs up
    t7 = client.post("/voice/gather", data={"CallSid": "CA1001", "SpeechResult": "Yes, proceed"})
    assert "pending approval" in t7.text.lower()
    assert "<Hangup/>" in t7.text

    bookings = store.list_bookings()
    assert len(bookings) == 1
    b = bookings[0]
    assert b["status"] == "pending approval"
    assert b["pickup_location"] == "Coimbatore"
    assert b["delivery_location"] == "Chennai"
    assert b["goods_type"] == "garments"
    assert b["weight_tons"] == 10.0
    assert b["vehicle_type"] == "10-Ton Truck (Closed Container)"
    assert b["preferred_pickup_date"] == "Next Monday"
    assert b["distance_km"] == 506.4
    assert b["approx_price_inr"] == round(506.4 * 45 + 1500 + 1500 + round(506.4 * 3.0, 2), 2)


def test_out_of_service_route_callback_and_overweight_manual_quote(tmp_path: Path):
    client, store = _build_test_client(tmp_path)

    # Out-of-service route: Chennai -> Kanpur
    client.post("/voice/inbound", data={"CallSid": "CA2001", "From": "+919000000001"})
    client.post("/voice/gather", data={"CallSid": "CA2001", "SpeechResult": "Chennai"})
    oos = client.post("/voice/gather", data={"CallSid": "CA2001", "SpeechResult": "Kanpur"})
    assert "do not serve" in oos.text.lower()
    assert "call you back" in oos.text.lower()

    cb = client.post("/voice/gather", data={"CallSid": "CA2001", "SpeechResult": "Yes please"})
    assert "pending approval" in cb.text.lower()

    # Overweight (>25 tons) -> manual quotation
    client.post("/voice/inbound", data={"CallSid": "CA2002", "From": "+919000000002"})
    client.post("/voice/gather", data={"CallSid": "CA2002", "SpeechResult": "Salem"})
    client.post("/voice/gather", data={"CallSid": "CA2002", "SpeechResult": "Chennai"})
    client.post("/voice/gather", data={"CallSid": "CA2002", "SpeechResult": "steel coils"})
    ov = client.post("/voice/gather", data={"CallSid": "CA2002", "SpeechResult": "32 tons"})
    assert "manual quotation" in ov.text.lower()

    ov_confirm = client.post("/voice/gather", data={"CallSid": "CA2002", "SpeechResult": "Yes"})
    assert "pending approval" in ov_confirm.text.lower()

    all_bookings = store.list_bookings()
    types = {b["enquiry_type"]: b["status"] for b in all_bookings}
    assert types["out_of_service_callback"] == "pending approval"
    assert types["manual_quote_overweight"] == "pending approval"


def test_restricted_goods_rejected_on_voice_call(tmp_path: Path):
    client, store = _build_test_client(tmp_path)
    client.post("/voice/inbound", data={"CallSid": "CA3001"})
    client.post("/voice/gather", data={"CallSid": "CA3001", "SpeechResult": "Sivakasi"})
    client.post("/voice/gather", data={"CallSid": "CA3001", "SpeechResult": "Madurai"})
    res = client.post("/voice/gather", data={"CallSid": "CA3001", "SpeechResult": "fireworks"})
    assert "cannot transport" in res.text.lower()
    assert "<Hangup/>" in res.text
    assert store.list_bookings() == []


def test_audio_stt_simulator_and_admin_approve_reject(tmp_path: Path):
    client, store = _build_test_client(tmp_path)

    # Voice simulator JSON start + audio upload
    start = client.post("/api/voice/start", json={"customer_phone": "+919111111111"})
    assert start.status_code == 200
    call_sid = start.json()["call_sid"]

    audio_res = client.post(
        "/api/voice/audio",
        data={"call_sid": call_sid, "customer_phone": "+919111111111"},
        files={"audio": ("caller.wav", b"RIFF0000WAVE", "audio/wav")},
    )
    assert audio_res.status_code == 200
    assert audio_res.json()["transcript"] == "Coimbatore"
    assert "delivery location" in audio_res.json()["reply_text"].lower()

    # TwiML helper check
    twiml = build_twiml_response("Vanakkam", expect_input=True)
    assert 'language="en-IN"' in twiml

    # Create two bookings and test Admin UI + Approve/Reject APIs
    b1 = store.create_booking(
        pickup_location="Coimbatore",
        delivery_location="Chennai",
        goods_type="garments",
        weight_tons=10.0,
        vehicle_type="10-Ton Truck (Closed Container)",
        preferred_pickup_date="2026-12-10",
        distance_km=506.4,
        approx_price_inr=27307.2,
    )
    b2 = store.create_booking(
        pickup_location="Madurai",
        delivery_location="Salem",
        goods_type="textiles",
        weight_tons=4.0,
        vehicle_type="Eicher 14ft (Light Truck)",
        preferred_pickup_date="2026-12-11",
        distance_km=235.0,
        approx_price_inr=10177.5,
    )

    admin_page = client.get("/admin")
    assert admin_page.status_code == 200
    assert "Admin Enquiry & Booking Review" in admin_page.text

    listed = client.get("/api/bookings?status=pending%20approval")
    assert listed.status_code == 200
    assert listed.json()["count"] == 2

    app_res = client.post(f"/api/bookings/{b1['id']}/approve", json={"admin_notes": "Truck TN-37 assigned"})
    assert app_res.status_code == 200
    assert app_res.json()["status"] == "approved"

    rej_res = client.post(f"/api/bookings/{b2['id']}/reject", json={"admin_notes": "No slot available"})
    assert rej_res.status_code == 200
    assert rej_res.json()["status"] == "rejected"
