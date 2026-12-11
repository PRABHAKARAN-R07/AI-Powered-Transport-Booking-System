"""FastAPI entrypoint for the AI Transport Booking Agent (Phases 1, 2 & 3)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import uuid

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from app.agent.booking_agent import TransportAgentService
from app.agent.voice_agent import VoiceBookingAgent
from app.config import get_settings
from app.db.bookings import BookingStore
from app.rag.ingest import ingest_documents
from app.rag.qa import KnowledgeRetriever, RAGService
from app.tools.distance import get_distance
from app.tools.pricing import calculate_price, sync_rate_cards_to_db
from app.voice.stt import transcribe_audio_bytes
from app.voice.tts import AUDIO_CACHE, build_twiml_response, synthesize_and_cache

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


class ChatRequest(BaseModel):
    """Payload for the chat / agent endpoint."""

    message: str = Field(..., min_length=1, description="Customer question or transport request")
    session_id: Optional[str] = Field(default=None, description="Optional chat session ID")
    top_k: int = Field(default=6, ge=1, le=10)


class SourceInfo(BaseModel):
    """Source document chunk metadata returned with an answer."""

    source: str
    section: str
    distance: float


class ChatResponse(BaseModel):
    """Response from the chat / booking agent endpoint."""

    answer: str
    sources: List[SourceInfo] = Field(default_factory=list)
    distance_result: Optional[Dict[str, Any]] = None
    vehicle_suggestion: Optional[Dict[str, Any]] = None
    price_result: Optional[Dict[str, Any]] = None
    service_check: Optional[Dict[str, Any]] = None
    restricted_check: Optional[Dict[str, Any]] = None


class PriceRequest(BaseModel):
    """Payload for deterministic price calculation endpoint."""

    distance_km: float = Field(..., gt=0)
    vehicle_type: str = Field(..., min_length=1)


class VoiceStartRequest(BaseModel):
    """Payload to start a simulated voice call session."""

    call_sid: Optional[str] = None
    customer_phone: str = ""


class VoiceTurnRequest(BaseModel):
    """Payload for a simulated voice call turn."""

    call_sid: str = Field(..., min_length=1)
    utterance: str = Field(default="")
    customer_phone: str = ""


class AdminActionRequest(BaseModel):
    """Optional notes when approving or rejecting an enquiry."""

    admin_notes: str = ""


def create_app(
    rag_service: Optional[RAGService] = None,
    agent_service: Optional[TransportAgentService] = None,
    voice_agent: Optional[VoiceBookingAgent] = None,
    booking_store: Optional[BookingStore] = None,
    stt_fn: Callable[[bytes, str], str] = transcribe_audio_bytes,
    enable_tts_audio: bool = True,
) -> FastAPI:
    """Application factory supporting dependency injection for tests."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        sync_rate_cards_to_db()
        yield

    app = FastAPI(
        title="AI Transport Booking Agent - Tamil Nadu",
        description="Goods transport RAG assistant, route pricing agent, and voice booking service.",
        version="0.3.0",
        lifespan=lifespan,
    )

    state: Dict[str, Any] = {
        "rag_service": rag_service,
        "agent_service": agent_service,
        "voice_agent": voice_agent,
        "booking_store": booking_store,
    }

    def get_store() -> BookingStore:
        if state["booking_store"] is None:
            state["booking_store"] = BookingStore()
        return state["booking_store"]

    def get_rag_service() -> RAGService:
        if state["rag_service"] is None:
            state["rag_service"] = RAGService(retriever=KnowledgeRetriever())
        return state["rag_service"]

    def get_agent_service() -> TransportAgentService:
        if state["agent_service"] is None:
            state["agent_service"] = TransportAgentService(retriever=KnowledgeRetriever())
        return state["agent_service"]

    def get_voice_agent() -> VoiceBookingAgent:
        if state["voice_agent"] is None:
            state["voice_agent"] = VoiceBookingAgent(
                store=get_store(),
                retriever=KnowledgeRetriever(),
            )
        return state["voice_agent"]

    async def _maybe_tts_url(request: Request, text: str) -> Optional[str]:
        if not enable_tts_audio:
            return None
        audio_id = await synthesize_and_cache(text)
        if not audio_id:
            return None
        settings = get_settings()
        base = settings.public_base_url or str(request.base_url).rstrip("/")
        # Use relative path for local simulator or full public URL for Twilio
        if "localhost" in base or "127.0.0.1" in base:
            return f"/voice/tts/{audio_id}.mp3"
        return f"{base}/voice/tts/{audio_id}.mp3"

    # ---------------- Pages ----------------

    @app.get("/", response_class=HTMLResponse)
    def chat_page() -> HTMLResponse:
        return HTMLResponse(content=(TEMPLATES_DIR / "chat.html").read_text(encoding="utf-8"))

    @app.get("/voice", response_class=HTMLResponse)
    def voice_page() -> HTMLResponse:
        return HTMLResponse(content=(TEMPLATES_DIR / "voice.html").read_text(encoding="utf-8"))

    @app.get("/admin", response_class=HTMLResponse)
    def admin_page() -> HTMLResponse:
        return HTMLResponse(content=(TEMPLATES_DIR / "admin.html").read_text(encoding="utf-8"))

    # ---------------- Health & RAG ----------------

    @app.get("/health")
    def health() -> Dict[str, Any]:
        settings = get_settings()
        service = get_rag_service()
        stats = service.retriever.stats()
        return {
            "status": "ok",
            "groq_configured": bool(
                settings.groq_api_key and settings.groq_api_key != "your_groq_api_key_here"
            ),
            "rag": stats,
        }

    @app.post("/api/rag/ingest")
    def run_ingest() -> Dict[str, Any]:
        summary = ingest_documents(reset=True)
        sync_rate_cards_to_db()
        state["rag_service"] = RAGService(retriever=KnowledgeRetriever())
        state["agent_service"] = TransportAgentService(retriever=KnowledgeRetriever())
        return summary

    @app.post("/api/rag/ask")
    def rag_ask(payload: ChatRequest) -> Dict[str, Any]:
        service = get_rag_service()
        try:
            return service.ask(payload.message, top_k=payload.top_k)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    # ---------------- Phase 2 Tools & Chat Agent ----------------

    @app.get("/api/tools/distance")
    def tool_distance(pickup: str, delivery: str) -> Dict[str, Any]:
        try:
            return get_distance(pickup=pickup, delivery=delivery)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"OSM distance error: {exc}") from exc

    @app.post("/api/tools/price")
    def tool_price(payload: PriceRequest) -> Dict[str, Any]:
        try:
            return calculate_price(
                distance_km=payload.distance_km,
                vehicle_type=payload.vehicle_type,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/chat", response_model=ChatResponse)
    def chat(payload: ChatRequest) -> ChatResponse:
        if state["agent_service"] is None and state["rag_service"] is not None:
            try:
                result = state["rag_service"].ask(payload.message, top_k=payload.top_k)
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
            return ChatResponse(
                answer=result["answer"],
                sources=[SourceInfo(**s) for s in result["sources"]],
            )

        agent = get_agent_service()
        try:
            result = agent.handle_message(payload.message)
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Agent error: {exc}") from exc

        return ChatResponse(
            answer=result["answer"],
            sources=[SourceInfo(**s) for s in result["sources"]],
            distance_result=result.get("distance_result"),
            vehicle_suggestion=result.get("vehicle_suggestion"),
            price_result=result.get("price_result"),
            service_check=result.get("service_check"),
            restricted_check=result.get("restricted_check"),
        )

    # ---------------- Phase 3 Twilio Voice Webhooks ----------------

    @app.api_route("/voice/inbound", methods=["GET", "POST"])
    async def twilio_inbound(
        request: Request,
        CallSid: str = Form(default=""),
        From: str = Form(default=""),
    ) -> Response:
        call_sid = CallSid or f"call-{uuid.uuid4().hex[:10]}"
        agent = get_voice_agent()
        turn = agent.start_call(call_sid=call_sid, customer_phone=From)
        audio_url = await _maybe_tts_url(request, turn["reply_text"])
        # For Twilio <Play>, require public http(s) URL; otherwise use TwiML en-IN <Say>
        twiml_audio = audio_url if (audio_url and audio_url.startswith("http")) else None
        twiml = build_twiml_response(
            message=turn["reply_text"],
            gather_action="/voice/gather",
            expect_input=True,
            audio_url=twiml_audio,
            hangup=False,
        )
        return Response(content=twiml, media_type="application/xml")

    @app.post("/voice/gather")
    async def twilio_gather(
        request: Request,
        CallSid: str = Form(default=""),
        SpeechResult: str = Form(default=""),
        From: str = Form(default=""),
    ) -> Response:
        call_sid = CallSid or f"call-{uuid.uuid4().hex[:10]}"
        agent = get_voice_agent()
        turn = agent.process_turn(
            call_sid=call_sid,
            user_utterance=SpeechResult,
            customer_phone=From,
        )
        audio_url = await _maybe_tts_url(request, turn["reply_text"])
        twiml_audio = audio_url if (audio_url and audio_url.startswith("http")) else None
        twiml = build_twiml_response(
            message=turn["reply_text"],
            gather_action="/voice/gather",
            expect_input=not turn["hangup"],
            audio_url=twiml_audio,
            hangup=turn["hangup"],
        )
        return Response(content=twiml, media_type="application/xml")

    @app.get("/voice/tts/{audio_id}.mp3")
    def get_tts_audio(audio_id: str) -> Response:
        data = AUDIO_CACHE.get(audio_id)
        if not data:
            raise HTTPException(status_code=404, detail="Audio clip not found or expired.")
        return Response(content=data, media_type="audio/mpeg")

    # ---------------- Phase 3 Voice Simulator JSON/Audio APIs ----------------

    @app.post("/api/voice/start")
    async def voice_start(request: Request, payload: VoiceStartRequest) -> Dict[str, Any]:
        call_sid = payload.call_sid or f"sim-{uuid.uuid4().hex[:10]}"
        agent = get_voice_agent()
        turn = agent.start_call(call_sid=call_sid, customer_phone=payload.customer_phone)
        audio_url = await _maybe_tts_url(request, turn["reply_text"])
        return {**turn, "audio_url": audio_url}

    @app.post("/api/voice/turn")
    async def voice_turn(request: Request, payload: VoiceTurnRequest) -> Dict[str, Any]:
        agent = get_voice_agent()
        turn = agent.process_turn(
            call_sid=payload.call_sid,
            user_utterance=payload.utterance,
            customer_phone=payload.customer_phone,
        )
        audio_url = await _maybe_tts_url(request, turn["reply_text"])
        return {**turn, "audio_url": audio_url}

    @app.post("/api/voice/audio")
    async def voice_audio_turn(
        request: Request,
        call_sid: str = Form(...),
        audio: UploadFile = File(...),
        customer_phone: str = Form(default=""),
    ) -> Dict[str, Any]:
        raw = await audio.read()
        try:
            transcript = stt_fn(raw, audio.filename or "caller.wav")
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"STT error: {exc}") from exc

        agent = get_voice_agent()
        turn = agent.process_turn(
            call_sid=call_sid,
            user_utterance=transcript,
            customer_phone=customer_phone,
        )
        audio_url = await _maybe_tts_url(request, turn["reply_text"])
        return {**turn, "transcript": transcript, "audio_url": audio_url}

    # ---------------- Phase 3 Admin Bookings APIs ----------------

    @app.get("/api/bookings")
    def list_bookings(status: Optional[str] = None) -> Dict[str, Any]:
        items = get_store().list_bookings(status=status or None)
        return {"bookings": items, "count": len(items)}

    @app.post("/api/bookings/{booking_id}/approve")
    def approve_booking(booking_id: int, payload: Optional[AdminActionRequest] = None) -> Dict[str, Any]:
        updated = get_store().update_booking_status(
            booking_id,
            status="approved",
            admin_notes=payload.admin_notes if payload else "",
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Booking not found.")
        return updated

    @app.post("/api/bookings/{booking_id}/reject")
    def reject_booking(booking_id: int, payload: Optional[AdminActionRequest] = None) -> Dict[str, Any]:
        updated = get_store().update_booking_status(
            booking_id,
            status="rejected",
            admin_notes=payload.admin_notes if payload else "",
        )
        if not updated:
            raise HTTPException(status_code=404, detail="Booking not found.")
        return updated

    return app


app = create_app()
