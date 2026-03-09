"""
FastAPI Backend — AI Booking Recommendation Service
=====================================================
Wraps the RAG-based BookingRecommender with REST endpoints.
Run: uvicorn main:app --reload --port 8000
"""

from __future__ import annotations
import json
import time
import uuid
from datetime import datetime
from enum import Enum

import numpy as np
import faiss
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import types
import os
from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────
EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "gemini-2.5-flash"
CONFIDENCE_AUTO_APPROVE = 0.85
CONFIDENCE_REVIEW_THRESHOLD = 0.60
TOP_K = 5

# ──────────────────────────────────────────────
# Data Models
# ──────────────────────────────────────────────

class BookingCategory(str, Enum):
    business = "business"
    leisure = "leisure"
    group = "group"


class BookingRecord(BaseModel):
    id: str
    destination: str
    hotel: str
    price_usd: float
    duration_nights: int
    category: str
    rating: float


class RecommendationResult(BaseModel):
    destination: str
    hotel: str
    price_usd: float
    reason: str
    confidence: float

    @field_validator("destination", "hotel")
    @classmethod
    def must_not_be_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Field must not be empty")
        return v


class RecommendRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=500, examples=[
        "Business hotel in Singapore for 3 nights under $400"
    ])


class RecommendResponse(BaseModel):
    id: str
    timestamp: str
    query: str
    status: str
    action: str
    recommendation: dict | None = None
    retrieval_similarity: float | None = None
    passes_hallucination_check: bool | None = None
    latency_ms: float
    pipeline_steps: list[dict]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    bookings_indexed: int
    uptime_seconds: float


class ReviewAction(str, Enum):
    approve = "approve"
    reject = "reject"


class ReviewRequest(BaseModel):
    recommendation_id: str
    action: ReviewAction
    reviewer_notes: str = ""


# ──────────────────────────────────────────────
# Sample Data
# ──────────────────────────────────────────────
HISTORICAL_BOOKINGS = [
    BookingRecord(id="B001", destination="Singapore", hotel="Marina Bay Sands",
                  price_usd=320, duration_nights=3, category="business", rating=4.8),
    BookingRecord(id="B002", destination="Bangkok", hotel="Mandarin Oriental",
                  price_usd=250, duration_nights=4, category="leisure", rating=4.7),
    BookingRecord(id="B003", destination="Tokyo", hotel="Park Hyatt",
                  price_usd=450, duration_nights=5, category="business", rating=4.9),
    BookingRecord(id="B004", destination="Bali", hotel="Four Seasons Jimbaran",
                  price_usd=380, duration_nights=7, category="leisure", rating=4.8),
    BookingRecord(id="B005", destination="Sydney", hotel="Shangri-La",
                  price_usd=290, duration_nights=3, category="business", rating=4.6),
    BookingRecord(id="B006", destination="Ho Chi Minh City", hotel="Reverie Saigon",
                  price_usd=180, duration_nights=2, category="business", rating=4.5),
    BookingRecord(id="B007", destination="Dubai", hotel="Burj Al Arab",
                  price_usd=900, duration_nights=4, category="leisure", rating=4.9),
    BookingRecord(id="B008", destination="Singapore", hotel="Raffles Hotel",
                  price_usd=400, duration_nights=2, category="business", rating=4.9),
    BookingRecord(id="B009", destination="London", hotel="The Savoy",
                  price_usd=550, duration_nights=4, category="business", rating=4.8),
    BookingRecord(id="B010", destination="Phuket", hotel="Amanpuri",
                  price_usd=420, duration_nights=5, category="leisure", rating=4.7),
    BookingRecord(id="B011", destination="Seoul", hotel="Four Seasons Seoul",
                  price_usd=360, duration_nights=3, category="business", rating=4.7),
    BookingRecord(id="B012", destination="Maldives", hotel="Soneva Fushi",
                  price_usd=850, duration_nights=6, category="leisure", rating=4.9),
]


# ──────────────────────────────────────────────
# Recommendation Engine
# ──────────────────────────────────────────────

class BookingRecommender:
    """RAG-based booking recommendation engine with hallucination guardrails."""

    def __init__(self, bookings: list[BookingRecord]):
        self.bookings = bookings
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.client = genai.Client()
        self.index, self.texts = self._build_index()

    def _booking_to_text(self, b: BookingRecord) -> str:
        return (
            f"{b.destination} | {b.hotel} | ${b.price_usd}/night | "
            f"{b.duration_nights} nights | {b.category} | Rating: {b.rating}"
        )

    def _build_index(self) -> tuple[faiss.IndexFlatIP, list[str]]:
        texts = [self._booking_to_text(b) for b in self.bookings]
        embeddings = self.embedder.encode(texts, normalize_embeddings=True)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings.astype("float32"))
        return index, texts

    def _retrieve(self, query: str, top_k: int = TOP_K) -> tuple[list[str], list[float], float]:
        q_emb = self.embedder.encode([query], normalize_embeddings=True)
        scores, indices = self.index.search(q_emb.astype("float32"), top_k)
        results = []
        result_scores = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.texts):
                results.append(self.texts[idx])
                result_scores.append(float(scores[0][i]))
        avg_similarity = float(np.mean(result_scores)) if result_scores else 0.0
        return results, result_scores, avg_similarity

    def _generate(self, query: str, context: list[str]) -> dict:
        context_block = "\n".join(f"- {c}" for c in context)
        system_prompt = (
            "You are a travel booking assistant for an enterprise platform. "
            "STRICT RULES:\n"
            "1. ONLY recommend destinations and hotels that appear in the PROVIDED CONTEXT below.\n"
            "2. NEVER invent or hallucinate hotels, prices, or destinations.\n"
            "3. If no suitable match exists in the context, say 'No suitable match found'.\n"
            "4. Return VALID JSON with keys: destination, hotel, price_usd, reason, confidence (0-1).\n"
            "5. Set confidence based on how well the match fits the query.\n"
        )
        user_prompt = (
            f"CONTEXT (available bookings):\n{context_block}\n\n"
            f"USER REQUEST: {query}\n\n"
            "Respond with a single JSON object. No markdown, no explanation outside JSON."
        )
        response = self.client.models.generate_content(
            model=LLM_MODEL,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,
                response_mime_type="application/json",
            ),
        )
        return json.loads(response.text)

    def _validate_against_context(self, rec: dict, context: list[str]) -> bool:
        hotel = rec.get("hotel", "").lower()
        return any(hotel in c.lower() for c in context)

    def _compute_confidence(self, retrieval_sim: float, llm_conf: float,
                            passes_validation: bool) -> float:
        validation_score = 1.0 if passes_validation else 0.0
        return (0.4 * retrieval_sim) + (0.3 * llm_conf) + (0.3 * validation_score)

    def recommend(self, query: str) -> dict:
        steps = []

        # Step 1: Retrieve
        t0 = time.time()
        context, scores, retrieval_sim = self._retrieve(query)
        steps.append({
            "step": "retrieval",
            "duration_ms": round((time.time() - t0) * 1000, 1),
            "documents_retrieved": len(context),
            "avg_similarity": round(retrieval_sim, 3),
            "top_scores": [round(s, 3) for s in scores[:3]],
        })

        # Step 2: Generate
        t0 = time.time()
        raw_output = self._generate(query, context)
        steps.append({
            "step": "generation",
            "duration_ms": round((time.time() - t0) * 1000, 1),
            "model": LLM_MODEL,
        })

        # Step 3: Validate
        t0 = time.time()
        passes_validation = self._validate_against_context(raw_output, context)
        llm_confidence = float(raw_output.get("confidence", 0.5))
        final_confidence = self._compute_confidence(
            retrieval_sim, llm_confidence, passes_validation
        )
        steps.append({
            "step": "validation",
            "duration_ms": round((time.time() - t0) * 1000, 1),
            "passes_hallucination_check": passes_validation,
            "retrieval_confidence": round(retrieval_sim, 3),
            "llm_confidence": round(llm_confidence, 3),
            "final_confidence": round(final_confidence, 3),
        })

        # Step 4: Build result
        try:
            recommendation = RecommendationResult(
                destination=raw_output.get("destination", "Unknown"),
                hotel=raw_output.get("hotel", "Unknown"),
                price_usd=float(raw_output.get("price_usd", 0)),
                reason=raw_output.get("reason", ""),
                confidence=round(final_confidence, 3),
            )
        except Exception as e:
            return {
                "status": "REJECTED",
                "action": "ROUTE_TO_HUMAN",
                "recommendation": None,
                "retrieval_similarity": round(retrieval_sim, 3),
                "passes_hallucination_check": False,
                "pipeline_steps": steps,
                "reason": str(e),
            }

        # Step 5: Route
        if not passes_validation:
            status, action = "HALLUCINATION_DETECTED", "ROUTE_TO_HUMAN"
        elif final_confidence >= CONFIDENCE_AUTO_APPROVE:
            status, action = "AUTO_APPROVED", "DELIVER_TO_USER"
        elif final_confidence >= CONFIDENCE_REVIEW_THRESHOLD:
            status, action = "NEEDS_REVIEW", "ROUTE_TO_HUMAN"
        else:
            status, action = "LOW_CONFIDENCE", "ROUTE_TO_HUMAN"

        return {
            "status": status,
            "action": action,
            "recommendation": recommendation.model_dump(),
            "retrieval_similarity": round(retrieval_sim, 3),
            "passes_hallucination_check": passes_validation,
            "pipeline_steps": steps,
        }


# ──────────────────────────────────────────────
# FastAPI App
# ──────────────────────────────────────────────
app = FastAPI(
    title="AI Booking Recommender API",
    description="RAG-based travel booking recommendation engine with hallucination guardrails, "
                "confidence scoring, and Human-in-the-Loop routing.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
engine: BookingRecommender | None = None
start_time: float = time.time()
recommendation_history: list[dict] = []
review_log: list[dict] = []


@app.on_event("startup")
async def startup():
    global engine
    print("Loading embedding model and building index...")
    engine = BookingRecommender(HISTORICAL_BOOKINGS)
    print("Engine ready.")


# ──────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """System health check — model status, index size, uptime."""
    return HealthResponse(
        status="healthy" if engine else "initializing",
        model_loaded=engine is not None,
        bookings_indexed=len(HISTORICAL_BOOKINGS),
        uptime_seconds=round(time.time() - start_time, 1),
    )


@app.post("/recommend", response_model=RecommendResponse, tags=["Recommendations"])
async def get_recommendation(req: RecommendRequest):
    """
    Get an AI-powered booking recommendation.

    The pipeline: Embed query → Retrieve similar bookings → LLM generation
    → Hallucination validation → Confidence scoring → Routing decision.
    """
    if not engine:
        raise HTTPException(status_code=503, detail="Engine not ready")

    t_start = time.time()
    result = engine.recommend(req.query)
    latency = round((time.time() - t_start) * 1000, 1)

    rec_id = str(uuid.uuid4())[:8]
    response = RecommendResponse(
        id=rec_id,
        timestamp=datetime.utcnow().isoformat() + "Z",
        query=req.query,
        status=result["status"],
        action=result["action"],
        recommendation=result.get("recommendation"),
        retrieval_similarity=result.get("retrieval_similarity"),
        passes_hallucination_check=result.get("passes_hallucination_check"),
        latency_ms=latency,
        pipeline_steps=result.get("pipeline_steps", []),
    )

    recommendation_history.append(response.model_dump())
    return response


@app.get("/bookings", tags=["Data"])
async def list_bookings():
    """List all indexed booking records."""
    return {
        "count": len(HISTORICAL_BOOKINGS),
        "bookings": [b.model_dump() for b in HISTORICAL_BOOKINGS],
    }


@app.get("/history", tags=["Monitoring"])
async def get_history(limit: int = 20):
    """Get recent recommendation history for monitoring."""
    return {
        "count": len(recommendation_history),
        "recommendations": recommendation_history[-limit:][::-1],
    }


@app.post("/review", tags=["Human-in-the-Loop"])
async def submit_review(req: ReviewRequest):
    """Submit a human review decision for a flagged recommendation."""
    entry = {
        "recommendation_id": req.recommendation_id,
        "action": req.action.value,
        "reviewer_notes": req.reviewer_notes,
        "reviewed_at": datetime.utcnow().isoformat() + "Z",
    }
    review_log.append(entry)
    return {"message": f"Review recorded: {req.action.value}", "entry": entry}


@app.get("/reviews", tags=["Human-in-the-Loop"])
async def get_reviews(limit: int = 20):
    """Get recent human review decisions."""
    return {
        "count": len(review_log),
        "reviews": review_log[-limit:][::-1],
    }


@app.get("/metrics", tags=["Monitoring"])
async def get_metrics():
    """Get system metrics — confidence distribution, status counts, avg latency."""
    if not recommendation_history:
        return {"message": "No recommendations yet"}

    statuses = {}
    confidences = []
    latencies = []

    for rec in recommendation_history:
        statuses[rec["status"]] = statuses.get(rec["status"], 0) + 1
        if rec.get("recommendation") and rec["recommendation"].get("confidence"):
            confidences.append(rec["recommendation"]["confidence"])
        latencies.append(rec["latency_ms"])

    return {
        "total_recommendations": len(recommendation_history),
        "status_distribution": statuses,
        "confidence_stats": {
            "mean": round(np.mean(confidences), 3) if confidences else None,
            "min": round(min(confidences), 3) if confidences else None,
            "max": round(max(confidences), 3) if confidences else None,
        },
        "latency_stats": {
            "mean_ms": round(np.mean(latencies), 1),
            "p95_ms": round(np.percentile(latencies, 95), 1) if len(latencies) > 1 else latencies[0],
        },
        "hallucination_rate": round(
            statuses.get("HALLUCINATION_DETECTED", 0) / len(recommendation_history), 3
        ),
        "auto_approve_rate": round(
            statuses.get("AUTO_APPROVED", 0) / len(recommendation_history), 3
        ),
        "total_reviews": len(review_log),
    }
