"""
AI-Based Booking Recommendation PoC
=====================================
Demonstrates a RAG-based approach to generate travel booking
recommendations grounded in historical data, with confidence
scoring and hallucination guardrails.

Stack: FAISS (vector store), sentence-transformers (embeddings),
       OpenAI GPT-4 (generation), Pydantic (output validation)
"""

import json
import numpy as np
import faiss
from pydantic import BaseModel, field_validator
from sentence_transformers import SentenceTransformer
from openai import OpenAI

# ---------- Configuration ----------
EMBED_MODEL = "all-MiniLM-L6-v2"
LLM_MODEL = "gpt-4"
CONFIDENCE_AUTO_APPROVE = 0.85
CONFIDENCE_REVIEW_THRESHOLD = 0.60
TOP_K = 5

# ---------- Data Models ----------
class BookingRecord(BaseModel):
    id: str
    destination: str
    hotel: str
    price_usd: float
    duration_nights: int
    category: str          # business | leisure | group
    rating: float

class Recommendation(BaseModel):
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

# ---------- Sample Historical Data ----------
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
]


class BookingRecommender:
    """RAG-based booking recommendation engine with hallucination guardrails."""

    def __init__(self, bookings: list[BookingRecord]):
        self.bookings = bookings
        self.embedder = SentenceTransformer(EMBED_MODEL)
        self.client = OpenAI()
        self.index, self.texts = self._build_index()

    def _booking_to_text(self, b: BookingRecord) -> str:
        return (
            f"{b.destination} | {b.hotel} | ${b.price_usd}/night | "
            f"{b.duration_nights} nights | {b.category} | Rating: {b.rating}"
        )

    def _build_index(self) -> tuple[faiss.IndexFlatIP, list[str]]:
        """Embed all bookings and build a FAISS inner-product index."""
        texts = [self._booking_to_text(b) for b in self.bookings]
        embeddings = self.embedder.encode(texts, normalize_embeddings=True)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings.astype("float32"))
        return index, texts

    def _retrieve(self, query: str, top_k: int = TOP_K) -> tuple[list[str], float]:
        """Retrieve top-k similar bookings; return texts + avg similarity."""
        q_emb = self.embedder.encode([query], normalize_embeddings=True)
        scores, indices = self.index.search(q_emb.astype("float32"), top_k)
        results = [self.texts[i] for i in indices[0] if i < len(self.texts)]
        avg_similarity = float(np.mean(scores[0][:len(results)]))
        return results, avg_similarity

    def _generate(self, query: str, context: list[str]) -> dict:
        """Call LLM with grounding prompt to generate a recommendation."""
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
        response = self.client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            response_format={"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content)

    def _validate_against_context(self, rec: dict, context: list[str]) -> bool:
        """Post-generation hallucination check: verify hotel exists in context."""
        hotel = rec.get("hotel", "").lower()
        return any(hotel in c.lower() for c in context)

    def _compute_confidence(self, retrieval_sim: float, llm_conf: float,
                            passes_validation: bool) -> float:
        """Composite confidence = weighted blend of retrieval + LLM + validation."""
        validation_score = 1.0 if passes_validation else 0.0
        return (0.4 * retrieval_sim) + (0.3 * llm_conf) + (0.3 * validation_score)

    def recommend(self, query: str) -> dict:
        """End-to-end recommendation pipeline."""
        # Step 1: Retrieve
        context, retrieval_sim = self._retrieve(query)

        # Step 2: Generate
        raw_output = self._generate(query, context)

        # Step 3: Validate (hallucination guard)
        passes_validation = self._validate_against_context(raw_output, context)

        # Step 4: Confidence scoring
        llm_confidence = float(raw_output.get("confidence", 0.5))
        final_confidence = self._compute_confidence(
            retrieval_sim, llm_confidence, passes_validation
        )

        # Step 5: Build validated recommendation
        try:
            recommendation = Recommendation(
                destination=raw_output.get("destination", "Unknown"),
                hotel=raw_output.get("hotel", "Unknown"),
                price_usd=float(raw_output.get("price_usd", 0)),
                reason=raw_output.get("reason", ""),
                confidence=round(final_confidence, 3),
            )
        except Exception as e:
            return {
                "status": "REJECTED",
                "reason": f"Validation failed: {e}",
                "action": "ROUTE_TO_HUMAN",
            }

        # Step 6: Route based on confidence
        if final_confidence >= CONFIDENCE_AUTO_APPROVE:
            status = "AUTO_APPROVED"
            action = "DELIVER_TO_USER"
        elif final_confidence >= CONFIDENCE_REVIEW_THRESHOLD:
            status = "NEEDS_REVIEW"
            action = "ROUTE_TO_HUMAN"
        else:
            status = "LOW_CONFIDENCE"
            action = "ROUTE_TO_HUMAN"

        if not passes_validation:
            status = "HALLUCINATION_DETECTED"
            action = "ROUTE_TO_HUMAN"

        return {
            "status": status,
            "action": action,
            "recommendation": recommendation.model_dump(),
            "retrieval_similarity": round(retrieval_sim, 3),
            "passes_hallucination_check": passes_validation,
        }


# ---------- Demo ----------
if __name__ == "__main__":
    engine = BookingRecommender(HISTORICAL_BOOKINGS)

    queries = [
        "I need a business hotel in Singapore for 3 nights, budget under $400",
        "Luxury beach resort in Bali for a week",
        "Cheap hotel in Antarctica for a conference",  # edge case: no match
    ]

    for q in queries:
        print(f"\n{'='*60}")
        print(f"QUERY: {q}")
        print(f"{'='*60}")
        result = engine.recommend(q)
        print(json.dumps(result, indent=2))
