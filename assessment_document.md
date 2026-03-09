# AI-Based Booking Recommendation System
## Technical Assessment — AI / ML Engineer | PhoenixDX

---

## 1. AI Workflow Architecture

### System Overview

The recommendation engine integrates into PhoenixDX's microservices ecosystem as a dedicated **.NET 8 Recommendation Service**, triggered by booking events via **Azure Service Bus** and serving the **React 18 frontend** through the API Gateway.

### Architecture Diagram

![AI Booking Recommendation Architecture](architecture_diagram.png)

### Component Responsibilities

| Component | Role |
|-----------|------|
| **React Frontend** | Displays recommendations; captures user accept/reject feedback |
| **API Gateway** | Routes `/api/recommendations` requests; handles auth, rate-limiting |
| **.NET 8 Recommendation Service** | Orchestrates the RAG pipeline; manages caching, circuit-breaking |
| **RAG Pipeline (Python sidecar)** | Embedding, retrieval, LLM generation, output validation |
| **Vector Store (Azure AI Search)** | Stores booking embeddings; supports hybrid semantic + keyword search |
| **LLM (GPT-4 via Azure OpenAI)** | Generates recommendations grounded in retrieved context |
| **Confidence Scorer** | Multi-signal scoring to route output (auto-approve vs. human review) |
| **Human-in-the-Loop UI** | Review interface for ops staff when confidence is below threshold |
| **Feedback Store** | Captures user decisions to retrain/refine retrieval rankings |
| **Azure Service Bus** | Event-driven triggers: `BookingRequested`, `PreferencesUpdated` |

### Key Design Decisions

1. **Python sidecar pattern** — The RAG pipeline runs as a Python gRPC sidecar alongside the .NET service, allowing use of the mature Python ML ecosystem (FAISS, LangChain, sentence-transformers) while keeping the core service in .NET 8 per organizational standards.

2. **Hybrid retrieval** — Combines vector similarity (semantic understanding) with BM25 keyword matching (exact terms like hotel names, airline codes) for better recall.

3. **Multi-layer hallucination defense** — Grounding prompt → output schema enforcement → post-generation fact-checking → confidence gating → human review.

---

## 2. RAG Pipeline Design

### Pipeline Flow

```
┌─────────────┐     ┌──────────────┐     ┌───────────────┐
│ Booking DB  │────▶│ ETL + Embed  │────▶│  Vector Store  │
│ (per-service)│     │  Pipeline    │     │ (Azure AI Srch)│
└─────────────┘     └──────────────┘     └───────┬───────┘
                                                  │
┌─────────────┐     ┌──────────────┐              │
│ User Query  │────▶│ Query Embed  │──── Search ──┘
└─────────────┘     └──────────────┘       │
                                     ┌─────▼──────┐
                                     │ Top-K Docs  │
                                     └─────┬──────┘
                                     ┌─────▼──────────────┐
                                     │ LLM + Grounding    │
                                     │ Prompt + Guardrails│
                                     └─────┬──────────────┘
                                     ┌─────▼──────────────┐
                                     │ Output Validation   │
                                     │ (Pydantic + Fact    │
                                     │  Check vs Context)  │
                                     └─────┬──────────────┘
                                     ┌─────▼──────────────┐
                                     │ Confidence Scoring  │
                                     │ + Routing Decision  │
                                     └────────────────────┘
```

### Design Decisions

**Chunking Strategy:** Each booking record is a single chunk containing destination, hotel, price, duration, category, and rating. This ensures atomic retrieval — we never get a partial booking.

**Embedding Model:** `text-embedding-3-small` (Azure OpenAI) — optimal cost/quality ratio for structured data. Upgrade path to `text-embedding-3-large` if accuracy benchmarks demand it.

**Retrieval:** Hybrid search with **70% semantic + 30% BM25 keyword weighting**, tunable per query category. This prevents pure-semantic mismatches on specific hotel names or booking codes.

**Prompt Engineering:** System prompt enforces strict grounding rules:
- "ONLY recommend options present in the PROVIDED CONTEXT"
- "If no suitable match exists, respond with 'No suitable match found'"
- Temperature set to 0.1 for deterministic outputs
- JSON response format enforced via `response_format`

**Output Validation:** Two-stage validation:
1. **Schema validation** (Pydantic) — ensures structural correctness
2. **Fact-checking** — verifies recommended hotel/destination exists in retrieved context

**Caching:** Redis cache on query embeddings (TTL: 1 hour) to reduce redundant LLM calls for repeated search patterns. Cache invalidated on booking data updates.

---

## 3. Python PoC — Booking Recommender

The full PoC (`poc_booking_recommender.py`) demonstrates the complete pipeline. Here is the core recommendation logic:

```python
class BookingRecommender:
    """RAG-based booking recommendation engine with hallucination guardrails."""

    def __init__(self, bookings: list[BookingRecord]):
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.client = OpenAI()
        self.index, self.texts = self._build_index(bookings)

    def recommend(self, query: str) -> dict:
        # Step 1: Retrieve — find top-K similar bookings via FAISS
        context, retrieval_similarity = self._retrieve(query)

        # Step 2: Generate — LLM with strict grounding prompt
        raw_output = self._generate(query, context)

        # Step 3: Validate — check hotel exists in retrieved context
        passes_validation = self._validate_against_context(raw_output, context)

        # Step 4: Confidence — composite score from 3 signals
        confidence = self._compute_confidence(
            retrieval_sim=retrieval_similarity,    # Weight: 0.4
            llm_confidence=raw_output["confidence"], # Weight: 0.3
            passes_validation=passes_validation,     # Weight: 0.3
        )

        # Step 5: Route based on confidence thresholds
        if not passes_validation:
            return {"status": "HALLUCINATION_DETECTED", "action": "ROUTE_TO_HUMAN"}
        if confidence >= 0.85:
            return {"status": "AUTO_APPROVED", "action": "DELIVER_TO_USER", ...}
        if confidence >= 0.60:
            return {"status": "NEEDS_REVIEW", "action": "ROUTE_TO_HUMAN", ...}
        return {"status": "LOW_CONFIDENCE", "action": "ROUTE_TO_HUMAN", ...}
```

**Key anti-hallucination measures in the PoC:**
- Grounding prompt forces LLM to only use provided context
- JSON response format prevents free-text hallucination
- Post-generation fact-check validates hotel name exists in retrieved documents
- Pydantic model enforces output schema
- Confidence gating routes uncertain outputs to human review

---

## 4. Evaluation Harness Design

### 4.1 Golden Dataset Definition

| Attribute | Specification |
|-----------|--------------|
| **Size** | 200–500 query/recommendation pairs |
| **Source** | Curated from historical booking data + domain expert annotations |
| **Schema** | `{ query, expected_recommendations[], context_docs[], edge_case_flag, category }` |
| **Categories** | Standard, group, last-minute, multi-leg, budget-constrained, cancellations |
| **Maintenance** | Updated quarterly; version-controlled in Git alongside prompts |

### 4.2 Edge Case Generation Strategy

| Edge Case Category | Example | Expected Behavior |
|-------------------|---------|-------------------|
| **No match** | "Hotel in Antarctica" | Return "No suitable match" |
| **Contradictory** | "Luxury hotel, budget $50" | Flag as low confidence |
| **Ambiguous** | "Nice place for meetings" | Retrieve business hotels, ask for clarification |
| **Budget boundary** | Request at exact price ceiling | Return options at/below boundary |
| **Empty context** | Query on unsupported region | Graceful "no results" response |
| **Adversarial** | Prompt injection attempts | System prompt guardrails block |

**Generation approach:** Parameterized templates that systematically vary destination, budget, category, and constraint combinations. 30% adversarial, 30% boundary, 40% standard.

### 4.3 Confidence Scoring Model

```
Final Confidence = (0.4 × Retrieval Similarity)
                 + (0.3 × LLM Self-Assessment)
                 + (0.3 × Validation Score)
```

| Confidence Range | Action | SLA |
|-----------------|--------|-----|
| **≥ 0.85** | Auto-approve → deliver to user | < 2s response |
| **0.60 – 0.85** | Flag for human review | < 15min review |
| **< 0.60** | Block → require human decision | < 1hr resolution |
| **Hallucination detected** | Block regardless of score | Immediate alert |

**Calibration:** Quarterly recalibration of thresholds using precision/recall curves on the golden dataset. Target: 95% precision at ≥ 80% recall for auto-approved recommendations.

---

## 5. Monitoring & Drift Detection + CI/CD Integration

### 5.1 Monitoring Dashboard

| Metric | Alert Threshold | Tool |
|--------|----------------|------|
| **Response latency** (P95) | > 3 seconds | Azure Monitor |
| **Confidence score** (7-day MA) | < 0.75 | Custom + Grafana |
| **User reject rate** | > 25% over 24h window | Custom telemetry |
| **Hallucination rate** | > 5% of outputs | Application Insights |
| **Embedding drift** | Distribution shift > 2σ | Custom (cosine distance) |
| **Token cost** per recommendation | > $0.05 per request | Azure Cost Mgmt |
| **LLM output format errors** | > 2% of responses | Application Insights |

**Drift Detection Strategy:**
- **Data drift:** Monitor booking data distribution (price, destination, category) with statistical tests (KS-test). Trigger re-embedding pipeline if drift exceeds threshold.
- **Model drift:** Track embedding centroid shift between live queries and indexed data. Alert if cosine distance exceeds 0.15.
- **Concept drift:** Track accept/reject ratios segmented by query category. Declining acceptance in a category signals concept drift.

### 5.2 CI/CD Integration for AI Validation

```
Code Push → Lint + Unit Tests → Integration Tests → AI Evaluation Suite
    → Staging Deploy → Shadow Mode (24h) → Canary (10%) → Full Rollout
```

**AI-specific pipeline stages:**

| Stage | Gate Criteria | Automated? |
|-------|--------------|------------|
| **Prompt regression tests** | Output consistency on 50 fixed inputs | ✅ Yes |
| **Golden dataset evaluation** | Accuracy ≥ baseline - 2% | ✅ Yes |
| **Hallucination rate check** | < 3% on test set | ✅ Yes |
| **Latency benchmark** | P95 < 3s | ✅ Yes |
| **Shadow deployment** | Compare outputs vs. production (24h) | ✅ Yes |
| **Canary metric validation** | No alert triggers during 10% rollout | ✅ Yes |
| **Production promotion** | All gates pass + manual sign-off | ❌ Manual |

**Rollback:** Automated rollback if any monitoring alert fires within 4 hours of production promotion. Prompt versions are stored in Git alongside model version tags for reproducible rollbacks.

---

## 6. AI Usage Declaration

### Tools Used
- **GitHub Copilot / Gemini** — Code scaffolding for the Python PoC, architecture diagram drafting
- **ChatGPT / Claude** — Research on RAG best practices, evaluation harness patterns

### AI-Assisted Sections
- PoC code structure and boilerplate
- Diagram generation
- Monitoring metric suggestions

### Manually Validated
- All architecture decisions and component interactions
- Confidence scoring thresholds and routing logic
- Edge case categories and evaluation strategy
- CI/CD pipeline design and gate criteria
- All code logic reviewed and tested line-by-line

### Preventing Blind AI Usage in Backend Teams

1. **Mandatory peer review** — All AI-generated code requires human review before merge; PR template includes "AI-assisted: yes/no" checkbox
2. **AI output validation in CI** — Automated checks that LLM outputs conform to Pydantic schemas; structured output tests run on every PR
3. **Prompt version control** — All prompts stored in Git with change history; prompt changes require the same review process as code changes
4. **Weekly prompt audits** — Team reviews prompt performance metrics and failure cases in sprint retrospectives
5. **"AI as co-pilot" policy** — Engineers must be able to explain any AI-generated code they submit; random code walkthrough sessions enforce understanding
6. **Guardrail-first design** — Every LLM integration must include: output validation, confidence scoring, fallback to human review, and monitoring before going to production
