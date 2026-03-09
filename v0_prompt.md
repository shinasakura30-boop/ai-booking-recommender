# v0 Prompt — AI Booking Recommender Demo UI

Copy the prompt below and paste it into [v0.dev](https://v0.dev) to generate the demo frontend.

---

## Prompt

```
Build a modern, premium dark-themed dashboard for an AI-powered travel booking recommendation system. The app connects to a FastAPI backend at http://localhost:8000.

## Pages / Sections (single-page app with tabs):

### 1. "Get Recommendation" (main tab)
- A large search input with placeholder "Describe your ideal booking..." and a "Get Recommendation" button
- When submitted, POST to http://localhost:8000/recommend with JSON body { "query": "<input>" }
- Show a loading state with a pulsing animation while waiting
- Display the result as a beautiful card showing:
  - Hotel name (large, bold)
  - Destination with a location pin icon
  - Price per night in USD
  - AI's reason for this recommendation
  - A confidence gauge/meter (0-100%) with color coding: green (>=85%), yellow (60-85%), red (<60%)
  - Status badge: "AUTO_APPROVED" (green), "NEEDS_REVIEW" (yellow), "HALLUCINATION_DETECTED" (red), "LOW_CONFIDENCE" (orange)
  - Action badge: "DELIVER_TO_USER" or "ROUTE_TO_HUMAN"
  - A collapsible "Pipeline Details" section showing each pipeline step (retrieval, generation, validation) with duration_ms
- If status is "NEEDS_REVIEW" or "ROUTE_TO_HUMAN", show Approve/Reject buttons that POST to http://localhost:8000/review

### 2. "Bookings Database" tab
- GET http://localhost:8000/bookings
- Display as a responsive card grid showing each booking: destination, hotel, price, nights, category badge, star rating
- Add filter/search by destination or category

### 3. "History" tab
- GET http://localhost:8000/history
- Show a table/list of recent recommendations with columns: timestamp, query, status (color-coded badge), confidence, latency_ms
- Each row expandable to show full recommendation details

### 4. "Monitoring" tab
- GET http://localhost:8000/metrics
- Show metric cards: Total Recommendations, Auto-Approve Rate (%), Hallucination Rate (%), Avg Latency (ms), Avg Confidence
- Show a status distribution donut/pie chart
- Show a confidence stats card (mean, min, max)

## Design Requirements:
- Dark theme with glassmorphism card effects (backdrop-blur, semi-transparent backgrounds)
- Color palette: Deep dark backgrounds (#0a0a0f, #12121a), accent blue (#3b82f6), success green (#22c55e), warning amber (#f59e0b), danger red (#ef4444)
- Use Inter or similar clean sans-serif font
- Smooth transitions and micro-animations on card hover and tab switches
- Responsive layout that works on desktop and tablet
- Show "PhoenixDX AI Recommender" as the header with a subtle gradient
- Add a small "Powered by RAG + GPT-4" badge in the footer
- All API calls should have proper error handling with toast notifications
```

---

## Alternative: Simpler ChatGPT/Cursor Prompt

If you prefer to use ChatGPT Artifacts, Cursor, or Bolt.new instead of v0, use this shorter version:

```
Create a React dashboard (Next.js + Tailwind + shadcn/ui) for an AI booking recommendation API.

Backend: http://localhost:8000

Endpoints:
- POST /recommend { query: string } → returns { status, action, recommendation: { destination, hotel, price_usd, reason, confidence }, retrieval_similarity, passes_hallucination_check, pipeline_steps[], latency_ms }
- GET /bookings → { bookings: [{ id, destination, hotel, price_usd, duration_nights, category, rating }] }
- GET /history → { recommendations: [{ id, timestamp, query, status, recommendation, latency_ms }] }
- GET /metrics → { total_recommendations, status_distribution, confidence_stats, latency_stats, hallucination_rate, auto_approve_rate }
- POST /review { recommendation_id, action: "approve"|"reject", reviewer_notes }
- GET /health → { status, model_loaded, bookings_indexed, uptime_seconds }

Features:
1. Search bar to get recommendations, show results as cards with confidence gauge and status badges
2. Bookings grid with filters
3. History table with expandable rows
4. Monitoring dashboard with metric cards and charts
5. Human-in-the-Loop approve/reject buttons for flagged recommendations

Dark theme, glassmorphism, premium design. Use Recharts for charts.
```
