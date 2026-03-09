import express from "express";
import { createServer as createViteServer } from "vite";
import Database from "better-sqlite3";
import path from "path";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const db = new Database("travel.db");

// Initialize DB
db.exec(`
  CREATE TABLE IF NOT EXISTS bookings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    destination TEXT,
    hotel TEXT,
    price_usd REAL,
    duration_nights INTEGER,
    category TEXT,
    rating REAL
  );

  CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    query TEXT,
    status TEXT,
    recommendation TEXT,
    confidence REAL,
    latency_ms INTEGER
  );
`);

// Seed data if empty
const bookingCount = db.prepare("SELECT COUNT(*) as count FROM bookings").get() as { count: number };
if (bookingCount.count === 0) {
  const insert = db.prepare("INSERT INTO bookings (destination, hotel, price_usd, duration_nights, category, rating) VALUES (?, ?, ?, ?, ?, ?)");
  const seedData = [
    ["Paris, France", "Le Meurice", 850, 3, "Luxury", 5.0],
    ["Tokyo, Japan", "Park Hyatt Tokyo", 600, 5, "Modern", 4.8],
    ["New York, USA", "The Plaza", 750, 4, "Classic", 4.9],
    ["Bali, Indonesia", "Four Seasons Sayan", 450, 7, "Resort", 4.7],
    ["London, UK", "The Savoy", 550, 3, "Historic", 4.8],
    ["Rome, Italy", "Hotel de Russie", 650, 4, "Boutique", 4.9],
    ["Maldives", "Soneva Fushi", 1200, 5, "Luxury", 5.0],
    ["Santorini, Greece", "Canaves Oia", 500, 4, "Romantic", 4.8],
  ];
  for (const row of seedData) insert.run(...row);
}

async function startServer() {
  const app = express();
  app.use(express.json());

  // API Routes
  app.get("/api/health", (req, res) => {
    res.json({ status: "ok", model_loaded: true, bookings_indexed: 8, uptime_seconds: Math.floor(process.uptime()) });
  });

  app.get("/api/bookings", (req, res) => {
    const bookings = db.prepare("SELECT * FROM bookings").all();
    res.json({ bookings });
  });

  app.get("/api/history", (req, res) => {
    const history = db.prepare("SELECT * FROM history ORDER BY timestamp DESC").all();
    // Parse the recommendation JSON string back to object
    const formattedHistory = history.map((h: any) => ({
      ...h,
      recommendation: JSON.parse(h.recommendation)
    }));
    res.json({ recommendations: formattedHistory });
  });

  app.get("/api/metrics", (req, res) => {
    const total = db.prepare("SELECT COUNT(*) as count FROM history").get() as { count: number };
    const statusDist = db.prepare("SELECT status, COUNT(*) as count FROM history GROUP BY status").all();
    const confidenceStats = db.prepare("SELECT AVG(confidence) as mean, MIN(confidence) as min, MAX(confidence) as max FROM history").get() as any;
    const latencyStats = db.prepare("SELECT AVG(latency_ms) as mean FROM history").get() as any;
    
    const hallucinationCount = db.prepare("SELECT COUNT(*) as count FROM history WHERE status = 'HALLUCINATION_DETECTED'").get() as { count: number };
    const autoApproveCount = db.prepare("SELECT COUNT(*) as count FROM history WHERE status = 'AUTO_APPROVED'").get() as { count: number };

    res.json({
      total_recommendations: total.count,
      status_distribution: statusDist,
      confidence_stats: {
        mean: confidenceStats.mean || 0,
        min: confidenceStats.min || 0,
        max: confidenceStats.max || 0
      },
      latency_stats: {
        mean: latencyStats.mean || 0
      },
      hallucination_rate: total.count > 0 ? (hallucinationCount.count / total.count) * 100 : 0,
      auto_approve_rate: total.count > 0 ? (autoApproveCount.count / total.count) * 100 : 0
    });
  });

  app.post("/api/recommend", async (req, res) => {
    const { query } = req.body;
    const latency = Math.floor(Math.random() * 1500) + 500;
    
    // Mock AI Logic
    const bookings = db.prepare("SELECT * FROM bookings").all() as any[];
    const randomBooking = bookings[Math.floor(Math.random() * bookings.length)];
    
    const confidence = Math.random() * 100;
    let status = "AUTO_APPROVED";
    let action = "DELIVER_TO_USER";

    if (confidence < 60) {
      status = "LOW_CONFIDENCE";
      action = "ROUTE_TO_HUMAN";
    } else if (confidence < 85) {
      status = "NEEDS_REVIEW";
      action = "ROUTE_TO_HUMAN";
    }

    // Randomly inject a hallucination for demo
    if (Math.random() < 0.1) {
      status = "HALLUCINATION_DETECTED";
      action = "ROUTE_TO_HUMAN";
    }

    const recommendation = {
      destination: randomBooking.destination,
      hotel: randomBooking.hotel,
      price_usd: randomBooking.price_usd,
      reason: `Based on your interest in ${query}, we recommend ${randomBooking.hotel} in ${randomBooking.destination} because it offers a premium ${randomBooking.category} experience with a ${randomBooking.rating} star rating.`,
      confidence: Math.round(confidence)
    };

    const pipeline_steps = [
      { name: "retrieval", duration_ms: Math.floor(latency * 0.3) },
      { name: "generation", duration_ms: Math.floor(latency * 0.5) },
      { name: "validation", duration_ms: Math.floor(latency * 0.2) }
    ];

    const result = {
      id: 0, // Will be set after insert
      status,
      action,
      recommendation,
      retrieval_similarity: 0.85 + Math.random() * 0.1,
      passes_hallucination_check: status !== "HALLUCINATION_DETECTED",
      pipeline_steps,
      latency_ms: latency
    };

    const insert = db.prepare("INSERT INTO history (query, status, recommendation, confidence, latency_ms) VALUES (?, ?, ?, ?, ?)");
    const info = insert.run(query, status, JSON.stringify(recommendation), confidence, latency);
    result.id = info.lastInsertRowid as number;

    setTimeout(() => res.json(result), latency);
  });

  app.post("/api/review", (req, res) => {
    const { recommendation_id, action, reviewer_notes } = req.body;
    const newStatus = action === "approve" ? "AUTO_APPROVED" : "REJECTED";
    db.prepare("UPDATE history SET status = ? WHERE id = ?").run(newStatus, recommendation_id);
    res.json({ status: "success", new_status: newStatus });
  });

  // Vite middleware for development
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(path.join(__dirname, "dist")));
    app.get("*", (req, res) => {
      res.sendFile(path.join(__dirname, "dist", "index.html"));
    });
  }

  const PORT = 3000;
  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
