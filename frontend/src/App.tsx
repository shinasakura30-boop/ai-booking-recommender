import React, { useState, useEffect, useMemo } from "react";
import { 
  Search, 
  Database, 
  History as HistoryIcon, 
  Activity, 
  MapPin, 
  DollarSign, 
  ChevronDown, 
  ChevronUp, 
  CheckCircle2, 
  AlertTriangle, 
  XCircle, 
  Clock, 
  Star,
  ShieldCheck,
  Zap,
  Filter,
  RefreshCw,
  ExternalLink,
  ThumbsUp,
  ThumbsDown,
  Sun,
  Moon,
  Cpu,
  Terminal
} from "lucide-react";
import { motion, AnimatePresence } from "motion/react";
import { 
  PieChart, 
  Pie, 
  Cell, 
  ResponsiveContainer, 
  Tooltip, 
  BarChart, 
  Bar, 
  XAxis, 
  YAxis, 
  CartesianGrid 
} from "recharts";
import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

// Utility for tailwind classes
function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

// --- Types ---

interface Recommendation {
  destination: string;
  hotel: string;
  price_usd: number;
  reason: string;
  confidence: number;
}

interface PipelineStep {
  step: string;
  duration_ms: number;
}

interface RecommendResponse {
  id: string;
  status: "AUTO_APPROVED" | "NEEDS_REVIEW" | "HALLUCINATION_DETECTED" | "LOW_CONFIDENCE" | "REJECTED";
  action: "DELIVER_TO_USER" | "ROUTE_TO_HUMAN";
  recommendation: Recommendation | null;
  retrieval_similarity: number;
  passes_hallucination_check: boolean;
  pipeline_steps: PipelineStep[];
  latency_ms: number;
}

interface Booking {
  id: string;
  destination: string;
  hotel: string;
  price_usd: number;
  duration_nights: number;
  category: string;
  rating: number;
}

interface HistoryItem {
  id: string;
  timestamp: string;
  query: string;
  status: string;
  recommendation: Recommendation | null;
  latency_ms: number;
}

interface Metrics {
  total_recommendations: number;
  status_distribution: { status: string; count: number }[];
  confidence_stats: { mean: number; min: number; max: number };
  latency_stats: { mean: number };
  hallucination_rate: number;
  auto_approve_rate: number;
}

// --- Components ---

const Badge = ({ children, variant = "default" }: { children: React.ReactNode, variant?: string }) => {
  const variants: Record<string, string> = {
    default: "bg-slate-700/50 text-slate-300",
    success: "bg-success/10 text-success border-success/30",
    warning: "bg-warning/10 text-warning border-warning/30",
    danger: "bg-danger/10 text-danger border-danger/30",
    info: "bg-accent/10 text-accent border-accent/30",
  };
  return (
    <span className={cn("tech-badge", variants[variant])}>
      {children}
    </span>
  );
};

const Toast = ({ message, type = "success", onClose }: { message: string, type?: string, onClose: () => void, key?: React.Key }) => {
  useEffect(() => {
    const timer = setTimeout(onClose, 3000);
    return () => clearTimeout(timer);
  }, [onClose]);

  return (
    <motion.div 
      initial={{ opacity: 0, y: 50 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: 20 }}
      className={cn(
        "fixed bottom-8 right-8 z-50 px-6 py-3 rounded-xl shadow-2xl flex items-center gap-3 glass",
        type === "error" ? "border-danger/50" : "border-success/50"
      )}
    >
      {type === "error" ? <XCircle className="text-danger w-5 h-5" /> : <CheckCircle2 className="text-success w-5 h-5" />}
      <span className="text-sm font-medium">{message}</span>
    </motion.div>
  );
};

// --- Main App ---

export default function App() {
  const [activeTab, setActiveTab] = useState("recommend");
  const [toasts, setToasts] = useState<{ id: number; message: string; type: string }[]>([]);
  const [isDark, setIsDark] = useState(true);
  
  useEffect(() => {
    if (isDark) {
      document.documentElement.classList.add('dark');
    } else {
      document.documentElement.classList.remove('dark');
    }
  }, [isDark]);

  const addToast = (message: string, type: string = "success") => {
    const id = Date.now();
    setToasts(prev => [...prev, { id, message, type }]);
  };

  const removeToast = (id: number) => {
    setToasts(prev => prev.filter(t => t.id !== id));
  };

  return (
    <div className="min-h-screen flex flex-col selection:bg-accent selection:text-black">
      {/* Header */}
      <header className="glass sticky top-0 z-40 border-b border-line px-6 py-4">
        <div className="max-w-7xl mx-auto flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-10 h-10 bg-accent rounded-lg flex items-center justify-center shadow-[0_0_15px_rgba(0,255,102,0.3)]">
              <Cpu className="text-black w-6 h-6" />
            </div>
            <div>
              <h1 className="text-xl font-black tracking-tighter uppercase italic">
                Phoenix<span className="text-accent">DX</span>
              </h1>
              <div className="text-[10px] font-mono text-slate-500 tracking-widest uppercase">AI Intelligence Node</div>
            </div>
          </div>
          
          <div className="flex items-center gap-4">
            <nav className="flex gap-1 bg-surface/50 p-1 rounded-xl border border-line">
              {[
                { id: "recommend", label: "Recommend", icon: Terminal },
                { id: "database", label: "Inventory", icon: Database },
                { id: "history", label: "Logs", icon: HistoryIcon },
                { id: "monitoring", label: "Metrics", icon: Activity },
              ].map((tab) => (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={cn(
                    "flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-bold uppercase tracking-wider transition-all",
                    activeTab === tab.id 
                      ? "bg-accent text-black shadow-[0_0_10px_rgba(0,255,102,0.2)]" 
                      : "text-slate-500 hover:text-ink hover:bg-surface"
                  )}
                >
                  <tab.icon className="w-3.5 h-3.5" />
                  <span className="hidden lg:inline">{tab.label}</span>
                </button>
              ))}
            </nav>

            <button 
              onClick={() => setIsDark(!isDark)}
              className="p-2.5 rounded-xl border border-line hover:bg-surface transition-colors"
            >
              {isDark ? <Sun className="w-5 h-5 text-accent" /> : <Moon className="w-5 h-5 text-slate-600" />}
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="flex-1 max-w-7xl mx-auto w-full p-6">
        <AnimatePresence mode="wait">
          {activeTab === "recommend" && <RecommendTab addToast={addToast} />}
          {activeTab === "database" && <DatabaseTab addToast={addToast} />}
          {activeTab === "history" && <HistoryTab addToast={addToast} />}
          {activeTab === "monitoring" && <MonitoringTab addToast={addToast} />}
        </AnimatePresence>
      </main>

      {/* Footer */}
      <footer className="p-8 border-t border-white/5 text-center">
        <div className="flex flex-col items-center gap-4">
          <div className="flex items-center gap-2 px-3 py-1.5 rounded-full bg-white/5 border border-white/10 text-[10px] uppercase tracking-widest font-bold text-slate-500">
            <ShieldCheck className="w-3 h-3 text-accent" />
            Powered by RAG + GPT-4
          </div>
          <p className="text-slate-600 text-xs">© 2026 PhoenixDX Travel Intelligence. All rights reserved.</p>
        </div>
      </footer>

      {/* Toasts */}
      <AnimatePresence>
        {toasts.map(toast => (
        <Toast 
          key={toast.id} 
          message={toast.message} 
          type={toast.type} 
          onClose={() => removeToast(toast.id)} 
        />
      ))}
      </AnimatePresence>
    </div>
  );
}

// --- Tab: Get Recommendation ---

function RecommendTab({ addToast }: { addToast: (m: string, t?: string) => void }) {
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<RecommendResponse | null>(null);
  const [showDetails, setShowDetails] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;

    setLoading(true);
    setResult(null);
    try {
      const response = await fetch("/api/recommend", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
      });
      if (!response.ok) throw new Error("Failed to get recommendation");
      const data = await response.json();
      setResult(data);
      addToast("Recommendation generated successfully!");
    } catch (error) {
      addToast("Error connecting to AI service", "error");
    } finally {
      setLoading(false);
    }
  };

  const handleReview = async (action: "approve" | "reject") => {
    if (!result) return;
    try {
      const response = await fetch("/api/review", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ 
          recommendation_id: result.id, 
          action,
          reviewer_notes: "Reviewed via dashboard"
        }),
      });
      if (!response.ok) throw new Error("Review failed");
      addToast(`Recommendation ${action}d successfully`);
      // Update local state
      setResult({ ...result, status: action === "approve" ? "AUTO_APPROVED" : "REJECTED" });
    } catch (error) {
      addToast("Failed to submit review", "error");
    }
  };

  const getStatusVariant = (status: string) => {
    switch (status) {
      case "AUTO_APPROVED": return "success";
      case "NEEDS_REVIEW": return "warning";
      case "HALLUCINATION_DETECTED": return "danger";
      case "LOW_CONFIDENCE": return "warning";
      case "REJECTED": return "danger";
      default: return "default";
    }
  };

  const getConfidenceColor = (score: number) => {
    if (score >= 0.85) return "text-success";
    if (score >= 0.60) return "text-warning";
    return "text-danger";
  };

  return (
    <motion.div 
      initial={{ opacity: 0, y: 20 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -20 }}
      className="max-w-3xl mx-auto space-y-8"
    >
      <div className="text-center space-y-4">
        <h2 className="text-4xl font-bold tracking-tight">Where to next?</h2>
        <p className="text-slate-400">Describe your dream vacation and let our AI find the perfect stay.</p>
      </div>

      <form onSubmit={handleSubmit} className="relative group">
        <div className="absolute inset-y-0 left-5 flex items-center pointer-events-none">
          <Terminal className="text-slate-500 group-focus-within:text-accent transition-colors w-5 h-5" />
        </div>
        <input
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Enter objective parameters..."
          className="w-full bg-surface/50 border border-line rounded-2xl py-5 pl-14 pr-40 focus:outline-none focus:ring-2 focus:ring-accent/30 focus:border-accent transition-all text-lg font-mono"
          disabled={loading}
        />
        <button
          type="submit"
          disabled={loading || !query.trim()}
          className="absolute right-2.5 top-2.5 btn-primary py-2.5"
        >
          {loading ? (
            <div className="flex items-center gap-2">
              <RefreshCw className="w-4 h-4 animate-spin" />
              ANALYZING...
            </div>
          ) : (
            "EXECUTE QUERY"
          )}
        </button>
      </form>

      {loading && (
        <div className="space-y-6">
          <div className="glass-card animate-pulse-subtle">
            <div className="h-8 bg-white/10 rounded-lg w-1/3 mb-4" />
            <div className="h-4 bg-white/10 rounded-lg w-1/2 mb-2" />
            <div className="h-4 bg-white/10 rounded-lg w-2/3 mb-6" />
            <div className="flex gap-4">
              <div className="h-10 bg-white/10 rounded-xl w-24" />
              <div className="h-10 bg-white/10 rounded-xl w-24" />
            </div>
          </div>
        </div>
      )}

      {result && (
        <motion.div 
          initial={{ opacity: 0, scale: 0.95 }}
          animate={{ opacity: 1, scale: 1 }}
          className="space-y-6"
        >
          <div className="glass-card space-y-6 relative overflow-hidden">
            <div className="scan-line" />
            
            <div className="flex justify-between items-start gap-4">
              <div className="space-y-1">
                <div className="flex items-center gap-2">
                  <h3 className="text-3xl font-black uppercase tracking-tighter italic">{result.recommendation.hotel}</h3>
                  <Badge variant="info">ID: {result.id}</Badge>
                </div>
                <div className="flex items-center gap-2 text-slate-500 font-mono text-xs uppercase tracking-widest">
                  <MapPin className="w-3 h-3 text-accent" />
                  <span>{result.recommendation.destination}</span>
                </div>
              </div>
              <div className="text-right">
                <div className="text-3xl font-black text-accent font-mono">${result.recommendation.price_usd}</div>
                <div className="text-[10px] text-slate-500 uppercase tracking-widest font-bold">Credits / Cycle</div>
              </div>
            </div>

            <div className="p-4 bg-accent/5 rounded-xl border border-accent/10 relative">
              <div className="absolute top-2 right-2 opacity-20"><Terminal className="w-4 h-4" /></div>
              <p className="text-ink/80 leading-relaxed font-medium">
                {result.recommendation.reason}
              </p>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
              <div className="space-y-2">
                <div className="text-[10px] text-slate-500 uppercase font-black tracking-widest">Confidence Index</div>
                <div className="flex items-end gap-2">
                  <span className={cn("text-4xl font-black font-mono", getConfidenceColor(result.recommendation.confidence))}>
                    {Math.round(result.recommendation.confidence * 100)}%
                  </span>
                  <div className="w-full h-1.5 bg-line rounded-full overflow-hidden mb-2">
                    <div 
                      className={cn("h-full transition-all duration-1000 shadow-[0_0_10px_rgba(0,255,102,0.5)]", 
                        result.recommendation.confidence >= 0.85 ? "bg-success" : 
                        result.recommendation.confidence >= 0.60 ? "bg-warning" : "bg-danger"
                      )}
                      style={{ width: `${result.recommendation.confidence * 100}%` }}
                    />
                  </div>
                </div>
              </div>

              <div className="space-y-2">
                <div className="text-[10px] text-slate-500 uppercase font-black tracking-widest">System Status</div>
                <div className="flex flex-wrap gap-2">
                  <Badge variant={getStatusVariant(result.status)}>{result.status}</Badge>
                  <Badge variant={result.action === "DELIVER_TO_USER" ? "info" : "warning"}>{result.action}</Badge>
                </div>
              </div>

              <div className="space-y-2">
                <div className="text-[10px] text-slate-500 uppercase font-black tracking-widest">Latency</div>
                <div className="flex items-center gap-2 text-ink">
                  <Clock className="w-4 h-4 text-accent" />
                  <span className="font-mono text-lg">{result.latency_ms}ms</span>
                </div>
              </div>
            </div>

            {/* Human in the loop controls */}
            {(result.status === "NEEDS_REVIEW" || result.status === "LOW_CONFIDENCE" || result.status === "HALLUCINATION_DETECTED") && (
              <div className="pt-6 border-t border-white/10 flex flex-col sm:flex-row items-center justify-between gap-4">
                <div className="flex items-center gap-2 text-warning text-sm">
                  <AlertTriangle className="w-4 h-4" />
                  <span>This recommendation requires manual verification.</span>
                </div>
                <div className="flex gap-3">
                  <button 
                    onClick={() => handleReview("reject")}
                    className="flex items-center gap-2 px-4 py-2 rounded-lg bg-danger/10 text-danger hover:bg-danger/20 border border-danger/20 transition-all font-semibold"
                  >
                    <ThumbsDown className="w-4 h-4" />
                    Reject
                  </button>
                  <button 
                    onClick={() => handleReview("approve")}
                    className="flex items-center gap-2 px-4 py-2 rounded-lg bg-success/10 text-success hover:bg-success/20 border border-success/20 transition-all font-semibold"
                  >
                    <ThumbsUp className="w-4 h-4" />
                    Approve
                  </button>
                </div>
              </div>
            )}

            {/* Pipeline Details Collapsible */}
            <div className="pt-4">
              <button 
                onClick={() => setShowDetails(!showDetails)}
                className="flex items-center gap-2 text-xs font-bold text-slate-500 hover:text-slate-300 transition-colors uppercase tracking-widest"
              >
                {showDetails ? <ChevronUp className="w-4 h-4" /> : <ChevronDown className="w-4 h-4" />}
                Pipeline Details
              </button>
              
              <AnimatePresence>
                {showDetails && (
                  <motion.div 
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: "auto", opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    className="overflow-hidden"
                  >
                    <div className="mt-4 p-4 bg-black/20 rounded-xl space-y-4">
                      <div className="grid grid-cols-3 gap-4">
                        {result.pipeline_steps.map((step, i) => (
                          <div key={i} className="space-y-1">
                            <div className="text-[10px] text-slate-500 uppercase">{step.step}</div>
                            <div className="text-sm font-mono">{step.duration_ms}ms</div>
                          </div>
                        ))}
                      </div>
                      <div className="flex items-center justify-between text-xs text-slate-400 pt-2 border-t border-white/5">
                        <span>Retrieval Similarity: {(result.retrieval_similarity * 100).toFixed(1)}%</span>
                        <span>Hallucination Check: {result.passes_hallucination_check ? "PASSED" : "FAILED"}</span>
                      </div>
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </div>
        </motion.div>
      )}
    </motion.div>
  );
}

// --- Tab: Bookings Database ---

function DatabaseTab({ addToast }: { addToast: (m: string, t?: string) => void }) {
  const [bookings, setBookings] = useState<Booking[]>([]);
  const [loading, setLoading] = useState(true);
  const [search, setSearch] = useState("");
  const [categoryFilter, setCategoryFilter] = useState("All");

  useEffect(() => {
    const fetchBookings = async () => {
      try {
        const res = await fetch("/api/bookings");
        const data = await res.json();
        setBookings(data.bookings);
      } catch (err) {
        addToast("Failed to load database", "error");
      } finally {
        setLoading(false);
      }
    };
    fetchBookings();
  }, [addToast]);

  const categories = useMemo(() => {
    const cats = new Set(bookings.map(b => b.category));
    return ["All", ...Array.from(cats)];
  }, [bookings]);

  const filteredBookings = bookings.filter(b => {
    const matchesSearch = b.destination.toLowerCase().includes(search.toLowerCase()) || 
                          b.hotel.toLowerCase().includes(search.toLowerCase());
    const matchesCategory = categoryFilter === "All" || b.category === categoryFilter;
    return matchesSearch && matchesCategory;
  });

  return (
    <motion.div 
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      className="space-y-8"
    >
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <h2 className="text-3xl font-black uppercase tracking-tighter italic">Inventory Node</h2>
          <p className="text-slate-500 font-mono text-xs uppercase tracking-widest">Accessing global travel data clusters...</p>
        </div>
        
        <div className="flex flex-col sm:flex-row gap-3">
          <div className="relative">
            <Search className="absolute left-3 top-1/2 -translate-y-1/2 w-4 h-4 text-slate-500" />
            <input 
              type="text" 
              placeholder="Filter by node..." 
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              className="bg-surface/50 border border-line rounded-xl py-2 pl-10 pr-4 focus:outline-none focus:ring-2 focus:ring-accent/30 text-sm font-mono"
            />
          </div>
          <div className="flex items-center gap-2 bg-surface/50 border border-line rounded-xl px-3 py-2">
            <Filter className="w-4 h-4 text-slate-500" />
            <select 
              value={categoryFilter}
              onChange={(e) => setCategoryFilter(e.target.value)}
              className="bg-transparent focus:outline-none text-xs font-bold uppercase tracking-widest text-slate-500"
            >
              {categories.map(c => <option key={c} value={c} className="bg-surface">{c}</option>)}
            </select>
          </div>
        </div>
      </div>

      {loading ? (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-6">
          {[1,2,3,4,5,6].map(i => (
            <div key={i} className="glass-card h-64 animate-pulse-subtle" />
          ))}
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-6">
          {filteredBookings.map((booking) => (
            <motion.div 
              key={booking.id}
              layout
              initial={{ opacity: 0, scale: 0.9 }}
              animate={{ opacity: 1, scale: 1 }}
              className="glass-card group relative overflow-hidden"
            >
              <div className="scan-line opacity-5" />
              <div className="space-y-4">
                <div className="flex justify-between items-start">
                  <Badge variant="info">{booking.category}</Badge>
                  <div className="flex items-center gap-1 text-warning">
                    <Star className="w-3 h-3 fill-current" />
                    <span className="text-xs font-bold font-mono">{booking.rating}</span>
                  </div>
                </div>
                
                <div className="space-y-1">
                  <h4 className="font-black text-lg uppercase tracking-tighter italic group-hover:text-accent transition-colors">{booking.hotel}</h4>
                  <div className="flex items-center gap-1 text-slate-500 text-[10px] uppercase font-bold tracking-widest">
                    <MapPin className="w-3 h-3" />
                    <span>{booking.destination}</span>
                  </div>
                </div>

                <div className="pt-4 border-t border-line flex justify-between items-end">
                  <div className="space-y-1">
                    <div className="text-[10px] text-slate-500 uppercase font-black tracking-widest">Cycle</div>
                    <div className="text-sm font-mono">{booking.duration_nights}N</div>
                  </div>
                  <div className="text-right">
                    <div className="text-xl font-black text-ink font-mono group-hover:text-accent transition-colors">${booking.price_usd}</div>
                    <div className="text-[10px] text-slate-500 uppercase tracking-widest font-bold">Credits</div>
                  </div>
                </div>
              </div>
            </motion.div>
          ))}
        </div>
      )}

      {!loading && filteredBookings.length === 0 && (
        <div className="text-center py-20 glass-card">
          <div className="inline-flex items-center justify-center w-16 h-16 rounded-full bg-white/5 mb-4">
            <Search className="w-8 h-8 text-slate-600" />
          </div>
          <h3 className="text-xl font-bold">No bookings found</h3>
          <p className="text-slate-500">Try adjusting your search or filters.</p>
        </div>
      )}
    </motion.div>
  );
}

// --- Tab: History ---
function HistoryTab({ addToast }: { addToast: (m: string, t?: string) => void }) {
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [expandedId, setExpandedId] = useState<string | null>(null);

  useEffect(() => {
    const fetchHistory = async () => {
      try {
        const res = await fetch("/api/history");
        const data = await res.json();
        setHistory(data.recommendations);
      } catch (err) {
        addToast("Failed to load history", "error");
      } finally {
        setLoading(false);
      }
    };
    fetchHistory();
  }, [addToast]);

  const getStatusVariant = (status: string) => {
    switch (status) {
      case "AUTO_APPROVED": return "success";
      case "NEEDS_REVIEW": return "warning";
      case "HALLUCINATION_DETECTED": return "danger";
      case "LOW_CONFIDENCE": return "warning";
      case "REJECTED": return "danger";
      default: return "default";
    }
  };

  return (
    <motion.div 
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      className="space-y-8"
    >
      <div>
        <h2 className="text-3xl font-black uppercase tracking-tighter italic">Intelligence Logs</h2>
        <p className="text-slate-500 font-mono text-xs uppercase tracking-widest">Historical record of AI decision cycles.</p>
      </div>

      <div className="glass rounded-2xl overflow-hidden border border-line">
        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="bg-surface/50 border-b border-line">
                <th className="px-6 py-4 text-[10px] font-black uppercase tracking-widest text-slate-500">Timestamp</th>
                <th className="px-6 py-4 text-[10px] font-black uppercase tracking-widest text-slate-500">Query</th>
                <th className="px-6 py-4 text-[10px] font-black uppercase tracking-widest text-slate-500">Status</th>
                <th className="px-6 py-4 text-[10px] font-black uppercase tracking-widest text-slate-500">Confidence</th>
                <th className="px-6 py-4 text-[10px] font-black uppercase tracking-widest text-slate-500">Latency</th>
                <th className="px-6 py-4 text-[10px] font-black uppercase tracking-widest text-slate-500"></th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {loading ? (
                [1,2,3].map(i => (
                  <tr key={i} className="animate-pulse">
                    <td colSpan={6} className="px-6 py-8"><div className="h-4 bg-surface rounded w-full" /></td>
                  </tr>
                ))
              ) : (
                history.map((item) => (
                  <React.Fragment key={item.id}>
                    <tr 
                      className={cn(
                        "hover:bg-surface/50 transition-colors cursor-pointer group",
                        expandedId === item.id && "bg-surface/50"
                      )}
                      onClick={() => setExpandedId(expandedId === item.id ? null : item.id)}
                    >
                      <td className="px-6 py-4 text-xs font-mono text-slate-500">
                        {new Date(item.timestamp).toISOString().split('T')[1].split('.')[0]}
                      </td>
                      <td className="px-6 py-4 text-sm font-bold max-w-xs truncate group-hover:text-accent transition-colors">
                        {item.query}
                      </td>
                      <td className="px-6 py-4">
                        <Badge variant={getStatusVariant(item.status)}>{item.status}</Badge>
                      </td>
                      <td className="px-6 py-4">
                        <div className="flex items-center gap-2">
                          <span className="text-xs font-black font-mono">{item.recommendation ? Math.round(item.recommendation.confidence * 100) : 0}%</span>
                          <div className="w-12 h-1 bg-line rounded-full overflow-hidden">
                            <div 
                              className={cn("h-full", (item.recommendation?.confidence || 0) >= 0.85 ? "bg-success" : (item.recommendation?.confidence || 0) >= 0.60 ? "bg-warning" : "bg-danger")}
                              style={{ width: `${(item.recommendation?.confidence || 0) * 100}%` }}
                            />
                          </div>
                        </div>
                      </td>
                      <td className="px-6 py-4 text-xs font-mono text-slate-500">
                        {item.latency_ms}ms
                      </td>
                      <td className="px-6 py-4 text-right">
                        {expandedId === item.id ? <ChevronUp className="w-4 h-4 ml-auto text-accent" /> : <ChevronDown className="w-4 h-4 ml-auto text-slate-500" />}
                      </td>
                    </tr>
                    {expandedId === item.id && (
                      <tr>
                        <td colSpan={6} className="px-6 py-6 bg-surface/30">
                          <motion.div 
                            initial={{ opacity: 0, y: -10 }}
                            animate={{ opacity: 1, y: 0 }}
                            className="grid grid-cols-1 md:grid-cols-2 gap-8"
                          >
                            <div className="space-y-4">
                              <div className="text-[10px] font-black text-slate-500 uppercase tracking-widest">Payload Data</div>
                              <div className="glass-card bg-surface/50 p-4 space-y-3 border-accent/20">
                                <div className="flex justify-between">
                                  <span className="text-sm font-black uppercase italic text-ink">{item.recommendation?.hotel || "No Match"}</span>
                                  <span className="text-sm text-accent font-black font-mono">${item.recommendation?.price_usd || 0}</span>
                                </div>
                                <div className="text-[10px] text-slate-500 font-mono flex items-center gap-1 uppercase tracking-widest">
                                  <MapPin className="w-3 h-3" />
                                  {item.recommendation?.destination || "Unknown"}
                                </div>
                                <p className="text-sm text-ink/70 leading-relaxed font-medium">
                                  {item.recommendation?.reason || "Recommendation was rejected or no suitable match found."}
                                </p>
                              </div>
                            </div>
                            <div className="space-y-4">
                              <div className="text-[10px] font-black text-slate-500 uppercase tracking-widest">System Metadata</div>
                              <div className="grid grid-cols-2 gap-4">
                                <div className="p-3 bg-surface/50 rounded-lg border border-line">
                                  <div className="text-[10px] text-slate-500 uppercase font-black tracking-widest">Trace ID</div>
                                  <div className="text-sm font-mono text-accent">#REC-{item.id.toString().padStart(4, '0')}</div>
                                </div>
                                <div className="p-3 bg-surface/50 rounded-lg border border-line">
                                  <div className="text-[10px] text-slate-500 uppercase font-black tracking-widest">Engine</div>
                                  <div className="text-sm font-mono">GPT-4o-mini</div>
                                </div>
                              </div>
                              <button className="w-full flex items-center justify-center gap-2 py-2 rounded-lg bg-accent/10 hover:bg-accent/20 border border-accent/20 text-[10px] font-black uppercase tracking-widest text-accent transition-all">
                                <Terminal className="w-3 h-3" />
                                Open Debug Console
                              </button>
                            </div>
                          </motion.div>
                        </td>
                      </tr>
                    )}
                  </React.Fragment>
                ))
              )}
            </tbody>
          </table>
        </div>

        {!loading && history.length === 0 && (
          <div className="text-center py-20">
            <p className="text-slate-500">No recommendation history found.</p>
          </div>
        )}
      </div>
    </motion.div>
  );
}

// --- Tab: Monitoring ---

function MonitoringTab({ addToast }: { addToast: (m: string, t?: string) => void }) {
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    const fetchMetrics = async () => {
      try {
        const res = await fetch("/api/metrics");
        const data = await res.json();
        setMetrics(data);
      } catch (err) {
        addToast("Failed to load metrics", "error");
      } finally {
        setLoading(false);
      }
    };
    fetchMetrics();
  }, [addToast]);

  if (loading) return <div className="grid grid-cols-1 md:grid-cols-3 gap-6 animate-pulse"><div className="glass-card h-32" /><div className="glass-card h-32" /><div className="glass-card h-32" /></div>;
  if (!metrics) return null;
  const COLORS = ["#00ff66", "#f59e0b", "#ef4444", "#3b82f6", "#6366f1"];

  return (
    <motion.div 
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      className="space-y-8"
    >
      <div>
        <h2 className="text-3xl font-black uppercase tracking-tighter italic">System Telemetry</h2>
        <p className="text-slate-500 font-mono text-xs uppercase tracking-widest">Real-time performance and quality diagnostics.</p>
      </div>

      {/* Metric Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-6">
        {[
          { label: "Total Recs", value: metrics.total_recommendations, icon: Terminal, color: "text-accent" },
          { label: "Auto-Approve", value: `${metrics.auto_approve_rate.toFixed(1)}%`, icon: CheckCircle2, color: "text-success" },
          { label: "Hallucination", value: `${metrics.hallucination_rate.toFixed(1)}%`, icon: AlertTriangle, color: "text-danger" },
          { label: "Avg Latency", value: `${Math.round(metrics.latency_stats.mean)}ms`, icon: Clock, color: "text-warning" },
          { label: "Avg Confidence", value: metrics.confidence_stats.mean !== null ? `${Math.round(metrics.confidence_stats.mean * 100)}%` : "N/A", icon: Activity, color: "text-accent" },
        ].map((m, i) => (
          <div key={i} className="glass-card flex flex-col justify-between gap-4 relative overflow-hidden">
            <div className="scan-line opacity-5" />
            <div className="flex justify-between items-start">
              <span className="text-[10px] uppercase font-black text-slate-500 tracking-widest">{m.label}</span>
              <m.icon className={cn("w-4 h-4", m.color)} />
            </div>
            <div className="text-2xl font-black font-mono">{m.value}</div>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-8">
        {/* Status Distribution Chart */}
        <div className="glass-card space-y-6 relative overflow-hidden">
          <div className="scan-line opacity-5" />
          <h3 className="text-lg font-black uppercase tracking-tighter italic flex items-center gap-2">
            <PieChart className="w-5 h-5 text-accent" />
            Status Distribution
          </h3>
          <div className="h-[300px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={metrics.status_distribution}
                  cx="50%"
                  cy="50%"
                  innerRadius={60}
                  outerRadius={100}
                  paddingAngle={5}
                  dataKey="count"
                  nameKey="status"
                >
                  {metrics.status_distribution.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                  ))}
                </Pie>
                <Tooltip 
                  contentStyle={{ backgroundColor: "var(--surface)", border: "1px solid var(--line)", borderRadius: "8px", fontFamily: "monospace" }}
                  itemStyle={{ color: "var(--ink)" }}
                />
              </PieChart>
            </ResponsiveContainer>
          </div>
          <div className="flex flex-wrap justify-center gap-4">
            {metrics.status_distribution.map((entry, index) => (
              <div key={index} className="flex items-center gap-2">
                <div className="w-3 h-3 rounded-full" style={{ backgroundColor: COLORS[index % COLORS.length] }} />
                <span className="text-[10px] font-mono uppercase tracking-widest text-slate-500">{entry.status} ({entry.count})</span>
              </div>
            ))}
          </div>
        </div>

        {/* Confidence Stats Card */}
        <div className="glass-card space-y-6 relative overflow-hidden">
          <div className="scan-line opacity-5" />
          <h3 className="text-lg font-black uppercase tracking-tighter italic flex items-center gap-2">
            <BarChart className="w-5 h-5 text-accent" />
            Confidence Stats
          </h3>
          <div className="space-y-8 py-4">
            <div className="space-y-2">
              <div className="flex justify-between text-[10px] font-black uppercase tracking-widest">
                <span className="text-slate-500">Mean Confidence</span>
                <span className="font-mono text-accent">{metrics.confidence_stats.mean !== null ? Math.round(metrics.confidence_stats.mean * 100) : 0}%</span>
              </div>
              <div className="w-full h-2 bg-line rounded-full overflow-hidden">
                <div className="h-full bg-accent shadow-[0_0_10px_rgba(0,255,102,0.5)]" style={{ width: `${(metrics.confidence_stats.mean || 0) * 100}%` }} />
              </div>
            </div>
            
            <div className="grid grid-cols-2 gap-8">
              <div className="space-y-2">
                <div className="text-[10px] text-slate-500 uppercase font-black tracking-widest">Minimum</div>
                <div className="text-3xl font-black text-danger font-mono">{metrics.confidence_stats.min !== null ? Math.round(metrics.confidence_stats.min * 100) : 0}%</div>
                <p className="text-[10px] text-slate-500 font-mono uppercase">Lowest recorded.</p>
              </div>
              <div className="space-y-2">
                <div className="text-[10px] text-slate-500 uppercase font-black tracking-widest">Maximum</div>
                <div className="text-3xl font-black text-success font-mono">{metrics.confidence_stats.max !== null ? Math.round(metrics.confidence_stats.max * 100) : 0}%</div>
                <p className="text-[10px] text-slate-500 font-mono uppercase">Highest recorded.</p>
              </div>
            </div>

            <div className="p-4 bg-accent/5 border border-accent/20 rounded-xl flex items-center gap-4">
              <Terminal className="w-8 h-8 text-accent shrink-0" />
              <div>
                <div className="text-[10px] font-black text-ink uppercase tracking-widest">Optimization Vector</div>
                <p className="text-xs text-slate-500 font-medium">Confidence levels are within nominal parameters. Auto-approve threshold remains at 85%.</p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </motion.div>
  );
}

