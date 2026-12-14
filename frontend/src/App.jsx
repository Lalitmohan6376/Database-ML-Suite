import { useState } from "react";

const DEFAULT_PROD_API = "https://database-ml-suite.onrender.com";
const isLocalHost =
  typeof window !== "undefined" &&
  (window.location.hostname === "localhost" || window.location.hostname === "127.0.0.1");

const API_BASE = (
  import.meta.env.VITE_API_URL || (isLocalHost ? "" : DEFAULT_PROD_API)
).replace(/\/$/, "");

const ANOMALY_DEFAULTS = {
  cpu_usage: 48.5,
  memory_usage: 52.0,
  network_traffic: 480,
  power_consumption: 240,
  num_executed_instructions: 4950,
  execution_time: 45.0,
  energy_efficiency: 0.68,
  task_type: "compute",
  task_priority: "medium",
  task_status: "running"
};

const DB_TIME_DEFAULTS = {
  "Rows Returned": 1500,
  "Columns Returned": 6,
  "CPU Used (%)": 2.4,
  "RAM Used (MB)": 1.5,
  "Disk Read (MB)": 120.0,
  Type: "WHERE",
  "Table(s)": "2010_data"
};

const INDEX_DEFAULTS = {
  vector_dimensions: 768,
  dataset_scale_millions: 10.0,
  top_k: 10,
  concurrent_clients: 32,
  database_engine: "Milvus",
  indexing_algorithm: "HNSW",
  quantization_type: "FP32 (None)",
  hardware_config: "AWS c6i.8xlarge (32 vCPU)",
  use_case: "RAG Semantic Retrieval"
};

const TABLE_OPTIONS = [
  "2005_data",
  "2005_data, 2008_data",
  "2006_data",
  "2006_data, 2005_data",
  "2007_data",
  "2007_data, 2010_data",
  "2007_data, 2014_data",
  "2008_data",
  "2008_data, 2012_data",
  "2009_data",
  "2009_data, 2011_data",
  "2009_data, 2013_data",
  "2010_data",
  "2010_data, 2006_data",
  "2011_data",
  "2011_data, 2014_data",
  "2012_data",
  "2012_data, 2006_data",
  "2013_data",
  "2013_data, 2014_data",
  "2014_data",
  "2014_data, 2005_data",
  "2015_data",
  "2015_data, 2014_data"
];

const QUERY_TYPES = [
  "WHERE",
  "SELECT DISTINCT",
  "ORDER BY",
  "GROUP BY",
  "HAVING",
  "Aggregate",
  "JOIN"
];

const DATABASE_ENGINES = [
  "Milvus",
  "Qdrant",
  "Redis",
  "Pinecone",
  "Weaviate",
  "ChromaDB",
  "LanceDB",
  "ClickHouse",
  "pgvector"
];

const INDEX_ALGORITHMS = ["HNSW", "IVF-PQ", "DiskANN", "ScaNN", "Flat"];

const QUANTIZATION_TYPES = [
  "FP32 (None)",
  "INT8 (SQ8)",
  "INT4",
  "Product Quantization (PQ)",
  "Binary (1-bit)"
];

const HARDWARE_CONFIGS = [
  "AWS c6i.8xlarge (32 vCPU)",
  "AWS c7g.8xlarge (Graviton3)",
  "AWS r6i.8xlarge (256 GB RAM)",
  "AWS p5.48xlarge (8x H100 80GB)",
  "GCP a2-highgpu-1g (A100 80GB)",
  "GCP g2-standard-32 (L40S)"
];

const USE_CASES = [
  "RAG Semantic Retrieval",
  "E-Commerce Hybrid Search",
  "Enterprise Code Search",
  "Multimodal Recommendation",
  "Financial Anomaly Detection",
  "Biomedical Entity Linking"
];

function nowTime() {
  return new Date().toLocaleTimeString([], {
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit"
  });
}

function RadialGauge({ percent, color, label }) {
  const clamped = Math.max(0, Math.min(100, percent));
  const radius = 31;
  const circumference = 2 * Math.PI * radius;
  const offset = circumference - (clamped / 100) * circumference;

  return (
    <div className="gauge-wrap">
      <svg className="gauge-svg" width="78" height="78" viewBox="0 0 78 78">
        <circle className="gauge-track" cx="39" cy="39" r={radius} />
        <circle
          className="gauge-progress"
          cx="39"
          cy="39"
          r={radius}
          stroke={color}
          strokeDasharray={circumference}
          strokeDashoffset={offset}
        />
      </svg>
      <span className="gauge-text">{label}</span>
    </div>
  );
}

function LoadingState({ title, subtitle }) {
  return (
    <div className="loading-panel">
      <div className="loading-top">
        <div className="wave-loader" aria-hidden="true">
          <span />
          <span />
          <span />
          <span />
        </div>
        <div>
          <div className="loading-title">{title}</div>
          <div className="loading-sub">{subtitle}</div>
        </div>
      </div>
      <div className="skeleton-stack">
        <div className="skeleton-bar" />
        <div className="skeleton-bar mid" />
        <div className="skeleton-bar short" />
      </div>
    </div>
  );
}

export default function App() {
  const [activeView, setActiveView] = useState("overview");

  const [anomalyForm, setAnomalyForm] = useState(ANOMALY_DEFAULTS);
  const [anomalyResult, setAnomalyResult] = useState(null);
  const [anomalyError, setAnomalyError] = useState("");
  const [anomalyLoading, setAnomalyLoading] = useState(false);
  const [anomalyHistory, setAnomalyHistory] = useState([]);

  const [dbForm, setDbForm] = useState(DB_TIME_DEFAULTS);
  const [dbResult, setDbResult] = useState(null);
  const [dbError, setDbError] = useState("");
  const [dbLoading, setDbLoading] = useState(false);
  const [dbHistory, setDbHistory] = useState([]);

  const [indexForm, setIndexForm] = useState(INDEX_DEFAULTS);
  const [indexResult, setIndexResult] = useState(null);
  const [indexError, setIndexError] = useState("");
  const [indexLoading, setIndexLoading] = useState(false);
  const [indexHistory, setIndexHistory] = useState([]);

  function navigateTo(view) {
    setActiveView(view);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function updateField(setter, key, value, isNumber = false) {
    setter((prev) => ({
      ...prev,
      [key]: isNumber ? (value === "" ? "" : Number(value)) : value
    }));
  }

  async function submitPrediction(endpoint, payload, setLoading, setError, onSuccess) {
    setLoading(true);
    setError("");
    try {
      const [res] = await Promise.all([
        fetch(`${API_BASE}${endpoint}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        }),
        new Promise((resolve) => setTimeout(resolve, 380))
      ]);
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Prediction request failed");
      onSuccess(data);
    } catch (err) {
      if (err.message === "Failed to fetch") {
        setError(
          "Could not reach the backend server. If it was asleep on Render, wait 30 seconds and try again."
        );
      } else {
        setError(err.message);
      }
    } finally {
      setLoading(false);
    }
  }

  function handleAnomalySubmit(e) {
    e.preventDefault();
    submitPrediction(
      "/api/predict/anomaly",
      anomalyForm,
      setAnomalyLoading,
      setAnomalyError,
      (data) => {
        setAnomalyResult({ ...data, snapshot: { ...anomalyForm }, runId: Date.now() });
        const isAnomaly = data.prediction === 1;
        setAnomalyHistory((prev) =>
          [
            {
              summary: `${anomalyForm.task_type} • CPU ${anomalyForm.cpu_usage}% • Eff ${anomalyForm.energy_efficiency}`,
              valueText: isAnomaly
                ? `Anomaly (${data.anomaly_probability}%)`
                : `Normal (${data.normal_probability}%)`,
              time: nowTime()
            },
            ...prev
          ].slice(0, 5)
        );
      }
    );
  }

  function handleDbSubmit(e) {
    e.preventDefault();
    submitPrediction(
      "/api/predict/database-time",
      dbForm,
      setDbLoading,
      setDbError,
      (data) => {
        setDbResult({ ...data, snapshot: { ...dbForm }, runId: Date.now() });
        setDbHistory((prev) =>
          [
            {
              summary: `${dbForm.Type} • Disk ${dbForm["Disk Read (MB)"]} MB`,
              valueText: `${data.predicted_time_seconds.toFixed(3)} s`,
              time: nowTime()
            },
            ...prev
          ].slice(0, 5)
        );
      }
    );
  }

  function handleIndexSubmit(e) {
    e.preventDefault();
    submitPrediction(
      "/api/predict/index-benefit",
      indexForm,
      setIndexLoading,
      setIndexError,
      (data) => {
        setIndexResult({ ...data, snapshot: { ...indexForm }, runId: Date.now() });
        setIndexHistory((prev) =>
          [
            {
              summary: `${indexForm.database_engine} (${indexForm.indexing_algorithm}) • ${indexForm.concurrent_clients} clients`,
              valueText: `${data.predicted_qps.toLocaleString()} QPS`,
              time: nowTime()
            },
            ...prev
          ].slice(0, 5)
        );
      }
    );
  }

  return (
    <div className="app-shell">
      <div className="light-backdrop" aria-hidden="true">
        <div className="soft-blob blob-mint" />
        <div className="soft-blob blob-peach" />
        <div className="soft-blob blob-rose" />
      </div>
      <div className="dot-pattern" aria-hidden="true" />

      <header className="topbar">
        <div className="topbar-inner">
          <button type="button" className="brand" onClick={() => navigateTo("overview")}>
            <span className="brand-icon" aria-hidden="true">
              <svg
                width="20"
                height="20"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
              >
                <ellipse cx="12" cy="5" rx="9" ry="3" />
                <path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5" />
                <path d="M3 12c0 1.66 4 3 9 3s9-1.34 9-3" />
              </svg>
            </span>
            <span className="brand-text">
              <span className="brand-title">DBML Studio</span>
              <span className="brand-subtitle">Database Intelligence Suite</span>
            </span>
          </button>

          <nav className="nav-links" aria-label="Primary Navigation">
            {[
              ["overview", "Overview"],
              ["anomaly", "Anomaly Detection"],
              ["database-time", "Query Time"],
              ["index-benefit", "Index Benefit"]
            ].map(([key, label]) => (
              <button
                key={key}
                type="button"
                className={`nav-btn ${activeView === key ? "active" : ""}`}
                onClick={() => navigateTo(key)}
              >
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="page-container">
        {activeView === "overview" && (
          <section className="view-panel" key="overview">
            <div className="hero-card">
              <div className="hero-content">
                <span className="eyebrow">
                  <span className="eyebrow-dot" />
                  Unified Database ML Workspace
                </span>
                <h1>Three Database Models in One Clean Studio</h1>
                <p>
                  Detect workload anomalies, estimate SQL query execution times, and benchmark
                  vector index throughput from one lightweight interface powered by Flask and
                  Scikit-Learn.
                </p>
                <div className="hero-actions">
                  <button
                    type="button"
                    className="btn btn-primary"
                    onClick={() => navigateTo("anomaly")}
                  >
                    Launch Anomaly Detector
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => navigateTo("database-time")}
                  >
                    Estimate Query Time
                  </button>
                </div>
              </div>
              <div className="hero-stats">
                <div className="stat-box">
                  <span className="stat-value">3</span>
                  <span className="stat-label">ML Models</span>
                </div>
                <div className="stat-box">
                  <span className="stat-value">26</span>
                  <span className="stat-label">Input Features</span>
                </div>
                <div className="stat-box">
                  <span className="stat-value">Live</span>
                  <span className="stat-label">Flask Inference</span>
                </div>
              </div>
            </div>

            <div className="overview-grid">
              <article className="model-card" style={{ "--delay": "40ms" }}>
                <div className="model-card-header">
                  <span className="badge badge-coral">Classification</span>
                  <span className="feature-count">10 Features</span>
                </div>
                <h2>System &amp; Task Anomaly Detection</h2>
                <p>
                  Classifies database and server workloads as normal or anomalous using CPU, memory,
                  network traffic, power usage, instruction count, and task metadata.
                </p>
                <ul className="meta-list">
                  <li>
                    <span>Algorithm</span>
                    <strong>Random Forest Classifier</strong>
                  </li>
                  <li>
                    <span>Output</span>
                    <strong>Normal / Anomaly + Confidence</strong>
                  </li>
                  <li>
                    <span>Endpoint</span>
                    <code>/api/predict/anomaly</code>
                  </li>
                </ul>
                <button
                  type="button"
                  className="btn btn-outline full-width"
                  onClick={() => navigateTo("anomaly")}
                >
                  Open Model Workspace
                </button>
              </article>

              <article className="model-card" style={{ "--delay": "120ms" }}>
                <div className="model-card-header">
                  <span className="badge badge-teal">Regression</span>
                  <span className="feature-count">7 Features</span>
                </div>
                <h2>Database Query Execution Time</h2>
                <p>
                  Predicts how many seconds a database query will take based on returned rows and
                  columns, CPU, RAM, disk reads, SQL operation type, and target tables.
                </p>
                <ul className="meta-list">
                  <li>
                    <span>Algorithm</span>
                    <strong>Random Forest Regressor</strong>
                  </li>
                  <li>
                    <span>Output</span>
                    <strong>Execution Time (sec &amp; ms)</strong>
                  </li>
                  <li>
                    <span>Endpoint</span>
                    <code>/api/predict/database-time</code>
                  </li>
                </ul>
                <button
                  type="button"
                  className="btn btn-outline full-width"
                  onClick={() => navigateTo("database-time")}
                >
                  Open Model Workspace
                </button>
              </article>

              <article className="model-card" style={{ "--delay": "200ms" }}>
                <div className="model-card-header">
                  <span className="badge badge-amber">Regression</span>
                  <span className="feature-count">9 Features</span>
                </div>
                <h2>Vector Index Benefit &amp; Throughput</h2>
                <p>
                  Forecasts queries per second (QPS) across vector database engines, indexing
                  algorithms, quantization methods, hardware specs, and workload scale.
                </p>
                <ul className="meta-list">
                  <li>
                    <span>Algorithm</span>
                    <strong>Random Forest Regressor</strong>
                  </li>
                  <li>
                    <span>Output</span>
                    <strong>Throughput (QPS) &amp; Compare</strong>
                  </li>
                  <li>
                    <span>Endpoint</span>
                    <code>/api/predict/index-benefit</code>
                  </li>
                </ul>
                <button
                  type="button"
                  className="btn btn-outline full-width"
                  onClick={() => navigateTo("index-benefit")}
                >
                  Open Model Workspace
                </button>
              </article>
            </div>
          </section>
        )}

        {activeView === "anomaly" && (
          <section className="view-panel" key="anomaly">
            <div className="section-header">
              <div>
                <span className="eyebrow is-coral">
                  <span className="eyebrow-dot" />
                  Model 01 &bull; Classification
                </span>
                <h1>Anomaly Detection</h1>
                <p>
                  Enter all 10 system resource and task parameters to check whether a workload
                  behaves normally or indicates an anomaly.
                </p>
              </div>
              <div className="preset-bar">
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() =>
                    setAnomalyForm({
                      cpu_usage: 42.5,
                      memory_usage: 48.0,
                      network_traffic: 450,
                      power_consumption: 220,
                      num_executed_instructions: 4800,
                      execution_time: 38.5,
                      energy_efficiency: 0.78,
                      task_type: "compute",
                      task_priority: "medium",
                      task_status: "running"
                    })
                  }
                >
                  Load Normal Sample
                </button>
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() =>
                    setAnomalyForm({
                      cpu_usage: 94.2,
                      memory_usage: 91.5,
                      network_traffic: 960,
                      power_consumption: 475,
                      num_executed_instructions: 9650,
                      execution_time: 92.0,
                      energy_efficiency: 0.08,
                      task_type: "network",
                      task_priority: "high",
                      task_status: "waiting"
                    })
                  }
                >
                  Load Anomaly Sample
                </button>
              </div>
            </div>

            <div className="workspace-grid">
              <form className="card form-card" onSubmit={handleAnomalySubmit}>
                <div className="form-group-block">
                  <h3 className="block-title">Resource &amp; Execution Metrics</h3>
                  <div className="fields-grid">
                    <div className="field">
                      <label htmlFor="a-cpu">CPU Usage (%)</label>
                      <input
                        id="a-cpu"
                        type="number"
                        step="0.01"
                        min="0"
                        max="100"
                        value={anomalyForm.cpu_usage}
                        onChange={(e) =>
                          updateField(setAnomalyForm, "cpu_usage", e.target.value, true)
                        }
                        required
                      />
                      <span className="hint">Range: 0 – 100%</span>
                    </div>
                    <div className="field">
                      <label htmlFor="a-mem">Memory Usage (%)</label>
                      <input
                        id="a-mem"
                        type="number"
                        step="0.01"
                        min="0"
                        max="100"
                        value={anomalyForm.memory_usage}
                        onChange={(e) =>
                          updateField(setAnomalyForm, "memory_usage", e.target.value, true)
                        }
                        required
                      />
                      <span className="hint">Range: 0 – 100%</span>
                    </div>
                    <div className="field">
                      <label htmlFor="a-net">Network Traffic</label>
                      <input
                        id="a-net"
                        type="number"
                        step="0.1"
                        min="0"
                        value={anomalyForm.network_traffic}
                        onChange={(e) =>
                          updateField(setAnomalyForm, "network_traffic", e.target.value, true)
                        }
                        required
                      />
                      <span className="hint">Typical: 0 – 1000 MB/s</span>
                    </div>
                    <div className="field">
                      <label htmlFor="a-pow">Power Consumption (W)</label>
                      <input
                        id="a-pow"
                        type="number"
                        step="0.1"
                        min="0"
                        value={anomalyForm.power_consumption}
                        onChange={(e) =>
                          updateField(setAnomalyForm, "power_consumption", e.target.value, true)
                        }
                        required
                      />
                      <span className="hint">Typical: 0 – 500 Watts</span>
                    </div>
                    <div className="field">
                      <label htmlFor="a-inst">Executed Instructions</label>
                      <input
                        id="a-inst"
                        type="number"
                        step="1"
                        min="0"
                        value={anomalyForm.num_executed_instructions}
                        onChange={(e) =>
                          updateField(
                            setAnomalyForm,
                            "num_executed_instructions",
                            e.target.value,
                            true
                          )
                        }
                        required
                      />
                      <span className="hint">Instruction count</span>
                    </div>
                    <div className="field">
                      <label htmlFor="a-time">Execution Time (s)</label>
                      <input
                        id="a-time"
                        type="number"
                        step="0.01"
                        min="0"
                        value={anomalyForm.execution_time}
                        onChange={(e) =>
                          updateField(setAnomalyForm, "execution_time", e.target.value, true)
                        }
                        required
                      />
                      <span className="hint">Task duration in seconds</span>
                    </div>
                    <div className="field field-full">
                      <label htmlFor="a-eff">Energy Efficiency Score</label>
                      <input
                        id="a-eff"
                        type="number"
                        step="0.01"
                        min="0"
                        max="1"
                        value={anomalyForm.energy_efficiency}
                        onChange={(e) =>
                          updateField(setAnomalyForm, "energy_efficiency", e.target.value, true)
                        }
                        required
                      />
                      <span className="hint">
                        Normalized score from 0.00 (inefficient) to 1.00 (optimal)
                      </span>
                    </div>
                  </div>
                </div>

                <div className="form-group-block">
                  <h3 className="block-title">Task Metadata</h3>
                  <div className="fields-grid three-col">
                    <div className="field">
                      <label htmlFor="a-type">Task Type</label>
                      <select
                        id="a-type"
                        value={anomalyForm.task_type}
                        onChange={(e) => updateField(setAnomalyForm, "task_type", e.target.value)}
                      >
                        <option value="compute">compute</option>
                        <option value="io">io</option>
                        <option value="network">network</option>
                      </select>
                    </div>
                    <div className="field">
                      <label htmlFor="a-prio">Task Priority</label>
                      <select
                        id="a-prio"
                        value={anomalyForm.task_priority}
                        onChange={(e) =>
                          updateField(setAnomalyForm, "task_priority", e.target.value)
                        }
                      >
                        <option value="low">low</option>
                        <option value="medium">medium</option>
                        <option value="high">high</option>
                      </select>
                    </div>
                    <div className="field">
                      <label htmlFor="a-status">Task Status</label>
                      <select
                        id="a-status"
                        value={anomalyForm.task_status}
                        onChange={(e) => updateField(setAnomalyForm, "task_status", e.target.value)}
                      >
                        <option value="running">running</option>
                        <option value="waiting">waiting</option>
                        <option value="completed">completed</option>
                      </select>
                    </div>
                  </div>
                </div>

                <div className="form-actions">
                  <button
                    type="submit"
                    className={`btn btn-primary ${anomalyLoading ? "is-loading" : ""}`}
                    disabled={anomalyLoading}
                  >
                    {anomalyLoading && <span className="btn-spinner" aria-hidden="true" />}
                    <span>{anomalyLoading ? "Analyzing Workload..." : "Run Anomaly Prediction"}</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => {
                      setAnomalyForm(ANOMALY_DEFAULTS);
                      setAnomalyError("");
                    }}
                  >
                    Reset
                  </button>
                </div>
              </form>

              <aside className="results-column">
                <div className="card result-card">
                  <div className="result-header">
                    <h3>Prediction Result</h3>
                    <span
                      className={`result-tag ${
                        anomalyLoading
                          ? "working"
                          : anomalyError
                          ? "alert"
                          : anomalyResult
                          ? anomalyResult.prediction === 1
                            ? "alert"
                            : "ok"
                          : ""
                      }`}
                    >
                      {anomalyLoading
                        ? "Predicting"
                        : anomalyError
                        ? "Error"
                        : anomalyResult
                        ? anomalyResult.prediction === 1
                          ? "Anomaly"
                          : "Normal"
                        : "Ready"}
                    </span>
                  </div>

                  {anomalyLoading ? (
                    <LoadingState
                      title="Running Anomaly Classifier..."
                      subtitle="Evaluating 10 system & task features across 100 trees"
                    />
                  ) : anomalyError ? (
                    <div className="error-banner">{anomalyError}</div>
                  ) : !anomalyResult ? (
                    <div className="result-empty">
                      Submit the 10 input metrics to classify the workload state and view probability
                      scores.
                    </div>
                  ) : (
                    <div className="result-reveal" key={anomalyResult.runId}>
                      <div
                        className={`kpi-hero ${
                          anomalyResult.prediction === 1 ? "is-anomaly" : "is-normal"
                        }`}
                      >
                        <div>
                          <div className="kpi-label">Classification Output</div>
                          <div className="kpi-value">{anomalyResult.label}</div>
                          <div className="kpi-sub">
                            Class {anomalyResult.prediction} &bull;{" "}
                            {anomalyResult.snapshot.task_type} (
                            {anomalyResult.snapshot.task_priority} priority)
                          </div>
                        </div>
                        <RadialGauge
                          percent={
                            anomalyResult.prediction === 1
                              ? anomalyResult.anomaly_probability
                              : anomalyResult.normal_probability
                          }
                          color={anomalyResult.prediction === 1 ? "#e11d48" : "#059669"}
                          label={`${Math.round(
                            anomalyResult.prediction === 1
                              ? anomalyResult.anomaly_probability
                              : anomalyResult.normal_probability
                          )}%`}
                        />
                      </div>
                      <div className="meter-stack">
                        <div className="meter-row">
                          <div className="meter-head">
                            <span>Normal Probability</span>
                            <strong>{anomalyResult.normal_probability}%</strong>
                          </div>
                          <div className="meter-track">
                            <div
                              className="meter-fill fill-emerald"
                              style={{ width: `${anomalyResult.normal_probability}%` }}
                            />
                          </div>
                        </div>
                        <div className="meter-row">
                          <div className="meter-head">
                            <span>Anomaly Probability</span>
                            <strong>{anomalyResult.anomaly_probability}%</strong>
                          </div>
                          <div className="meter-track">
                            <div
                              className="meter-fill fill-coral"
                              style={{ width: `${anomalyResult.anomaly_probability}%` }}
                            />
                          </div>
                        </div>
                      </div>
                    </div>
                  )}
                </div>

                <div className="card history-card">
                  <div className="history-header">
                    <h3>Recent Checks</h3>
                    <span className="history-count">
                      {anomalyHistory.length} {anomalyHistory.length === 1 ? "run" : "runs"}
                    </span>
                  </div>
                  <div className="history-list">
                    {anomalyHistory.length === 0 ? (
                      <p className="empty-note">No predictions run yet in this session.</p>
                    ) : (
                      anomalyHistory.map((item, idx) => (
                        <div className="history-item" key={idx}>
                          <div>
                            <div>{item.summary}</div>
                            <div className="history-meta">{item.time}</div>
                          </div>
                          <strong>{item.valueText}</strong>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              </aside>
            </div>
          </section>
        )}

        {activeView === "database-time" && (
          <section className="view-panel" key="database-time">
            <div className="section-header">
              <div>
                <span className="eyebrow">
                  <span className="eyebrow-dot" />
                  Model 02 &bull; Regression
                </span>
                <h1>Database Query Execution Time</h1>
                <p>
                  Provide query volume, system utilization, SQL clause type, and target tables to
                  estimate execution latency.
                </p>
              </div>
              <div className="preset-bar">
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() =>
                    setDbForm({
                      "Rows Returned": 250,
                      "Columns Returned": 4,
                      "CPU Used (%)": 1.2,
                      "RAM Used (MB)": 0.5,
                      "Disk Read (MB)": 15.0,
                      Type: "WHERE",
                      "Table(s)": "2010_data"
                    })
                  }
                >
                  Load Light Query
                </button>
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() =>
                    setDbForm({
                      "Rows Returned": 85000,
                      "Columns Returned": 22,
                      "CPU Used (%)": 14.5,
                      "RAM Used (MB)": 4.8,
                      "Disk Read (MB)": 480.0,
                      Type: "JOIN",
                      "Table(s)": "2015_data, 2014_data"
                    })
                  }
                >
                  Load Heavy Scan
                </button>
              </div>
            </div>

            <div className="workspace-grid">
              <form className="card form-card" onSubmit={handleDbSubmit}>
                <div className="form-group-block">
                  <h3 className="block-title">Query Volume &amp; Resource Usage</h3>
                  <div className="fields-grid">
                    <div className="field">
                      <label htmlFor="d-rows">Rows Returned</label>
                      <input
                        id="d-rows"
                        type="number"
                        step="1"
                        min="0"
                        value={dbForm["Rows Returned"]}
                        onChange={(e) =>
                          updateField(setDbForm, "Rows Returned", e.target.value, true)
                        }
                        required
                      />
                      <span className="hint">Output row count</span>
                    </div>
                    <div className="field">
                      <label htmlFor="d-cols">Columns Returned</label>
                      <input
                        id="d-cols"
                        type="number"
                        step="1"
                        min="1"
                        value={dbForm["Columns Returned"]}
                        onChange={(e) =>
                          updateField(setDbForm, "Columns Returned", e.target.value, true)
                        }
                        required
                      />
                      <span className="hint">Selected columns</span>
                    </div>
                    <div className="field">
                      <label htmlFor="d-cpu">CPU Used (%)</label>
                      <input
                        id="d-cpu"
                        type="number"
                        step="0.01"
                        min="0"
                        max="100"
                        value={dbForm["CPU Used (%)"]}
                        onChange={(e) =>
                          updateField(setDbForm, "CPU Used (%)", e.target.value, true)
                        }
                        required
                      />
                      <span className="hint">Processor utilization</span>
                    </div>
                    <div className="field">
                      <label htmlFor="d-ram">RAM Used (MB)</label>
                      <input
                        id="d-ram"
                        type="number"
                        step="0.01"
                        value={dbForm["RAM Used (MB)"]}
                        onChange={(e) =>
                          updateField(setDbForm, "RAM Used (MB)", e.target.value, true)
                        }
                        required
                      />
                      <span className="hint">Memory allocation delta</span>
                    </div>
                    <div className="field field-full">
                      <label htmlFor="d-disk">Disk Read (MB)</label>
                      <input
                        id="d-disk"
                        type="number"
                        step="0.1"
                        min="0"
                        value={dbForm["Disk Read (MB)"]}
                        onChange={(e) =>
                          updateField(setDbForm, "Disk Read (MB)", e.target.value, true)
                        }
                        required
                      />
                      <span className="hint">Data volume read from disk storage</span>
                    </div>
                  </div>
                </div>

                <div className="form-group-block">
                  <h3 className="block-title">SQL Operation &amp; Tables</h3>
                  <div className="fields-grid">
                    <div className="field">
                      <label htmlFor="d-type">Query Type</label>
                      <select
                        id="d-type"
                        value={dbForm.Type}
                        onChange={(e) => updateField(setDbForm, "Type", e.target.value)}
                      >
                        {QUERY_TYPES.map((t) => (
                          <option key={t} value={t}>
                            {t}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="field">
                      <label htmlFor="d-tables">Table(s)</label>
                      <select
                        id="d-tables"
                        value={dbForm["Table(s)"]}
                        onChange={(e) => updateField(setDbForm, "Table(s)", e.target.value)}
                      >
                        {TABLE_OPTIONS.map((t) => (
                          <option key={t} value={t}>
                            {t}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                </div>

                <div className="form-actions">
                  <button
                    type="submit"
                    className={`btn btn-primary ${dbLoading ? "is-loading" : ""}`}
                    disabled={dbLoading}
                  >
                    {dbLoading && <span className="btn-spinner" aria-hidden="true" />}
                    <span>{dbLoading ? "Estimating Time..." : "Predict Execution Time"}</span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => {
                      setDbForm(DB_TIME_DEFAULTS);
                      setDbError("");
                    }}
                  >
                    Reset
                  </button>
                </div>
              </form>

              <aside className="results-column">
                <div className="card result-card">
                  <div className="result-header">
                    <h3>Estimated Latency</h3>
                    <span
                      className={`result-tag ${
                        dbLoading ? "working" : dbError ? "alert" : dbResult ? "info" : ""
                      }`}
                    >
                      {dbLoading
                        ? "Predicting"
                        : dbError
                        ? "Error"
                        : dbResult
                        ? dbResult.predicted_time_seconds < 0.5
                          ? "Fast Query"
                          : dbResult.predicted_time_seconds < 1.5
                          ? "Moderate Load"
                          : "Heavy Execution"
                        : "Ready"}
                    </span>
                  </div>

                  {dbLoading ? (
                    <LoadingState
                      title="Calculating Query Duration..."
                      subtitle="Scanning SQL type, table load, and disk read metrics"
                    />
                  ) : dbError ? (
                    <div className="error-banner">{dbError}</div>
                  ) : !dbResult ? (
                    <div className="result-empty">
                      Enter the 7 query parameters to forecast query execution time in seconds and
                      milliseconds.
                    </div>
                  ) : (
                    <div className="result-reveal" key={dbResult.runId}>
                      <div className="kpi-hero">
                        <div>
                          <div className="kpi-label">Predicted Execution Time</div>
                          <div className="kpi-value">
                            {dbResult.predicted_time_seconds.toFixed(4)} s
                          </div>
                          <div className="kpi-sub">
                            {dbResult.predicted_time_ms} ms &bull; {dbResult.snapshot.Type} on{" "}
                            {dbResult.snapshot["Table(s)"]}
                          </div>
                        </div>
                        <RadialGauge
                          percent={Math.min(
                            100,
                            Math.round((dbResult.predicted_time_seconds / 3.5) * 100)
                          )}
                          color={
                            dbResult.predicted_time_seconds < 0.5
                              ? "#059669"
                              : dbResult.predicted_time_seconds < 1.5
                              ? "#d97706"
                              : "#e11d48"
                          }
                          label={`${dbResult.predicted_time_seconds.toFixed(2)}s`}
                        />
                      </div>
                      <div className="meter-stack">
                        <div className="meter-row">
                          <div className="meter-head">
                            <span>Relative Latency Scale (0 – 3.5s)</span>
                            <strong>
                              {Math.min(
                                100,
                                Math.round((dbResult.predicted_time_seconds / 3.5) * 100)
                              )}
                              %
                            </strong>
                          </div>
                          <div className="meter-track">
                            <div
                              className={`meter-fill ${
                                dbResult.predicted_time_seconds < 0.5
                                  ? "fill-emerald"
                                  : dbResult.predicted_time_seconds < 1.5
                                  ? "fill-amber"
                                  : "fill-coral"
                              }`}
                              style={{
                                width: `${Math.min(
                                  100,
                                  Math.round((dbResult.predicted_time_seconds / 3.5) * 100)
                                )}%`
                              }}
                            />
                          </div>
                        </div>
                      </div>
                    </div>
                  )}
                </div>

                <div className="card history-card">
                  <div className="history-header">
                    <h3>Recent Forecasts</h3>
                    <span className="history-count">
                      {dbHistory.length} {dbHistory.length === 1 ? "run" : "runs"}
                    </span>
                  </div>
                  <div className="history-list">
                    {dbHistory.length === 0 ? (
                      <p className="empty-note">No predictions run yet in this session.</p>
                    ) : (
                      dbHistory.map((item, idx) => (
                        <div className="history-item" key={idx}>
                          <div>
                            <div>{item.summary}</div>
                            <div className="history-meta">{item.time}</div>
                          </div>
                          <strong>{item.valueText}</strong>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              </aside>
            </div>
          </section>
        )}

        {activeView === "index-benefit" && (
          <section className="view-panel" key="index-benefit">
            <div className="section-header">
              <div>
                <span className="eyebrow is-amber">
                  <span className="eyebrow-dot" />
                  Model 03 &bull; Regression
                </span>
                <h1>Vector Index Benefit &amp; Throughput</h1>
                <p>
                  Configure vector dimensions, dataset scale, concurrency, database engine, index
                  algorithm, and cloud hardware to predict QPS throughput.
                </p>
              </div>
              <div className="preset-bar">
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() => setIndexForm(INDEX_DEFAULTS)}
                >
                  Load RAG Workload
                </button>
                <button
                  type="button"
                  className="btn btn-ghost"
                  onClick={() =>
                    setIndexForm({
                      vector_dimensions: 384,
                      dataset_scale_millions: 2.5,
                      top_k: 5,
                      concurrent_clients: 512,
                      database_engine: "Redis",
                      indexing_algorithm: "HNSW",
                      quantization_type: "INT8 (SQ8)",
                      hardware_config: "AWS p5.48xlarge (8x H100 80GB)",
                      use_case: "E-Commerce Hybrid Search"
                    })
                  }
                >
                  Load High Concurrency
                </button>
              </div>
            </div>

            <div className="workspace-grid">
              <form className="card form-card" onSubmit={handleIndexSubmit}>
                <div className="form-group-block">
                  <h3 className="block-title">Workload &amp; Scale Parameters</h3>
                  <div className="fields-grid">
                    <div className="field">
                      <label htmlFor="i-dim">Vector Dimensions</label>
                      <input
                        id="i-dim"
                        type="number"
                        step="1"
                        min="1"
                        value={indexForm.vector_dimensions}
                        onChange={(e) =>
                          updateField(setIndexForm, "vector_dimensions", e.target.value, true)
                        }
                        required
                      />
                      <span className="hint">Embedding size (e.g. 384, 768, 1536)</span>
                    </div>
                    <div className="field">
                      <label htmlFor="i-scale">Dataset Scale (Millions)</label>
                      <input
                        id="i-scale"
                        type="number"
                        step="0.1"
                        min="0.01"
                        value={indexForm.dataset_scale_millions}
                        onChange={(e) =>
                          updateField(setIndexForm, "dataset_scale_millions", e.target.value, true)
                        }
                        required
                      />
                      <span className="hint">Total vectors in millions</span>
                    </div>
                    <div className="field">
                      <label htmlFor="i-topk">Top-K Results</label>
                      <input
                        id="i-topk"
                        type="number"
                        step="1"
                        min="1"
                        value={indexForm.top_k}
                        onChange={(e) => updateField(setIndexForm, "top_k", e.target.value, true)}
                        required
                      />
                      <span className="hint">Nearest neighbors returned</span>
                    </div>
                    <div className="field">
                      <label htmlFor="i-clients">Concurrent Clients</label>
                      <input
                        id="i-clients"
                        type="number"
                        step="1"
                        min="1"
                        value={indexForm.concurrent_clients}
                        onChange={(e) =>
                          updateField(setIndexForm, "concurrent_clients", e.target.value, true)
                        }
                        required
                      />
                      <span className="hint">Parallel search threads</span>
                    </div>
                  </div>
                </div>

                <div className="form-group-block">
                  <h3 className="block-title">Engine, Index &amp; Infrastructure</h3>
                  <div className="fields-grid">
                    <div className="field">
                      <label htmlFor="i-engine">Database Engine</label>
                      <select
                        id="i-engine"
                        value={indexForm.database_engine}
                        onChange={(e) =>
                          updateField(setIndexForm, "database_engine", e.target.value)
                        }
                      >
                        {DATABASE_ENGINES.map((eng) => (
                          <option key={eng} value={eng}>
                            {eng}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="field">
                      <label htmlFor="i-algo">Indexing Algorithm</label>
                      <select
                        id="i-algo"
                        value={indexForm.indexing_algorithm}
                        onChange={(e) =>
                          updateField(setIndexForm, "indexing_algorithm", e.target.value)
                        }
                      >
                        {INDEX_ALGORITHMS.map((algo) => (
                          <option key={algo} value={algo}>
                            {algo}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="field">
                      <label htmlFor="i-quant">Quantization Type</label>
                      <select
                        id="i-quant"
                        value={indexForm.quantization_type}
                        onChange={(e) =>
                          updateField(setIndexForm, "quantization_type", e.target.value)
                        }
                      >
                        {QUANTIZATION_TYPES.map((q) => (
                          <option key={q} value={q}>
                            {q}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="field">
                      <label htmlFor="i-hw">Hardware Configuration</label>
                      <select
                        id="i-hw"
                        value={indexForm.hardware_config}
                        onChange={(e) =>
                          updateField(setIndexForm, "hardware_config", e.target.value)
                        }
                      >
                        {HARDWARE_CONFIGS.map((hw) => (
                          <option key={hw} value={hw}>
                            {hw}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="field field-full">
                      <label htmlFor="i-usecase">Use Case</label>
                      <select
                        id="i-usecase"
                        value={indexForm.use_case}
                        onChange={(e) => updateField(setIndexForm, "use_case", e.target.value)}
                      >
                        {USE_CASES.map((u) => (
                          <option key={u} value={u}>
                            {u}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                </div>

                <div className="form-actions">
                  <button
                    type="submit"
                    className={`btn btn-primary ${indexLoading ? "is-loading" : ""}`}
                    disabled={indexLoading}
                  >
                    {indexLoading && <span className="btn-spinner" aria-hidden="true" />}
                    <span>
                      {indexLoading ? "Benchmarking Indexes..." : "Predict Index Throughput"}
                    </span>
                  </button>
                  <button
                    type="button"
                    className="btn btn-secondary"
                    onClick={() => {
                      setIndexForm(INDEX_DEFAULTS);
                      setIndexError("");
                    }}
                  >
                    Reset
                  </button>
                </div>
              </form>

              <aside className="results-column">
                <div className="card result-card">
                  <div className="result-header">
                    <h3>Throughput Forecast</h3>
                    <span
                      className={`result-tag ${
                        indexLoading
                          ? "working"
                          : indexError
                          ? "alert"
                          : indexResult
                          ? "info"
                          : ""
                      }`}
                    >
                      {indexLoading
                        ? "Predicting"
                        : indexError
                        ? "Error"
                        : indexResult
                        ? indexResult.snapshot.database_engine
                        : "Ready"}
                    </span>
                  </div>

                  {indexLoading ? (
                    <LoadingState
                      title="Benchmarking All 5 Algorithms..."
                      subtitle="Comparing DiskANN, Flat, HNSW, IVF-PQ, and ScaNN throughput"
                    />
                  ) : indexError ? (
                    <div className="error-banner">{indexError}</div>
                  ) : !indexResult ? (
                    <div className="result-empty">
                      Submit all 9 configuration fields to predict QPS and compare indexing
                      algorithms side by side.
                    </div>
                  ) : (
                    <div className="result-reveal" key={indexResult.runId}>
                      <div className="kpi-hero">
                        <div>
                          <div className="kpi-label">Predicted Throughput</div>
                          <div className="kpi-value">
                            {indexResult.predicted_qps.toLocaleString()} QPS
                          </div>
                          <div className="kpi-sub">
                            {indexResult.snapshot.indexing_algorithm} on{" "}
                            {indexResult.snapshot.database_engine} &bull;{" "}
                            {indexResult.snapshot.dataset_scale_millions}M vectors
                          </div>
                        </div>
                        <RadialGauge
                          percent={Math.round(
                            (indexResult.predicted_qps /
                              Math.max(
                                ...indexResult.algorithm_comparison.map((a) => a.qps),
                                1
                              )) *
                              100
                          )}
                          color="#0f766e"
                          label="QPS"
                        />
                      </div>
                      <div className="algo-title">Algorithm Comparison (Current Settings)</div>
                      <div className="meter-stack">
                        {(() => {
                          const maxQps = Math.max(
                            ...indexResult.algorithm_comparison.map((a) => a.qps),
                            1
                          );
                          return [...indexResult.algorithm_comparison]
                            .sort((a, b) => b.qps - a.qps)
                            .map((item) => {
                              const pct = Math.max(4, Math.round((item.qps / maxQps) * 100));
                              const isSelected =
                                item.algorithm === indexResult.snapshot.indexing_algorithm;
                              return (
                                <div className="meter-row" key={item.algorithm}>
                                  <div className="meter-head">
                                    <span>
                                      {item.algorithm}
                                      {isSelected ? " (Selected)" : ""}
                                    </span>
                                    <strong>{item.qps.toLocaleString()} QPS</strong>
                                  </div>
                                  <div className="meter-track">
                                    <div
                                      className={`meter-fill ${
                                        isSelected ? "fill-teal" : "fill-amber"
                                      }`}
                                      style={{ width: `${pct}%` }}
                                    />
                                  </div>
                                </div>
                              );
                            });
                        })()}
                      </div>
                    </div>
                  )}
                </div>

                <div className="card history-card">
                  <div className="history-header">
                    <h3>Recent Benchmarks</h3>
                    <span className="history-count">
                      {indexHistory.length} {indexHistory.length === 1 ? "run" : "runs"}
                    </span>
                  </div>
                  <div className="history-list">
                    {indexHistory.length === 0 ? (
                      <p className="empty-note">No predictions run yet in this session.</p>
                    ) : (
                      indexHistory.map((item, idx) => (
                        <div className="history-item" key={idx}>
                          <div>
                            <div>{item.summary}</div>
                            <div className="history-meta">{item.time}</div>
                          </div>
                          <strong>{item.valueText}</strong>
                        </div>
                      ))
                    )}
                  </div>
                </div>
              </aside>
            </div>
          </section>
        )}
      </main>
    </div>
  );
}
