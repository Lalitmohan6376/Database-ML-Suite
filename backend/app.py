import os
from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
FRONTEND_DIR = BASE_DIR / "frontend" / "dist"

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
CORS(app)

anomaly_model = joblib.load(MODELS_DIR / "anomaly_detection_model.pkl")
database_time_model = joblib.load(MODELS_DIR / "database_time_model.pkl")
index_benefit_model = joblib.load(MODELS_DIR / "index_benefit_model.pkl")

INDEX_ALGORITHMS = ["DiskANN", "Flat", "HNSW", "IVF-PQ", "ScaNN"]


def parse_float(data, key):
    if key not in data or data[key] == "" or data[key] is None:
        raise ValueError(f"Missing required field: {key}")
    return float(data[key])


def parse_text(data, key):
    if key not in data or data[key] == "" or data[key] is None:
        raise ValueError(f"Missing required field: {key}")
    return str(data[key])


@app.route("/")
def serve_index():
    if (FRONTEND_DIR / "index.html").exists():
        return send_from_directory(app.static_folder, "index.html")
    return jsonify({
        "status": "ok",
        "message": "DBML Studio Flask API is running",
        "endpoints": [
            "/api/health",
            "/api/predict/anomaly",
            "/api/predict/database-time",
            "/api/predict/index-benefit"
        ]
    })


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "models": ["anomaly_detection", "database_time", "index_benefit"]
    })


@app.route("/api/predict/anomaly", methods=["POST"])
def predict_anomaly():
    data = request.get_json(silent=True) or {}
    try:
        row = {
            "cpu_usage": parse_float(data, "cpu_usage"),
            "memory_usage": parse_float(data, "memory_usage"),
            "network_traffic": parse_float(data, "network_traffic"),
            "power_consumption": parse_float(data, "power_consumption"),
            "num_executed_instructions": parse_float(data, "num_executed_instructions"),
            "execution_time": parse_float(data, "execution_time"),
            "energy_efficiency": parse_float(data, "energy_efficiency"),
            "task_type": parse_text(data, "task_type"),
            "task_priority": parse_text(data, "task_priority"),
            "task_status": parse_text(data, "task_status")
        }
    except (ValueError, TypeError) as err:
        return jsonify({"error": str(err)}), 400

    df = pd.DataFrame([row])
    pred = int(anomaly_model.predict(df)[0])
    proba = anomaly_model.predict_proba(df)[0]

    return jsonify({
        "prediction": pred,
        "label": "Anomaly Detected" if pred == 1 else "Normal Operation",
        "normal_probability": round(float(proba[0]) * 100, 2),
        "anomaly_probability": round(float(proba[1]) * 100, 2)
    })


@app.route("/api/predict/database-time", methods=["POST"])
def predict_database_time():
    data = request.get_json(silent=True) or {}
    try:
        row = {
            "Rows Returned": parse_float(data, "Rows Returned"),
            "Columns Returned": parse_float(data, "Columns Returned"),
            "CPU Used (%)": parse_float(data, "CPU Used (%)"),
            "RAM Used (MB)": parse_float(data, "RAM Used (MB)"),
            "Disk Read (MB)": parse_float(data, "Disk Read (MB)"),
            "Type": parse_text(data, "Type"),
            "Table(s)": parse_text(data, "Table(s)")
        }
    except (ValueError, TypeError) as err:
        return jsonify({"error": str(err)}), 400

    df = pd.DataFrame([row])
    pred_seconds = float(database_time_model.predict(df)[0])

    return jsonify({
        "predicted_time_seconds": round(pred_seconds, 4),
        "predicted_time_ms": round(pred_seconds * 1000, 2)
    })


@app.route("/api/predict/index-benefit", methods=["POST"])
def predict_index_benefit():
    data = request.get_json(silent=True) or {}
    try:
        row = {
            "vector_dimensions": parse_float(data, "vector_dimensions"),
            "dataset_scale_millions": parse_float(data, "dataset_scale_millions"),
            "top_k": parse_float(data, "top_k"),
            "concurrent_clients": parse_float(data, "concurrent_clients"),
            "database_engine": parse_text(data, "database_engine"),
            "indexing_algorithm": parse_text(data, "indexing_algorithm"),
            "quantization_type": parse_text(data, "quantization_type"),
            "hardware_config": parse_text(data, "hardware_config"),
            "use_case": parse_text(data, "use_case")
        }
    except (ValueError, TypeError) as err:
        return jsonify({"error": str(err)}), 400

    df = pd.DataFrame([row])
    predicted_qps = float(index_benefit_model.predict(df)[0])

    compare_rows = [dict(row, indexing_algorithm=algo) for algo in INDEX_ALGORITHMS]
    compare_preds = index_benefit_model.predict(pd.DataFrame(compare_rows))
    comparison = [
        {"algorithm": algo, "qps": round(float(score), 2)}
        for algo, score in zip(INDEX_ALGORITHMS, compare_preds)
    ]

    return jsonify({
        "predicted_qps": round(predicted_qps, 2),
        "algorithm_comparison": comparison
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
