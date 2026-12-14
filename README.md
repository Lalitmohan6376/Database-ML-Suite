# DBML Studio — Database ML Suite

Unified web application combining three database machine learning models using a **Flask** backend and **React + Vite** frontend.

## Models Included
1. **Anomaly Detection** (`models/anomaly_detection_model.pkl`) — Random Forest Classifier predicting normal vs. anomalous system/database workloads using 10 features.
2. **Database Query Execution Time** (`models/database_time_model.pkl`) — Random Forest Regressor estimating SQL query execution time (seconds & ms) using 7 features.
3. **Vector Index Benefit & Throughput** (`models/index_benefit_model.pkl`) — Random Forest Regressor predicting vector search throughput (QPS) and comparing 5 indexing algorithms across 9 features.

## Project Structure
- `models/` — Pre-trained scikit-learn `.pkl` pipelines
- `backend/` — Flask API server (`app.py`, `requirements.txt`)
- `frontend/` — React + Vite single-page web app
- `docs/` — Three separate simple-English project guide PDFs

## How to Run

### 1. Start the Flask Backend
```powershell
pip install -r backend/requirements.txt
python backend/app.py
```

### 2. Start the React Frontend
```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser.
