# Digital Fatigue Analytics

Digital Fatigue Analytics is an interactive machine learning workbench for **Digital Fatigue Detection**, built as a fast React + Tailwind CSS frontend backed by a Python/scikit-learn ML API (FastAPI).

Every statistical calculation, normalization step, classifier training run, diagnostic curve, and live prediction is computed server-side in Python from the bundled cohort datasets and served to the browser over a JSON API.

---

## Key Features

- **Dual-Cohort Switching**: Seamlessly toggle between the primary **Student Digital Wellness Cohort** (`Data2.csv`, 3,000 records) and the extended **General Population Cohort** (`Data1.csv`, 3,500 records).
- **Cohort Overview**: High-density KPI strip, 5-tier fatigue distribution, demographic breakdown by grade/role, and primary usage context analysis.
- **Exploratory Data Analysis (EDA)**:
  - Interactive Tukey **Box-and-Whisker Plot** for total daily screen exposure (`(daily_usage_hours + screen_time_before_bed + time_on_social_media) × 60`) with IQR, median, mean, and outlier markers.
  - Switchable **5-Tier** (`model7`) and **3-Tier** (`model6`) target distributions.
  - Interactive **Pearson Correlation Matrix** (`9×9` core and `12×12` extended) with exact cell hover inspection and top pairwise associations.
- **Multi-Model Evaluation**:
  - Deterministic `80/20` train/test split (`seed = 42`) with `StandardScaler` fit isolation.
  - Side-by-side comparison of **Random Forest**, **Multinomial Logistic Regression**, **SVM (RBF Kernel Approximation)**, and **Decision Tree** classifiers with Accuracy, Macro F1, Precision, Recall, and fit timing.
  - Interactive **Confusion Matrix**, **Random Forest Gini Feature Importance**, **Multi-Class ROC Curves (AUC)**, **Multi-Class Precision-Recall Curves (AP)**, and filterable **Holdout Error Analysis**.
- **Interactive Fatigue Predictor**:
  - Real-time behavioral assessment inputs with quick scenario presets (*Well-Rested Baseline*, *Moderate Screen Load*, *High Late-Night Strain*).
  - Outputs predicted fatigue tier, descriptive interpretation, normalized continuum index, full class probability bars, and per-factor strain vs. protective buffer attribution.
- **Dataset Explorer & Export**: Searchable, tier-filterable, paginated view across all records with one-click export of enriched fatigue scores to CSV.
- **Light & Dark Themes**: Accessible high-contrast workspace supporting both light and dark modes.

---

## Screenshots

_All screenshots are captured from the current React + Python build._

### Overview Dashboard
![Overview Dashboard](docs/screenshots/overview.png)

### Exploratory Data Analysis (EDA)
![Exploratory Data Analysis](docs/screenshots/exploratory_analysis.png)

### Model Evaluation & Diagnostics (Light & Dark Mode)
![Model Evaluation](docs/screenshots/model_evaluation.png)

![Model Evaluation Dark Mode](docs/screenshots/model_evaluation_dark.png)

### Live Digital Fatigue Predictor
![Fatigue Predictor](docs/screenshots/fatigue_predictor.png)

### Dataset Explorer
![Dataset Explorer](docs/screenshots/dataset_explorer.png)

---

## Methodology & Pipelines

Digital Fatigue Analytics implements both analytical formulations from the original project:

1. **5-Tier Pipeline (9 Core Features)**
   - **Strain features (+)**: `daily_usage_hours`, `screen_time_before_bed`, `phone_checks_per_day`, `anxiety_level`, `depression_level`, `addiction_level`, `time_on_social_media`
   - **Protective features (−)**: `sleep_hours`, `exercise_hours`
   - Features are normalized via `MinMaxScaler`, summed into a continuous `fatigue_index`, and binned into 5 equal-width tiers: `Very Low`, `Low`, `Medium`, `High`, and `Very High`.

2. **3-Tier Benchmark Pipeline (12 Extended Features)**
   - Extends the 9 core features with `academic_performance`, `self_esteem`, and `family_communication` (or `sleep_quality`, `happiness_score`, and `focus_score` on `Data1.csv`) and segments records into `Low`, `Medium`, and `High` fatigue tiers.

---

## Project Structure

```
.
├─ backend/                # Python ML + statistics API (FastAPI)
│  ├─ main.py             # API routes: /api/health, /api/workspace, /api/predict
│  ├─ analysis.py         # EDA, fatigue index, tiers, correlations, demographics
│  ├─ modeling.py         # model training, evaluation, ROC/PR, live inference
│  ├─ data.py             # CSV loading + normalization
│  └─ constants.py        # tier definitions, feature specs, colors
├─ public/assets/aistudio/  # Bundled cohort datasets (Data1.csv, Data2.csv)
├─ src/                   # React frontend (JavaScript/JSX)
│  ├─ App.jsx             # App shell, navigation, dataset + theme switching
│  ├─ api.js              # Fetch client for the Python backend
│  ├─ constants.js        # Shared tier labels/colors
│  └─ components/         # Overview, EDA, Evaluation, Predictor, Dataset Explorer, Charts
├─ docs/screenshots/      # README screenshots
├─ index.html
├─ vite.config.js         # Vite config + /api dev proxy + Tailwind
├─ requirements.txt       # Python backend dependencies
└─ package.json           # Frontend dependencies + scripts
```

---

## API

The Python backend exposes a small JSON API (interactive docs at `http://localhost:8000/docs`):

| Method | Endpoint | Description |
| ------ | -------- | ----------- |
| `GET`  | `/api/health` | Service health check |
| `GET`  | `/api/workspace/{dataset_id}` | Full analysis + trained pipeline results for `data1` or `data2` |
| `POST` | `/api/predict/{dataset_id}/{mode}` | Live prediction; body `{ "values": { ... } }` |

`mode` is `model7_5tier` (9 features, 5 tiers) or `model6_3tier` (12 features, 3 tiers).

---

## Tech Stack

- **Frontend**: React 19 (JavaScript/JSX), Vite, Tailwind CSS v4
- **Icons**: Lucide React
- **Backend**: Python, FastAPI + Uvicorn
- **ML & Statistics**: pandas, NumPy, scikit-learn — MinMax/Standard scaling, Random Forest, Multinomial Logistic Regression, RBF SVM, Decision Tree, Pearson correlation, ROC/AUC, and Precision-Recall curves. All computation runs server-side in Python and is served to the React client over a JSON API.

---

## Local Development

The app runs as two processes: a Python ML backend (port 8000) and the Vite frontend (port 3000). The frontend proxies `/api` requests to the backend.

```bash
# 1. Install frontend dependencies
npm install

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Start the Python API (terminal 1)
npm run backend
#    -> http://localhost:8000  (API docs at /docs)

# 4. Start the frontend dev server (terminal 2)
npm run dev
#    -> http://localhost:3000

# Build production bundle
npm run build
```

The Vite proxy forwards `/api/*` to `http://localhost:8000`. To point at a
different backend, set `VITE_API_BASE` (e.g. `VITE_API_BASE=http://localhost:8000`) when building/running.
