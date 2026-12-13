# Digital Fatigue Analytics

Digital Fatigue Analytics is an interactive machine learning workbench for **Digital Fatigue Detection**, modernized from legacy Python/Streamlit pipelines into a fast, client-side React, TypeScript, and Tailwind CSS application.

Every statistical calculation, normalization step, classifier training run, diagnostic curve, and live prediction is computed directly in the browser from the bundled cohort datasets.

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

PulseMetric implements both analytical formulations from the original project:

1. **5-Tier Pipeline (9 Core Features)**
   - **Strain features (+)**: `daily_usage_hours`, `screen_time_before_bed`, `phone_checks_per_day`, `anxiety_level`, `depression_level`, `addiction_level`, `time_on_social_media`
   - **Protective features (−)**: `sleep_hours`, `exercise_hours`
   - Features are normalized via `MinMaxScaler`, summed into a continuous `fatigue_index`, and binned into 5 equal-width tiers: `Very Low`, `Low`, `Medium`, `High`, and `Very High`.

2. **3-Tier Benchmark Pipeline (12 Extended Features)**
   - Extends the 9 core features with `academic_performance`, `self_esteem`, and `family_communication` (or `sleep_quality`, `happiness_score`, and `focus_score` on `Data1.csv`) and segments records into `Low`, `Medium`, and `High` fatigue tiers.

---

## Tech Stack

- **Frontend**: React 19, TypeScript, Vite, Tailwind CSS v4
- **Icons**: Lucide React
- **Client-Side ML & Statistics**: Custom TypeScript implementations of MinMaxScaler, StandardScaler, CART Decision Trees, Bootstrap Random Forest, Multinomial Softmax Logistic Regression, Random Fourier Feature RBF-SVM, Pearson Correlation, ROC/AUC, and Precision-Recall integration.

---

## Local Development

```bash
# Install dependencies
npm install

# Start development server on port 3000
npm run dev

# Type-check and lint
npm run lint

# Build production bundle
npm run build
```
