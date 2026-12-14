# Embedded Software Diagnostic Report Classification

UCSC Extension AI Program Capstone (Fall 2026) — Sujatha Bandasudhachandran

Classifies embedded software diagnostic reports (DTC-style fault reports) by
**severity** (Critical / High / Medium / Low) and **subsystem**
(Powertrain / Chassis / Network / Body) to assist human triage.

## Results (macro-F1, held-out test)

| Model | Severity | Subsystem |
|---|---|---|
| TF-IDF + Logistic Regression (baseline) | 0.488 | 0.551 |
| DistilBERT (deployed) | 0.908 | 0.946 |

Deployed pair: class-weights severity model + focal-loss subsystem model.
Load tested with Locust (1–50 users): median latency 370–1,200 ms,
14.4 req/s at 50 users, 0% failures once warm.

## Live service

https://dtc-classifier-1066418583349.us-central1.run.app/health
FastAPI + Docker on Google Cloud Run (scales to zero).

POST https://dtc-classifier-1066418583349.us-central1.run.app/predict

Example:

    curl -X POST https://dtc-classifier-1066418583349.us-central1.run.app/predict \
      -H "Content-Type: application/json" \
      -d '{"text": "P0300 random/multiple cylinder misfire detected, engine shaking at idle"}'

Note: opening /predict in a browser shows {"detail":"Method Not Allowed"}
because it only accepts POST. To test in the browser, use the interactive
docs: https://dtc-classifier-1066418583349.us-central1.run.app/docs
(POST /predict → Try it out → Execute).

## Notebooks (run in order in Colab)

1. `01_data_and_eda_final.ipynb` — data merge, cleanup, EDA
2. `02_baseline.ipynb` — TF-IDF + Logistic Regression
3. `03_distilbert_training.ipynb` — DistilBERT fine-tuning (T4 GPU)
4. `04_evaluation.ipynb` — evaluation vs baseline
5. `05_api_service.ipynb` — FastAPI service
6. `06_deploy_and_load_test.ipynb` — Cloud Run deploy + Locust load test

Data, models, and metrics are carried between sessions in a Google Drive
folder (`DTC_class_report_project`). Model weights are not in this repo.

## Data

- Primary: Hugging Face `RRK1987/automotive-dtc-finetune` (MIT), ~140 records
- Merged: MechanicDB OBD2 repair sample (ODbL), +62 codes → 202 records,
  97 unique DTCs. Merged/synthetic rows are training-only; test folds are
  real-only, grouped by DTC.
