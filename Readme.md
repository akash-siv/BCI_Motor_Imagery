# BCI Motor Imagery — Production EEG Data Platform

A production-scale data engineering and MLOps platform for real-time Brain-Computer Interface (BCI) signal processing. Built on the [PhysioNet EEG Motor Movement/Imagery Dataset](https://physionet.org/content/eegmmidb/1.0.0/) (109 subjects, 64 channels, 160 Hz).

The system streams simulated EEG signals through a full medallion lakehouse pipeline — from raw brain signals to classified motor imagery predictions — using industry-standard tools: Kafka, Spark Structured Streaming, Delta Lake, Airflow, and MLflow.

---

## What is Motor Imagery?

When a person imagines moving their left or right hand (without actually moving), the brain produces distinct electrical patterns detectable by EEG electrodes. BCI systems exploit this to let people control devices — prosthetics, wheelchairs, computers — using thought alone.

This project classifies three states:

| Label | Meaning |
|---|---|
| T0 | Rest — no movement imagined |
| T1 | Left-hand motor imagery |
| T2 | Right-hand motor imagery |

---

## Architecture

![BCI Platform Architecture](bci_platform_architecture.svg)

```mermaid
flowchart TD
    classDef source  fill:#132d1a,stroke:#2d9e57,color:#6fcf8a
    classDef kafka   fill:#4a1a0a,stroke:#c94019,color:#f09a6e
    classDef spark   fill:#221d5a,stroke:#6e69c4,color:#bbb8f0
    classDef mlflow  fill:#0e2a4a,stroke:#4a9ed4,color:#a0cce8
    classDef airflow fill:#0a2a40,stroke:#0072ce,color:#5ab4f0
    classDef delta   fill:#053328,stroke:#0e8060,color:#3ed6a0

    SIM["EEG Simulator\neeg_kafka_producer.py\n────────────────────\n64 channels × 1000 samples\n4-second epochs · 250 Hz\nPink noise + task modulation"]:::source

    K1[("Kafka\neeg-raw-stream")]:::kafka

    SP["Spark Structured Streaming · eeg_streaming.py\n────────────────────────────────────────\nBandpass 8–30 Hz  ·  Notch 50 Hz\nPSD + Band Power  ·  Quality gate ≥ 75%\ntrigger: 4 s  ·  checkpoint → S3"]:::spark

    K2[("Kafka\neeg-processed-stream")]:::kafka

    IC["EEGNet Inference Consumer · eeg_inference_consumer.py\n────────────────────────────────────────────────────\nTemporal Conv → Depthwise Spatial → Separable Conv\npredicted_label: T1 / T2  ·  confidence: 0.0 – 1.0\npandas_udf  ·  lru_cache per executor"]:::spark

    MLR["MLflow Model Registry\n──────────────────\nDatabricks Unity Catalog\nmodels:/EEGNet/Production\nOptuna HPO · 60 trials"]:::mlflow

    K3[("Kafka\neeg-inferred-stream")]:::kafka

    subgraph AIRFLOW["Airflow  ·  eeg_medallion_pipeline  ·  @hourly  ·  SparkSubmitOperator"]
        direction LR
        AB["Bronze Ingest\nbronze_ingest.py\nRaw epoch archive"]:::airflow
        AS["Silver Ingest\nsilver_process.py\nProcessed archive"]:::airflow
        AG["Gold Aggregate\ngold_aggregate.py\ngroupBy · count · avg confidence"]:::airflow
        AB --> AS --> AG
    end

    subgraph LAKE["Delta Lake  ·  S3 / MinIO  ·  ACID · Time-travel · Schema enforcement"]
        direction LR
        DB[("Bronze\neeg_epochs\nraw JSON")]:::delta
        DS[("Silver\neeg_processed\nbandpass + PSD")]:::delta
        DG[("Gold\neeg_features\nhourly aggregates")]:::delta
    end

    SIM      -->|"JSON  64×1000 floats"| K1
    K1       -->|"readStream"| SP
    SP       -->|"writeStream  processed features"| K2
    K2       -->|"readStream"| IC
    MLR      -. "load once\nper executor" .-> IC
    IC       -->|"writeStream  label + confidence"| K3

    K1 -. "batch read  past 1 h" .-> AB
    K2 -. "batch read  past 1 h" .-> AS
    K3 -. "batch read  past 1 h" .-> AG

    AB -->|"Delta append"| DB
    AS -->|"Delta append"| DS
    AG -->|"Delta append"| DG
```

**Two paths run in parallel.** The real-time path (producer → Spark → inference) runs continuously, epoch by epoch. Airflow is entirely off the hot path — it reads bounded 1-hour windows from each Kafka topic and archives to Delta Lake once per hour. Kafka acts as the durable buffer between both paths.

---

## Medallion Lakehouse

All layers use Delta Lake on S3 (MinIO locally), providing ACID transactions, time-travel queries, and schema enforcement.

| Layer | Source Kafka Topic | Contents | Purpose |
|---|---|---|---|
| Bronze | `eeg-raw-stream` | Raw epochs, unmodified | Audit trail, full replay |
| Silver | `eeg-processed-stream` | Bandpass + notch filtered, PSD, band power | Feature store for model retraining |
| Gold | `eeg-inferred-stream` | Per-subject/session hourly aggregates + inference results | Dashboards, BCI performance reports |

---

## Stack

| Layer | Technology |
|---|---|
| Data generation | Python — NumPy, SciPy |
| Streaming transport | Apache Kafka (KRaft, no Zookeeper) |
| Real-time processing | Apache Spark Structured Streaming 3.5 |
| Deep learning | EEGNet — TensorFlow/Keras |
| Experiment tracking | MLflow on Databricks |
| Batch orchestration | Apache Airflow 2.9 (CeleryExecutor) |
| Storage format | Delta Lake 3.2 |
| Object storage | AWS S3 / MinIO (local dev) |
| Infrastructure | Docker Compose |

---

## Project Structure

```
.
├── config.py                        # Single source of truth — reads from .env
├── docker-compose.yml               # Full local stack (Kafka, Spark, Airflow, MinIO)
├── requirements.txt
│
├── kafka/
│   ├── eeg_kafka_producer.py        # EEG simulator + Kafka producer
│   └── stream_simulator.py
│
├── spark/
│   ├── schemas.py                   # PySpark schemas for all Kafka topics
│   ├── signal_processing.py         # Bandpass, notch, PSD, band-power UDFs
│   └── ml/
│       ├── eeg_streaming.py         # Spark Structured Streaming — signal processing
│       ├── eeg_inference_consumer.py# Spark Structured Streaming — EEGNet inference
│       └── inference.py             # pandas_udf wrapping MLflow model
│
├── airflow/
│   ├── Dockerfile
│   ├── dags/
│   │   └── eeg_pipeline_dag.py      # Medallion DAG — Bronze → Silver → Gold (hourly)
│   └── spark_jobs/
│       ├── bronze_ingest.py         # Kafka batch → Bronze Delta Lake
│       ├── silver_process.py        # Kafka batch → Silver Delta Lake
│       └── gold_aggregate.py        # Kafka batch → Gold Delta Lake (aggregated)
│
├── notebooks/
│   ├── EEG_channel_selection.ipynb  # EEGNet training + MLflow + channel selection
│   └── EEG_HPO.ipynb                # Optuna HPO — 60-trial two-stage search
│
└── decorators/
    └── decorators.py                # @timer and @logger utilities
```

---

## Local Setup

### Prerequisites

- Docker Desktop
- Python 3.10+
- A Databricks workspace (for MLflow model registry)

### 1. Clone and configure

```bash
git clone <repo-url>
cd BCI_Motor_Imagery

cp .env.example .env
# Edit .env — fill in DATABRICKS_HOST, DATABRICKS_TOKEN, and generate a Fernet key:
python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
```

### 2. Start the full stack

```bash
docker compose up -d
```

This starts Kafka, MinIO, Spark (master + worker), Postgres, Redis, and all Airflow services. Wait ~60 seconds for Airflow to initialise.

| Service | URL |
|---|---|
| Airflow UI | http://localhost:8080 (admin / airflow) |
| Spark UI | http://localhost:8081 |
| MinIO Console | http://localhost:9001 (minioadmin / minioadmin) |

### 3. Install Python dependencies (for running scripts locally)

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Start the real-time pipeline

Each command runs in a separate terminal:

```bash
# Terminal 1 — stream simulated EEG to Kafka
python kafka/eeg_kafka_producer.py

# Terminal 2 — Spark signal processing
python -m spark.ml.eeg_streaming

# Terminal 3 — EEGNet inference
python -m spark.ml.eeg_inference_consumer
```

Airflow picks up automatically and runs the Bronze → Silver → Gold DAG (`eeg_medallion_pipeline`) on the hour.

---

## Model — EEGNet

EEGNet is a compact convolutional neural network purpose-built for EEG classification:

```
Input (batch, 64 channels, 1000 samples, 1)
  → Temporal Conv (learns frequency filters)
  → Depthwise Spatial Conv (learns channel-specific patterns)
  → Separable Conv (feature combination)
  → Softmax
```

**Training** (see `notebooks/`):
- Dataset: PhysioNet EEGMMIDB — 109 subjects, left/right hand imagery (Tasks 1, 3, 7, 8, 11, 12)
- Split: 87 train / 11 val / 11 test subjects (subject-wise, no data leakage)
- HPO: Optuna two-stage search — Stage A: 60 trials on 50% data subset, Stage B: retrain top-3 on full set
- Tracking: MLflow on Databricks (experiment ID, hyperparameters, metrics, model artifact)
- Target accuracy: 96%

The trained model is registered in the Databricks MLflow Model Registry as `EEGNet/Production` and loaded at runtime by the Spark inference consumer.

---

## Configuration

All configuration lives in `config.py`, which reads from `.env`. Nothing is hardcoded in the pipeline scripts.

Key environment variables:

| Variable | Required | Description |
|---|---|---|
| `KAFKA_BOOTSTRAP_SERVERS` | Yes | Broker address (e.g. `localhost:9092`) |
| `DATABRICKS_HOST` | Yes | Databricks workspace URL |
| `DATABRICKS_TOKEN` | Yes | Personal access token |
| `S3_PATH` | Yes | S3/MinIO base path for checkpoints |
| `AIRFLOW__CORE__FERNET_KEY` | Yes | Generated Fernet key for Airflow |
| `MINIO_ACCESS_KEY` | No | Default: `minioadmin` |
| `MINIO_SECRET_KEY` | No | Default: `minioadmin` |
| `MLFLOW_MODEL_URI` | No | Default: `models:/EEGNet/Production` |
| `S3_BRONZE` | No | Default: `s3a://eeg-data/bronze/eeg_epochs` |
| `S3_SILVER` | No | Default: `s3a://eeg-data/silver/eeg_processed` |
| `S3_GOLD` | No | Default: `s3a://eeg-data/gold/eeg_features` |

See `.env.example` for the full list.

---

## EEG Signal Simulator

The `EEGSimulator` class (`kafka/eeg_kafka_producer.py`) generates physiologically realistic synthetic EEG without requiring a real headset:

- **Pink noise** — matches the 1/f spectral profile of real brain signals
- **Alpha (10 Hz)** — elevated during rest (T0), suppressed during imagery
- **Mu (12 Hz) and Beta (20 Hz)** — event-related desynchronisation on motor cortex channels (indices 17–27) during T1/T2
- **Artifact injection** — 5% per-channel probability of muscle artifact spike per epoch

Each epoch is 64 channels × 1000 samples (4 seconds at 250 Hz) serialised as JSON and published to Kafka every 4 seconds.

---

## Dataset

**PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB v1.0.0)**

- 109 subjects, 64 EEG channels, 160 Hz sampling rate, `.edf` format
- Tasks used: runs 3, 4, 7, 8, 11, 12 (left/right hand motor imagery)
- Subject-wise 80/10/10 split: 87 train / 11 val / 11 test

Download: https://physionet.org/content/eegmmidb/1.0.0/

