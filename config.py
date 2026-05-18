"""
config.py
---------
Single source of truth for all EEG pipeline configuration.
Reads environment-specific values from .env.
All other modules import from here — nothing is hardcoded elsewhere.
"""

import os
from datetime import datetime, timezone
from pathlib import Path
from dotenv import load_dotenv

# ── Load .env file ────────────────────────────────────────────────────────────
# Looks for .env in the same directory as this file.
# override=False means existing shell environment variables take precedence,
# which is useful in CI/CD or Docker where env vars are injected directly.
_env_path = Path(__file__).parent / ".env"
load_dotenv(dotenv_path=_env_path, override=False)


def _require(key: str) -> str:
    """Read a required env var — raises clearly if it's missing."""
    value = os.getenv(key)
    if not value:
        raise EnvironmentError(
            f"Required environment variable '{key}' is not set. "
            f"Check your .env file at {_env_path}"
        )
    return value


def _optional(key: str, default: str) -> str:
    """Read an optional env var with a fallback default."""
    return os.getenv(key, default)


# ─────────────────────────────────────────────────────────────────────────────
# KAFKA
# ─────────────────────────────────────────────────────────────────────────────

KAFKA_BOOTSTRAP_SERVERS: str = _require("KAFKA_BOOTSTRAP_SERVERS")
KAFKA_TOPIC: str = _require("KAFKA_TOPIC")

# How long kafka-python waits for broker acknowledgement (ms)
KAFKA_REQUEST_TIMEOUT_MS: int = int(_optional("KAFKA_REQUEST_TIMEOUT_MS", "10000"))
KAFKA_MAX_REQUEST_SIZE: int = 2 * 1024 * 1024  # 2MB — fits one raw epoch
KAFKA_COMPRESSION: str = "gzip"  # cuts JSON size ~65%
KAFKA_ACKS: str = "all"
KAFKA_RETRIES: int = 5
KAFKA_RETRY_BACKOFF_MS: int = 300
KAFKA_LINGER_MS: int = 10

# ─────────────────────────────────────────────────────────────────────────────
# SUBJECT / SESSION IDENTITY
# ─────────────────────────────────────────────────────────────────────────────

SUBJECT_ID: str = _require("SUBJECT_ID")
DEVICE_ID: str = _require("DEVICE_ID")
SCHEMA_VERSION: str = "1.0"

# Session ID is generated once at startup — combines subject + date + run number.
# Format: S001_2026-05-17_run01
# In production this would come from the experiment control software.
SESSION_ID: str = (
    f"{SUBJECT_ID}"
    f"_{datetime.now(timezone.utc).strftime('%Y-%m-%d')}"
    f"_run01"
)

# ─────────────────────────────────────────────────────────────────────────────
# EEG SIGNAL PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────

SAMPLE_RATE_HZ: int = 250
EPOCH_DURATION_S: int = 4
N_SAMPLES_PER_EPOCH: int = SAMPLE_RATE_HZ * EPOCH_DURATION_S  # 1000
N_CHANNELS: int = 64

# Motor imagery task labels
# T0 = rest, T1 = left hand imagery, T2 = right hand imagery
TASK_LABELS: list[str] = ["T0", "T1", "T2"]

# Standard 10-10 system — 64 channels matching PhysioNet EEGMMIDB exactly
CHANNEL_NAMES: list[str] = [
    # Frontopolar (3)
    "Fp1", "Fpz", "Fp2",
    # Anterior Frontal (5)
    "AF7", "AF3", "AFz", "AF4", "AF8",
    # Frontal (9)
    "F7", "F5", "F3", "F1", "Fz", "F2", "F4", "F6", "F8",
    # Frontocentral / Frontotemporal (9)
    "FT7", "FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "FT8",
    # Central / Temporal (11)
    "T9", "T7", "C5", "C3", "C1", "Cz", "C2", "C4", "C6", "T8", "T10",
    # Centroparietal / Temporoparietal (9)
    "TP7", "CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "TP8",
    # Parietal (9)
    "P7", "P5", "P3", "P1", "Pz", "P2", "P4", "P6", "P8",
    # Parieto-occipital (5)
    "PO7", "PO3", "POz", "PO4", "PO8",
    # Occipital / Inion (4)
    "O1", "Oz", "O2", "Iz",
]

# Motor cortex channel indices (Central/Temporal strip in the list above)
# Used by EEGSimulator to apply mu/beta suppression to the right channels
MOTOR_CHANNEL_INDICES: tuple[int, int] = (17, 27)  # inclusive range

# Validation — catches any accidental edit to the list above at import time
assert len(CHANNEL_NAMES) == N_CHANNELS, (
    f"CHANNEL_NAMES has {len(CHANNEL_NAMES)} entries but N_CHANNELS={N_CHANNELS}"
)

# ─────────────────────────────────────────────────────────────────────────────
# SIMULATOR PARAMETERS
# ─────────────────────────────────────────────────────────────────────────────

# Amplitude threshold above which a channel is flagged as artifact (µV)
ARTIFACT_THRESHOLD_UV: float = 80.0

# Probability of injecting a muscle artifact on any given channel per epoch
ARTIFACT_PROBABILITY: float = 0.05

# Random seed for the simulator — set to None for true randomness
SIMULATOR_RNG_SEED: int = 42

# ─────────────────────────────────────────────────────────────────────────────
# ENVIRONMENT
# ─────────────────────────────────────────────────────────────────────────────

ENV: str = _optional("ENV", "development")
IS_PRODUCTION: bool = ENV == "production"

# In production, log at WARNING level to reduce noise.
# In development, log at DEBUG to see every message.
LOG_LEVEL: str = "WARNING" if IS_PRODUCTION else "INFO"

S3PATH: str = _require("S3_PATH")

# ─────────────────────────────────────────────────────────────────────────────
# KAFKA STREAMING TOPICS
# ─────────────────────────────────────────────────────────────────────────────

KAFKA_INPUT_TOPIC: str = _optional("KAFKA_INPUT_TOPIC", "eeg-raw-stream")
KAFKA_OUTPUT_TOPIC: str = _optional("KAFKA_OUTPUT_TOPIC", "eeg-processed-stream")
KAFKA_INFERRED_TOPIC: str = _optional("KAFKA_INFERRED_TOPIC", "eeg-inferred-stream")

# ─────────────────────────────────────────────────────────────────────────────
# DATABRICKS / MLFLOW
# ─────────────────────────────────────────────────────────────────────────────

DATABRICKS_HOST: str = _require("DATABRICKS_HOST")
DATABRICKS_TOKEN: str = _require("DATABRICKS_TOKEN")
MLFLOW_TRACKING_URI: str = _optional("MLFLOW_TRACKING_URI", "databricks")
MLFLOW_REGISTRY_URI: str = _optional("MLFLOW_REGISTRY_URI", "databricks-uc")
MLFLOW_EXPERIMENT_ID: str = _optional("MLFLOW_EXPERIMENT_ID", "")
MLFLOW_MODEL_URI: str = _optional("MLFLOW_MODEL_URI", "models:/EEGNet/Production")

# ─────────────────────────────────────────────────────────────────────────────
# MINIO / S3
# ─────────────────────────────────────────────────────────────────────────────

MINIO_ENDPOINT:   str = _optional("MINIO_ENDPOINT",   "http://minio:9000")
MINIO_ACCESS_KEY: str = _optional("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY: str = _optional("MINIO_SECRET_KEY", "minioadmin")

# ─────────────────────────────────────────────────────────────────────────────
# DELTA LAKE LAYER PATHS
# ─────────────────────────────────────────────────────────────────────────────

S3_BRONZE: str = _optional("S3_BRONZE", "s3a://eeg-data/bronze/eeg_epochs")
S3_SILVER: str = _optional("S3_SILVER", "s3a://eeg-data/silver/eeg_processed")
S3_GOLD:   str = _optional("S3_GOLD",   "s3a://eeg-data/gold/eeg_features")

# ─────────────────────────────────────────────────────────────────────────────
# NOTIFICATIONS
# ─────────────────────────────────────────────────────────────────────────────

GOTIFY_URL: str = _optional("GOTIFY_URL", "")
GOTIFY_APP_TOKEN: str = _optional("GOTIFY_APP_TOKEN", "")
