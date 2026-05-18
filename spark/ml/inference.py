"""
inference.py
------------
Loads the trained EEGNet model from MLflow once per executor
and runs inference inside a pandas_udf.
"""

import functools
import os
import numpy as np
import pandas as pd

from pyspark.sql.functions import pandas_udf
from pyspark.sql.types import StructType, StructField, StringType, DoubleType


# ── Model loader — cached per executor ───────────────────────────────────────
# lru_cache(maxsize=1) means: first call loads the model and caches it.
# Every subsequent call on the same executor returns the cached model.
# This runs once per executor JVM process — not once per epoch.

@functools.lru_cache(maxsize=1)
def _load_model():
    """
    Load EEGNet from MLflow Model Registry.
    Called once per executor — result is cached for the streaming job lifetime.
    """
    import mlflow.keras
    model_uri = os.environ.get("MLFLOW_MODEL_URI", "models:/EEGNet/Production")
    try:
        return mlflow.keras.load_model(model_uri)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load {model_uri} from MLflow. "
            f"Ensure the model is registered and DATABRICKS_HOST / DATABRICKS_TOKEN are set. "
            f"Underlying error: {exc}"
        ) from exc


# ── Return type: predicted label + confidence ─────────────────────────────────
_INFERENCE_RETURN_TYPE = StructType([
    StructField("predicted_label", StringType(), True),
    StructField("confidence", DoubleType(), True),
])


@pandas_udf(_INFERENCE_RETURN_TYPE)
def inference_udf(epochs: pd.Series) -> pd.DataFrame:
    """
    Runs EEGNet inference on bandpass-filtered epochs.
    Input:  pandas Series of list-of-lists, shape (64, 1000) per element.
    Output: DataFrame with columns [predicted_label, confidence].

    EEGNet input shape: (batch, channels, time_samples, 1)
    = (N, 64, 1000, 1) for a batch of N epochs.
    """
    model = _load_model()

    labels = []
    confidences = []

    for epoch_list in epochs:
        # Reshape to EEGNet input: (1, 64, 1000, 1)
        X = np.array(epoch_list, dtype=np.float32)
        X = X[np.newaxis, :, :, np.newaxis]  # (1, 64, 1000, 1)

        prob = model.predict(X, verbose=0)[0][0]  # scalar probability

        # Binary T1/T2 classifier — T0 (rest) epochs are filtered upstream
        # (quality_score >= 0.75 gate in the streaming pipeline excludes rest epochs).
        # To add T0 support, retrain as 3-class and switch to np.argmax().
        label = "T2" if prob > 0.5 else "T1"
        confidence = float(prob if prob > 0.5 else 1.0 - prob)

        labels.append(label)
        confidences.append(round(confidence, 4))

    return pd.DataFrame({
        "predicted_label": labels,
        "confidence": confidences,
    })
