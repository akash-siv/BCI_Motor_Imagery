"""
schemas.py
----------
All Spark schema definitions in one place.
Import from here — never define schemas inline in the streaming job.
"""

from pyspark.sql.types import (
    StructType, StructField,
    StringType, LongType, IntegerType,
    DoubleType, ArrayType, MapType,
)

# ── Raw epoch arriving from Kafka ─────────────────────────────────────────────
RAW_EPOCH_SCHEMA = StructType([
    StructField("schema_version",    StringType(),  False),
    StructField("subject_id",        StringType(),  False),
    StructField("session_id",        StringType(),  False),
    StructField("device_id",         StringType(),  True),
    StructField("epoch_id",          StringType(),  False),
    StructField("sequence_num",      LongType(),    False),
    StructField("timestamp_unix_ms", LongType(),    False),
    StructField("task_label",        StringType(),  False),
    StructField("sample_rate_hz",    IntegerType(), False),
    StructField("epoch_duration_s",  IntegerType(), False),
    StructField("n_samples",         IntegerType(), False),
    StructField("n_channels",        IntegerType(), False),
    StructField("channel_names",     ArrayType(StringType()),            False),
    StructField("units",             StringType(),                       True),
    StructField("eeg_data",          ArrayType(ArrayType(DoubleType())), False),
    StructField("channel_quality",   ArrayType(IntegerType()),           True),
    StructField("quality_score",     DoubleType(),                       True),
])

# ── Processed features written to eeg-processed-stream ───────────────────────
# Output of eeg_streaming.py — signal processing only, no inference.
# Inference runs separately in eeg_inference_consumer.py.
PROCESSED_EPOCH_SCHEMA = StructType([
    StructField("epoch_id",          StringType(),  False),
    StructField("session_id",        StringType(),  False),
    StructField("subject_id",        StringType(),  False),
    StructField("timestamp_unix_ms", LongType(),    False),
    StructField("task_label",        StringType(),  False),
    StructField("quality_score",     DoubleType(),  True),

    # ── Filtered signals (64 × 1000 each) ─────────────────────────────────
    StructField("bandpass_data",     ArrayType(ArrayType(DoubleType())), True),
    StructField("lowpass_data",      ArrayType(ArrayType(DoubleType())), True),
    StructField("highpass_data",     ArrayType(ArrayType(DoubleType())), True),
    StructField("notch_data",        ArrayType(ArrayType(DoubleType())), True),

    # ── Frequency features (64 channels × n_freqs each) ───────────────────
    StructField("psd_freqs",         ArrayType(DoubleType()),            True),
    StructField("psd_power",         ArrayType(ArrayType(DoubleType())), True),

    # ── Band power (map: band_name → array of 64 channel values) ─────────
    StructField("band_power",        MapType(StringType(), ArrayType(DoubleType())), True),
])

# ── Inference results written to eeg-inferred-stream ─────────────────────────
# Output of eeg_inference_consumer.py — lightweight, identifiers + predictions.
# This is the source topic for the Airflow Gold layer.
INFERRED_EPOCH_SCHEMA = StructType([
    StructField("epoch_id",          StringType(), False),
    StructField("session_id",        StringType(), False),
    StructField("subject_id",        StringType(), False),
    StructField("timestamp_unix_ms", LongType(),   False),
    StructField("task_label",        StringType(), False),  # ground truth label
    StructField("quality_score",     DoubleType(), True),
    StructField("predicted_label",   StringType(), True),   # EEGNet prediction
    StructField("confidence",        DoubleType(), True),   # prediction confidence
])