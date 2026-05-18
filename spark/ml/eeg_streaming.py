"""
eeg_streaming.py
----------------
Main Spark Structured Streaming job.

Flow:
  Kafka (eeg-raw-stream)
    → parse JSON
    → apply signal processing UDFs
    → run EEGNet inference
    → write processed features to Kafka (eeg-processed-stream)

Delta Lake writes are handled separately by a daily/hourly Airflow batch job
that reads from eeg-processed-stream and bulk-writes to Silver Delta table.
This avoids the small-files problem from writing every 4-second epoch directly.
"""

import sys
import json
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, from_json, to_json, struct,
    to_timestamp, expr
)
from config import S3PATH, KAFKA_BOOTSTRAP_SERVERS, KAFKA_INPUT_TOPIC, KAFKA_OUTPUT_TOPIC
from spark.schemas import RAW_EPOCH_SCHEMA
from spark.signal_processing import (
    bandpass_filter_udf,
    lowpass_filter_udf,
    highpass_filter_udf,
    notch_filter_udf,
    psd_udf,
    psd_freqs_udf,
    band_power_udf,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)-8s %(message)s")
log = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────
# In production, read these from environment variables or a config file.
# Keeping them here for clarity during development.

KAFKA_BOOTSTRAP = KAFKA_BOOTSTRAP_SERVERS
INPUT_TOPIC = KAFKA_INPUT_TOPIC
OUTPUT_TOPIC = KAFKA_OUTPUT_TOPIC
CHECKPOINT_PATH = S3PATH

# How often Spark triggers a micro-batch.
# "4 seconds" matches your epoch duration — one micro-batch = one epoch per partition.
# This means executor 1 wakes up, processes headset 1's epoch, sleeps, repeats.
TRIGGER_INTERVAL = "4 seconds"


# ─────────────────────────────────────────────────────────────────────────────
# SPARK SESSION
# ─────────────────────────────────────────────────────────────────────────────

def create_spark_session() -> SparkSession:
    return (SparkSession.builder
            .appName("EEG-Structured-Streaming")

            # ── Kafka connector (must match your Spark version) ────────────────
            # On Databricks this is pre-installed — remove the .config line.
            # Locally: add the jar to your spark submit or set this config.
            .config(
        "spark.jars.packages",
        "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0"
    )

            # ── Shuffle partitions ────────────────────────────────────────────
            # Default is 200 — far too many for a streaming job with 4 headsets.
            # Set to number of Kafka partitions (= number of headsets).
            .config("spark.sql.shuffle.partitions", "4")

            # ── State store ───────────────────────────────────────────────────
            # RocksDB is more memory-efficient than the default in-memory store
            # for long-running streaming jobs.
            .config(
        "spark.sql.streaming.stateStore.providerClass",
        "org.apache.spark.sql.execution.streaming.state.RocksDBStateStoreProvider"
    )

            .getOrCreate()
            )


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def build_pipeline(spark: SparkSession):
    # ── 1. Read raw bytes from Kafka ──────────────────────────────────────────
    raw_stream = (spark.readStream
                  .format("kafka")
                  .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
                  .option("subscribe", INPUT_TOPIC)
                  .option("startingOffsets", "latest")
                  # Each executor reads its assigned partition.
                  # With session_id as key, one headset = one partition = one executor.
                  .option("maxOffsetsPerTrigger", 1)  # one epoch per trigger per partition
                  .load()
                  )

    # ── 2. Parse JSON → typed columns ─────────────────────────────────────────
    parsed = (raw_stream
              .selectExpr("CAST(value AS STRING) AS json_str")
              .select(from_json(col("json_str"), RAW_EPOCH_SCHEMA).alias("d"))
              .select("d.*")
              # Convert hardware timestamp to Spark TimestampType for watermarking
              .withColumn(
        "event_time",
        to_timestamp(col("timestamp_unix_ms") / 1000)
    )
              # Drop epochs with poor signal quality before any processing
              .filter(col("quality_score") >= 0.75)
              .withWatermark("event_time", "10 seconds")
              )

    # ── 3. Apply signal processing UDFs ──────────────────────────────────────
    # Each UDF operates on the eeg_data column (list of 64 lists of 1000 floats).
    # Spark ships each partition's rows to the assigned executor.
    # The executor runs all UDFs on those rows using local numpy/scipy.
    # No data crosses executor boundaries after this point.

    processed = (parsed
                 .withColumn("bandpass_data", bandpass_filter_udf(col("eeg_data")))
                 .withColumn("lowpass_data", lowpass_filter_udf(col("eeg_data")))
                 .withColumn("highpass_data", highpass_filter_udf(col("eeg_data")))
                 .withColumn("notch_data", notch_filter_udf(col("eeg_data")))
                 .withColumn("psd_power", psd_udf(col("eeg_data")))
                 .withColumn("psd_freqs", psd_freqs_udf(col("eeg_data")))
                 .withColumn("band_power", band_power_udf(col("eeg_data")))
                 )

    # ── 4. Select output columns for Kafka ───────────────────────────────────
    # Drop raw eeg_data — no need to send 64×1000 floats downstream.
    # Inference runs in a separate consumer (eeg_inference_consumer.py) that
    # reads from eeg-processed-stream and writes to eeg-inferred-stream.

    output = processed.select(
        col("epoch_id"),
        col("session_id"),
        col("subject_id"),
        col("timestamp_unix_ms"),
        col("task_label"),
        col("quality_score"),
        col("bandpass_data"),
        col("lowpass_data"),
        col("highpass_data"),
        col("notch_data"),
        col("psd_freqs"),
        col("psd_power"),
        col("band_power"),
    )

    # ── 5. Serialize to JSON and write to Kafka ───────────────────────────────
    # session_id as Kafka key — same headset's processed data lands on the
    # same output partition, preserving ordering for downstream consumers.

    kafka_output = output.select(
        col("session_id").alias("key"),
        to_json(struct("*")).alias("value")
    )

    query = (kafka_output.writeStream
             .format("kafka")
             .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
             .option("topic", OUTPUT_TOPIC)
             .option("checkpointLocation", CHECKPOINT_PATH)
             .trigger(processingTime=TRIGGER_INTERVAL)
             .outputMode("append")
             .start()
             )

    return query


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    log.info("Starting EEG Structured Streaming job")
    log.info("Input:  %s → %s", KAFKA_BOOTSTRAP, INPUT_TOPIC)
    log.info("Output: %s → %s", KAFKA_BOOTSTRAP, OUTPUT_TOPIC)

    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    # Create the output topic if it doesn't exist
    # (handled externally — see setup instructions below)

    query = build_pipeline(spark)

    log.info("Streaming query started — awaiting termination")
    try:
        query.awaitTermination()
    except KeyboardInterrupt:
        log.info("Shutting down streaming query")
        query.stop()


if __name__ == "__main__":
    main()
