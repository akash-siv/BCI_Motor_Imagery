"""
eeg_inference_consumer.py
--------------------------
Spark Structured Streaming job — inference only.

Reads processed EEG epochs from eeg-processed-stream, runs EEGNet inference
on the bandpass-filtered signal, then writes a lightweight result record
(identifiers + predicted_label + confidence) to eeg-inferred-stream.

This keeps inference decoupled from signal processing:
  eeg_streaming.py        → eeg-processed-stream   (signal processing)
  eeg_inference_consumer  → eeg-inferred-stream     (ML inference)
  Airflow gold_aggregate  → Gold Delta Lake          (archival + aggregation)

Run:
    python -m spark.ml.eeg_inference_consumer
"""

import sys
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, from_json, to_json, struct,
)

import config
from spark.schemas import PROCESSED_EPOCH_SCHEMA
from spark.ml.inference import inference_udf

logging.basicConfig(
    level=config.LOG_LEVEL,
    format="%(asctime)s %(levelname)-8s %(message)s",
)
log = logging.getLogger(__name__)

KAFKA_BOOTSTRAP  = config.KAFKA_BOOTSTRAP_SERVERS
INPUT_TOPIC      = config.KAFKA_OUTPUT_TOPIC     # reads from eeg-processed-stream
OUTPUT_TOPIC     = config.KAFKA_INFERRED_TOPIC   # writes to eeg-inferred-stream
CHECKPOINT_PATH  = config.S3PATH + "/inference-checkpoint"
TRIGGER_INTERVAL = "4 seconds"


# ─────────────────────────────────────────────────────────────────────────────
# SPARK SESSION
# ─────────────────────────────────────────────────────────────────────────────

def create_spark_session() -> SparkSession:
    return (SparkSession.builder
            .appName("EEG-Inference-Consumer")
            .config("spark.jars.packages",
                    "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0")
            .config("spark.sql.shuffle.partitions", "4")
            .getOrCreate())


# ─────────────────────────────────────────────────────────────────────────────
# PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def build_pipeline(spark: SparkSession):
    # ── 1. Read processed epochs from eeg-processed-stream ───────────────────
    raw_stream = (spark.readStream
                  .format("kafka")
                  .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
                  .option("subscribe", INPUT_TOPIC)
                  .option("startingOffsets", "latest")
                  .option("maxOffsetsPerTrigger", 1)
                  .load())

    # ── 2. Parse JSON → typed columns ────────────────────────────────────────
    parsed = (raw_stream
              .selectExpr("CAST(value AS STRING) AS json_str")
              .select(from_json(col("json_str"), PROCESSED_EPOCH_SCHEMA).alias("d"))
              .select("d.*"))

    # ── 3. Run EEGNet inference on bandpass-filtered signal ───────────────────
    with_inference = (parsed
                      .withColumn("inference",       inference_udf(col("bandpass_data")))
                      .withColumn("predicted_label", col("inference.predicted_label"))
                      .withColumn("confidence",      col("inference.confidence"))
                      .drop("inference"))

    # ── 4. Select only what the Gold layer needs — keep payload small ─────────
    output = with_inference.select(
        col("epoch_id"),
        col("session_id"),
        col("subject_id"),
        col("timestamp_unix_ms"),
        col("task_label"),
        col("quality_score"),
        col("predicted_label"),
        col("confidence"),
    )

    # ── 5. Serialize and write to eeg-inferred-stream ─────────────────────────
    kafka_output = output.select(
        col("session_id").alias("key"),
        to_json(struct("*")).alias("value"),
    )

    query = (kafka_output.writeStream
             .format("kafka")
             .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
             .option("topic", OUTPUT_TOPIC)
             .option("checkpointLocation", CHECKPOINT_PATH)
             .trigger(processingTime=TRIGGER_INTERVAL)
             .outputMode("append")
             .start())

    return query


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def main():
    log.info("Starting EEG Inference Consumer")
    log.info("Reading:  %s → %s", KAFKA_BOOTSTRAP, INPUT_TOPIC)
    log.info("Writing:  %s → %s", KAFKA_BOOTSTRAP, OUTPUT_TOPIC)

    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    query = build_pipeline(spark)

    log.info("Inference streaming query started — awaiting termination")
    try:
        query.awaitTermination()
    except KeyboardInterrupt:
        log.info("Shutting down inference consumer")
        query.stop()


if __name__ == "__main__":
    main()
