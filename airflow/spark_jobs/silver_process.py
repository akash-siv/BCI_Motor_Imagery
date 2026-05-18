"""
silver_process.py — Silver Layer
----------------------------------
Reads one hour of already-processed EEG epochs from the eeg-processed-stream
Kafka topic and archives them as-is to Silver Delta Lake on S3.

The Spark Structured Streaming job has already applied every signal
processing step (bandpass, notch, PSD, band-power) and inference before
writing to eeg-processed-stream. This job does NO additional processing —
it is purely a Kafka-to-Delta archival step.

Usage (called by Airflow SparkSubmitOperator):
    spark-submit silver_process.py <iso_end_timestamp> <s3_silver_path>
"""
import sys
import os
from datetime import datetime, timezone, timedelta

sys.path.insert(0, "/opt/airflow/project")

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, from_json, to_timestamp,
    year, month, dayofmonth, hour as hour_fn,
    current_timestamp,
)

from spark.schemas import PROCESSED_EPOCH_SCHEMA

# ── CLI args ──────────────────────────────────────────────────────────────────
iso_end   = sys.argv[1]
S3_SILVER = sys.argv[2]

end_dt   = datetime.fromisoformat(iso_end).astimezone(timezone.utc)
start_dt = end_dt - timedelta(hours=1)
start_ms = int(start_dt.timestamp() * 1000)
end_ms   = int(end_dt.timestamp() * 1000)

KAFKA_BOOTSTRAP  = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
KAFKA_PROC_TOPIC = os.environ.get("KAFKA_OUTPUT_TOPIC", "eeg-processed-stream")


def create_spark() -> SparkSession:
    return (SparkSession.builder
            .appName("EEG-Silver-Ingest")
            .getOrCreate())


def main() -> None:
    spark = create_spark()
    spark.sparkContext.setLogLevel("WARN")

    print(f"[Silver] Reading '{KAFKA_PROC_TOPIC}' "
          f"from {start_dt.isoformat()} to {end_dt.isoformat()}")

    # ── 1. Batch-read from eeg-processed-stream, bounded by timestamp ──────────
    raw = (spark.read
           .format("kafka")
           .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
           .option("subscribe", KAFKA_PROC_TOPIC)
           .option("startingTimestamp", str(start_ms))
           .option("endingTimestamp",   str(end_ms))
           .load())

    count = raw.count()
    if count == 0:
        print(f"[Silver] No records in '{KAFKA_PROC_TOPIC}' for this window — skipping.")
        spark.stop()
        return

    print(f"[Silver] Read {count} processed records from Kafka.")

    # ── 2. Parse JSON → typed columns (no UDFs, no processing) ────────────────
    parsed = (raw
              .selectExpr("CAST(value AS STRING) AS json_str")
              .select(from_json(col("json_str"), PROCESSED_EPOCH_SCHEMA).alias("d"))
              .select("d.*")
              .withColumn("event_time",   to_timestamp(col("timestamp_unix_ms") / 1000))
              .withColumn("ingest_year",  year(col("event_time")))
              .withColumn("ingest_month", month(col("event_time")))
              .withColumn("ingest_day",   dayofmonth(col("event_time")))
              .withColumn("ingest_hour",  hour_fn(col("event_time")))
              .withColumn("archived_at",  current_timestamp()))

    # ── 3. Write to Silver Delta (epoch-level, one row per EEG epoch) ──────────
    (parsed.write
     .format("delta")
     .mode("append")
     .partitionBy("ingest_year", "ingest_month", "ingest_day", "ingest_hour")
     .save(S3_SILVER))

    print(f"[Silver] Archived {parsed.count()} epochs to {S3_SILVER}")
    spark.stop()


if __name__ == "__main__":
    main()
