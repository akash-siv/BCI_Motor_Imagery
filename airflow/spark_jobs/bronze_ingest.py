"""
bronze_ingest.py — Bronze Layer
--------------------------------
Reads one hour of raw EEG epochs from Kafka in batch mode and writes them
to a Delta Lake table on S3 (partitioned by date + hour).

Usage (called by Airflow SparkSubmitOperator):
    spark-submit bronze_ingest.py <iso_end_timestamp> <s3_bronze_path>

    iso_end_timestamp : top of the hour window, e.g. "2026-05-18T14:00:00+00:00"
    s3_bronze_path    : e.g. "s3a://eeg-data/bronze/eeg_epochs"
"""
import sys
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path

# Allow imports from the project root mounted at /opt/airflow/project
sys.path.insert(0, "/opt/airflow/project")

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, from_json, to_timestamp,
    year, month, dayofmonth, hour as hour_fn,
    lit, current_timestamp,
)

from spark.schemas import RAW_EPOCH_SCHEMA

# ── CLI args ──────────────────────────────────────────────────────────────────
iso_end   = sys.argv[1]
S3_BRONZE = sys.argv[2]

end_dt    = datetime.fromisoformat(iso_end).astimezone(timezone.utc)
start_dt  = end_dt - timedelta(hours=1)

start_ms  = int(start_dt.timestamp() * 1000)
end_ms    = int(end_dt.timestamp() * 1000)

KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
KAFKA_TOPIC     = os.environ.get("KAFKA_TOPIC", "eeg-raw-stream")


def create_spark() -> SparkSession:
    return (SparkSession.builder
            .appName("EEG-Bronze-Ingest")
            .getOrCreate())


def main() -> None:
    spark = create_spark()
    spark.sparkContext.setLogLevel("WARN")

    print(f"[Bronze] Reading {KAFKA_TOPIC} from {start_dt.isoformat()} to {end_dt.isoformat()}")

    # ── 1. Batch-read from Kafka bounded by timestamp ─────────────────────────
    raw = (spark.read
           .format("kafka")
           .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
           .option("subscribe", KAFKA_TOPIC)
           .option("startingTimestamp", str(start_ms))
           .option("endingTimestamp",   str(end_ms))
           .load())

    count = raw.count()
    if count == 0:
        print(f"[Bronze] No records in Kafka for this window — skipping write.")
        spark.stop()
        return

    print(f"[Bronze] Read {count} raw records from Kafka.")

    # ── 2. Parse JSON → typed columns ─────────────────────────────────────────
    parsed = (raw
              .selectExpr("CAST(value AS STRING) AS json_str")
              .select(from_json(col("json_str"), RAW_EPOCH_SCHEMA).alias("d"))
              .select("d.*")
              .withColumn("event_time",   to_timestamp(col("timestamp_unix_ms") / 1000))
              .withColumn("ingest_year",  year(col("event_time")))
              .withColumn("ingest_month", month(col("event_time")))
              .withColumn("ingest_day",   dayofmonth(col("event_time")))
              .withColumn("ingest_hour",  hour_fn(col("event_time")))
              .withColumn("ingested_at",  current_timestamp()))

    # ── 3. Write to Bronze Delta (append, partitioned by date + hour) ──────────
    (parsed.write
     .format("delta")
     .mode("append")
     .partitionBy("ingest_year", "ingest_month", "ingest_day", "ingest_hour")
     .save(S3_BRONZE))

    print(f"[Bronze] Wrote {parsed.count()} epochs to {S3_BRONZE}")
    spark.stop()


if __name__ == "__main__":
    main()
