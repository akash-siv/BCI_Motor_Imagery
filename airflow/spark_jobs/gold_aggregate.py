"""
gold_aggregate.py — Gold Layer
--------------------------------
Reads one hour of inference results from the eeg-inferred-stream Kafka topic
and writes per-subject / per-session / per-task-label hourly aggregates to
Gold Delta Lake on S3.

Source topic:  eeg-inferred-stream  (written by eeg_inference_consumer.py)
No ML inference happens here — purely Kafka-to-Delta + SQL aggregation.

Gold schema (one row per subject × session × task_label per hour):
  subject_id, session_id, task_label,
  ingest_year, ingest_month, ingest_day, ingest_hour,
  epoch_count, avg_quality, avg_confidence,
  t1_predicted_count, t2_predicted_count

Usage (called by Airflow SparkSubmitOperator):
    spark-submit gold_aggregate.py <iso_end_timestamp> <s3_gold_path>
"""
import sys
import os
from datetime import datetime, timezone, timedelta

sys.path.insert(0, "/opt/airflow/project")

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, from_json, to_timestamp,
    year, month, dayofmonth, hour as hour_fn,
    count, avg, sum as spark_sum, when, current_timestamp,
)

from spark.schemas import INFERRED_EPOCH_SCHEMA

# ── CLI args ──────────────────────────────────────────────────────────────────
iso_end  = sys.argv[1]
S3_GOLD  = sys.argv[2]

end_dt   = datetime.fromisoformat(iso_end).astimezone(timezone.utc)
start_dt = end_dt - timedelta(hours=1)
start_ms = int(start_dt.timestamp() * 1000)
end_ms   = int(end_dt.timestamp() * 1000)

KAFKA_BOOTSTRAP   = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "kafka:9092")
KAFKA_INFER_TOPIC = os.environ.get("KAFKA_INFERRED_TOPIC", "eeg-inferred-stream")


def create_spark() -> SparkSession:
    return (SparkSession.builder
            .appName("EEG-Gold-Aggregate")
            .getOrCreate())


def main() -> None:
    spark = create_spark()
    spark.sparkContext.setLogLevel("WARN")

    print(f"[Gold] Reading '{KAFKA_INFER_TOPIC}' "
          f"from {start_dt.isoformat()} to {end_dt.isoformat()}")

    # ── 1. Batch-read from eeg-inferred-stream, bounded by timestamp ───────────
    raw = (spark.read
           .format("kafka")
           .option("kafka.bootstrap.servers", KAFKA_BOOTSTRAP)
           .option("subscribe", KAFKA_INFER_TOPIC)
           .option("startingTimestamp", str(start_ms))
           .option("endingTimestamp",   str(end_ms))
           .load())

    count_raw = raw.count()
    if count_raw == 0:
        print(f"[Gold] No records in '{KAFKA_INFER_TOPIC}' for this window — skipping.")
        spark.stop()
        return

    print(f"[Gold] Read {count_raw} inference records from Kafka.")

    # ── 2. Parse JSON → typed columns (no UDFs, no inference) ─────────────────
    epochs = (raw
              .selectExpr("CAST(value AS STRING) AS json_str")
              .select(from_json(col("json_str"), INFERRED_EPOCH_SCHEMA).alias("d"))
              .select("d.*")
              .withColumn("event_time",   to_timestamp(col("timestamp_unix_ms") / 1000))
              .withColumn("ingest_year",  year(col("event_time")))
              .withColumn("ingest_month", month(col("event_time")))
              .withColumn("ingest_day",   dayofmonth(col("event_time")))
              .withColumn("ingest_hour",  hour_fn(col("event_time"))))

    # ── 3. Aggregate per subject / session / task label (pure SQL) ─────────────
    gold = (epochs
            .groupBy(
                "subject_id", "session_id", "task_label",
                "ingest_year", "ingest_month", "ingest_day", "ingest_hour",
            )
            .agg(
                count("*").alias("epoch_count"),
                avg("quality_score").alias("avg_quality"),
                avg("confidence").alias("avg_confidence"),
                spark_sum(
                    when(col("predicted_label") == "T1", 1).otherwise(0)
                ).alias("t1_predicted_count"),
                spark_sum(
                    when(col("predicted_label") == "T2", 1).otherwise(0)
                ).alias("t2_predicted_count"),
            )
            .withColumn("aggregated_at", current_timestamp()))

    # ── 4. Write to Gold Delta (partitioned by date + subject) ─────────────────
    (gold.write
     .format("delta")
     .mode("append")
     .partitionBy("ingest_year", "ingest_month", "ingest_day", "subject_id")
     .save(S3_GOLD))

    print(f"[Gold] Wrote {gold.count()} aggregate rows to {S3_GOLD}")
    spark.stop()


if __name__ == "__main__":
    main()
