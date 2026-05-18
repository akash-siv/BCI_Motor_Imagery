"""
eeg_pipeline_dag.py
-------------------
Medallion pipeline: Kafka → Bronze → Silver → Gold (Delta Lake on MinIO/S3)

Bronze : raw EEG epochs ingested from Kafka, written as-is to Delta
Silver : signal-processed epochs (bandpass, notch, PSD, band-power)
Gold   : per-subject/session hourly aggregates with ML inference results

Schedule: @hourly
Each task submits a PySpark job to the local Spark cluster via SparkSubmitOperator.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta

from airflow import DAG
from airflow.providers.apache.spark.operators.spark_submit import SparkSubmitOperator
from airflow.operators.empty import EmptyOperator

# ── Paths ─────────────────────────────────────────────────────────────────────
SPARK_CONN_ID = "spark_local"
SPARK_JOBS    = "/opt/airflow/spark_jobs"

S3_BRONZE = os.environ.get("S3_BRONZE", "s3a://eeg-data/bronze/eeg_epochs")
S3_SILVER = os.environ.get("S3_SILVER", "s3a://eeg-data/silver/eeg_processed")
S3_GOLD   = os.environ.get("S3_GOLD",   "s3a://eeg-data/gold/eeg_features")

# ── Spark package coordinates ─────────────────────────────────────────────────
_KAFKA_PKG = "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0"
_DELTA_PKG = "io.delta:delta-spark_2.12:3.2.0"
_S3_PKG    = "org.apache.hadoop:hadoop-aws:3.3.4"

BRONZE_PACKAGES = f"{_KAFKA_PKG},{_DELTA_PKG},{_S3_PKG}"
SILVER_PACKAGES = f"{_DELTA_PKG},{_S3_PKG}"
GOLD_PACKAGES   = f"{_DELTA_PKG},{_S3_PKG}"

# ── Spark runtime config (same for all tasks) ─────────────────────────────────
SPARK_CONF = {
    # Delta Lake
    "spark.sql.extensions": "io.delta.sql.DeltaSparkSessionExtension",
    "spark.sql.catalog.spark_catalog": "org.apache.spark.sql.delta.catalog.DeltaCatalog",
    # MinIO as S3 backend
    "spark.hadoop.fs.s3a.endpoint":          os.environ.get("MINIO_ENDPOINT",   "http://minio:9000"),
    "spark.hadoop.fs.s3a.access.key":        os.environ.get("MINIO_ACCESS_KEY", "minioadmin"),
    "spark.hadoop.fs.s3a.secret.key":        os.environ.get("MINIO_SECRET_KEY", "minioadmin"),
    "spark.hadoop.fs.s3a.path.style.access": "true",
    "spark.hadoop.fs.s3a.impl":              "org.apache.hadoop.fs.s3a.S3AFileSystem",
    # Reduce shuffle partitions for a small local cluster
    "spark.sql.shuffle.partitions": "4",
}

default_args = {
    "owner": "airflow",
    "depends_on_past": True,   # Silver must wait for Bronze from the same hour
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "execution_timeout": timedelta(hours=1),
}

with DAG(
    dag_id="eeg_medallion_pipeline",
    description="EEG Bronze → Silver → Gold hourly medallion pipeline",
    start_date=datetime(2026, 5, 18, 0, 0),
    schedule="@hourly",
    catchup=False,
    default_args=default_args,
    tags=["eeg", "bci", "medallion", "delta"],
) as dag:

    start = EmptyOperator(task_id="start")
    end   = EmptyOperator(task_id="end")

    # ── Bronze: Kafka (batch read for the past hour) → Delta ──────────────────
    # data_interval_end = the top of the hour just finished (e.g. 14:00 UTC
    # for the 13:00–14:00 window).  We pass it to the Spark job so it can
    # compute startingTimestamp = end - 1h and endingTimestamp = end.
    bronze_ingest = SparkSubmitOperator(
        task_id="bronze_ingest",
        conn_id=SPARK_CONN_ID,
        application=f"{SPARK_JOBS}/bronze_ingest.py",
        application_args=[
            "{{ data_interval_end.isoformat() }}",
            S3_BRONZE,
        ],
        packages=BRONZE_PACKAGES,
        conf=SPARK_CONF,
        name="eeg-bronze-{{ ds }}-{{ data_interval_end.strftime('%H') }}h",
        verbose=False,
    )

    # ── Silver: eeg-processed-stream Kafka → Delta (archive only, no processing)
    # The Spark Structured Streaming job already applied signal processing
    # and inference before writing to eeg-processed-stream.
    silver_process = SparkSubmitOperator(
        task_id="silver_process",
        conn_id=SPARK_CONN_ID,
        application=f"{SPARK_JOBS}/silver_process.py",
        application_args=[
            "{{ data_interval_end.isoformat() }}",
            S3_SILVER,
        ],
        packages=SILVER_PACKAGES,
        conf=SPARK_CONF,
        name="eeg-silver-{{ ds }}-{{ data_interval_end.strftime('%H') }}h",
        verbose=False,
    )

    # ── Gold: eeg-processed-stream Kafka → SQL aggregation → Delta
    # Reads predicted_label + confidence already written by the streaming job.
    # No ML inference — pure groupBy/count/avg aggregation.
    gold_aggregate = SparkSubmitOperator(
        task_id="gold_aggregate",
        conn_id=SPARK_CONN_ID,
        application=f"{SPARK_JOBS}/gold_aggregate.py",
        application_args=[
            "{{ data_interval_end.isoformat() }}",
            S3_GOLD,
        ],
        packages=GOLD_PACKAGES,
        conf=SPARK_CONF,
        name="eeg-gold-{{ ds }}-{{ data_interval_end.strftime('%H') }}h",
        verbose=False,
    )

    start >> bronze_ingest >> silver_process >> gold_aggregate >> end
