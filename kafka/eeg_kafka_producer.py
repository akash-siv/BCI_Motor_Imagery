"""
eeg_kafka_producer.py
---------------------
Streams simulated 64-channel EEG epochs to Kafka.
All configuration lives in config.py / .env — nothing is hardcoded here.
"""

import json
import time
import logging

import numpy as np
from kafka import KafkaProducer
from kafka.errors import KafkaError

import config
from decorators.decorators import timer, logger

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=config.LOG_LEVEL,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ── EEG Simulator ─────────────────────────────────────────────────────────────

class EEGSimulator:
    @timer
    @logger
    def __init__(self):
        self.n_channels = config.N_CHANNELS
        self.fs         = config.SAMPLE_RATE_HZ
        self.rng        = np.random.default_rng(config.SIMULATOR_RNG_SEED)
        self.channel_scales = np.linspace(8.0, 15.0, self.n_channels)

        motor_start, motor_end = config.MOTOR_CHANNEL_INDICES
        self.motor_indices = range(motor_start, motor_end + 1)

    @timer
    @logger
    def _pink_noise(self, n_samples: int) -> np.ndarray:
        white = self.rng.standard_normal((self.n_channels, n_samples))
        pink  = np.cumsum(white, axis=1)
        pink -= pink.mean(axis=1, keepdims=True)
        pink /= (pink.std(axis=1, keepdims=True) + 1e-8)
        return pink * 10.0

    @timer
    @logger
    def _sinusoidal(self, freq_hz: float, n_samples: int,
                    amplitude: float, phase: float) -> np.ndarray:
        t = np.arange(n_samples) / self.fs
        return amplitude * np.sin(2 * np.pi * freq_hz * t + phase)

    @timer
    @logger
    def generate_epoch(self, task_label: str) -> np.ndarray:
        n     = config.N_SAMPLES_PER_EPOCH
        epoch = self._pink_noise(n)

        for ch_idx in range(self.n_channels):
            scale = self.channel_scales[ch_idx]
            phase = self.rng.uniform(0, 2 * np.pi)

            alpha_amp = scale * (1.5 if task_label == "T0" else 0.4)
            epoch[ch_idx] += self._sinusoidal(10.0, n, alpha_amp, phase)

            if ch_idx in self.motor_indices:
                mu_amp = scale * (0.3 if task_label in ("T1", "T2") else 1.2)
                epoch[ch_idx] += self._sinusoidal(12.0, n, mu_amp, phase)

            beta_amp = scale * (0.5 if task_label in ("T1", "T2") else 1.0)
            epoch[ch_idx] += self._sinusoidal(20.0, n, beta_amp, phase)

            if self.rng.random() < config.ARTIFACT_PROBABILITY:
                epoch[ch_idx] += self.rng.standard_normal(n) * 50.0

        return epoch


# ── Message Builder ───────────────────────────────────────────────────────────
@timer
@logger
def build_message(epoch_data: np.ndarray, task_label: str,
                  sequence_num: int, epoch_start_unix_ms: int) -> dict:

    channel_std   = epoch_data.std(axis=1)
    quality_flags = (channel_std < config.ARTIFACT_THRESHOLD_UV).astype(int).tolist()

    return {
        "schema_version":    config.SCHEMA_VERSION,
        "subject_id":        config.SUBJECT_ID,
        "session_id":        config.SESSION_ID,
        "device_id":         config.DEVICE_ID,
        "epoch_id":          f"{config.SESSION_ID}_{sequence_num:06d}",
        "sequence_num":      sequence_num,
        "timestamp_unix_ms": epoch_start_unix_ms,
        "task_label":        task_label,
        "sample_rate_hz":    config.SAMPLE_RATE_HZ,
        "epoch_duration_s":  config.EPOCH_DURATION_S,
        "n_samples":         config.N_SAMPLES_PER_EPOCH,
        "n_channels":        config.N_CHANNELS,
        "channel_names":     config.CHANNEL_NAMES,
        "units":             "microvolts",
        "eeg_data":          [
            [round(v, 4) for v in ch] for ch in epoch_data.tolist()
        ],
        "channel_quality":   quality_flags,
        "quality_score":     round(sum(quality_flags) / config.N_CHANNELS, 3),
    }


# ── Kafka Producer ────────────────────────────────────────────────────────────
@timer
@logger
def make_producer() -> KafkaProducer:
    return KafkaProducer(
        bootstrap_servers=config.KAFKA_BOOTSTRAP_SERVERS,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        key_serializer=lambda k: k.encode("utf-8"),
        acks=config.KAFKA_ACKS,
        retries=config.KAFKA_RETRIES,
        retry_backoff_ms=config.KAFKA_RETRY_BACKOFF_MS,
        linger_ms=config.KAFKA_LINGER_MS,
        compression_type=config.KAFKA_COMPRESSION,
        max_request_size=config.KAFKA_MAX_REQUEST_SIZE,
        request_timeout_ms=config.KAFKA_REQUEST_TIMEOUT_MS,
    )

@timer
@logger
def on_send_success(meta):
    log.debug("✓ partition=%d offset=%d", meta.partition, meta.offset)
@timer
@logger
def on_send_error(exc):
    log.error("✗ Send failed: %s", exc)


# ── Main loop ─────────────────────────────────────────────────────────────────
@timer
@logger
def run():
    log.info("ENV=%s  subject=%s  session=%s",
             config.ENV, config.SUBJECT_ID, config.SESSION_ID)
    log.info("Broker: %s  topic: %s",
             config.KAFKA_BOOTSTRAP_SERVERS, config.KAFKA_TOPIC)
    log.info("%d channels × %d samples @ %d Hz",
             config.N_CHANNELS, config.N_SAMPLES_PER_EPOCH, config.SAMPLE_RATE_HZ)

    simulator    = EEGSimulator()
    producer     = make_producer()
    sequence_num = 0
    label_cycle  = 0

    try:
        while True:
            loop_start = time.perf_counter()

            task_label          = config.TASK_LABELS[label_cycle % len(config.TASK_LABELS)]
            epoch_start_unix_ms = int(time.time() * 1000)
            epoch_data          = simulator.generate_epoch(task_label)
            message             = build_message(
                epoch_data, task_label, sequence_num, epoch_start_unix_ms
            )

            (producer
                .send(config.KAFKA_TOPIC, key=config.SESSION_ID, value=message)
                .add_callback(on_send_success)
                .add_errback(on_send_error))

            log.info("epoch=%04d  label=%-2s  quality=%.0f%%  good=%d/%d",
                     sequence_num, task_label,
                     message["quality_score"] * 100,
                     sum(message["channel_quality"]),
                     config.N_CHANNELS)

            sequence_num += 1
            label_cycle  += 1

            elapsed   = time.perf_counter() - loop_start
            time.sleep(max(0.0, config.EPOCH_DURATION_S - elapsed))

    except KeyboardInterrupt:
        log.info("Shutting down — flushing messages…")
    finally:
        producer.flush(timeout=10)
        producer.close()
        log.info("Producer closed.")


if __name__ == "__main__":
    run()