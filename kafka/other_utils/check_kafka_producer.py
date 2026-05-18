# save as check_kafka_producer.py
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from config import KAFKA_BOOTSTRAP_SERVERS, KAFKA_TOPIC

from kafka import KafkaProducer
from kafka.errors import NoBrokersAvailable
import json

BOOTSTRAP = KAFKA_BOOTSTRAP_SERVERS

try:
    producer = KafkaProducer(
        bootstrap_servers=BOOTSTRAP,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        request_timeout_ms=10000,
        connections_max_idle_ms=15000,
    )

    # Send one tiny test message
    future = producer.send(KAFKA_TOPIC, value={"test": "hello from Windows"})
    record = future.get(timeout=10)   # blocks until broker acknowledges

    print(f"✅ Message delivered!")
    print(f"   topic     : {record.topic}")
    print(f"   partition : {record.partition}")
    print(f"   offset    : {record.offset}")

    producer.flush()
    producer.close()

except NoBrokersAvailable:
    print(f"❌ No brokers available at {BOOTSTRAP}")
    print("   Check: is the broker container running in Portainer?")
    print("   Check: is port 9092 exposed in your compose file?")
except Exception as e:
    print(f"❌ Error: {type(e).__name__}: {e}")