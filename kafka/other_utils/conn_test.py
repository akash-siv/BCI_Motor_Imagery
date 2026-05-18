# save as check_kafka.py and run it: python check_kafka.py
import sys
import os
import socket

sys.path.append(os.path.join(os.path.dirname(__file__), "..", ".."))
from config import KAFKA_BOOTSTRAP_SERVERS

_host, _port_str = KAFKA_BOOTSTRAP_SERVERS.rsplit(":", 1)
host = _host
port = int(_port_str)

try:
    sock = socket.create_connection((host, port), timeout=5)
    sock.close()
    print(f"✅ TCP connection to {host}:{port} succeeded — Kafka port is reachable")
except Exception as e:
    print(f"❌ Cannot reach {host}:{port} — {e}")