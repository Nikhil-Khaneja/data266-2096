"""Appends one line to RUN_LOG.txt for every script run, tagged with the
GPU UUID and a timestamp, so the chronological record survives across
separate Kaggle kernel runs on different GPU configs.
"""
import datetime
import os

RUN_LOG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "RUN_LOG.txt")


def log(message, gpu_uuid):
    timestamp = datetime.datetime.utcnow().isoformat()
    line = timestamp + " | " + gpu_uuid + " | " + message + "\n"
    with open(RUN_LOG_PATH, "a") as f:
        f.write(line)
