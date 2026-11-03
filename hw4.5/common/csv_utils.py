"""Append-only CSV writer. Every row gets the GPU UUID of the run that
produced it, so results from different Kaggle GPU configs can be merged
safely without mixing data.
"""
import csv
import os


def append_row(path, fieldnames, row, gpu_uuid):
    full_row = dict(row)
    full_row["gpu_uuid"] = gpu_uuid
    out_fields = list(fieldnames) + ["gpu_uuid"]
    file_exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        if not file_exists:
            writer.writeheader()
        writer.writerow(full_row)
