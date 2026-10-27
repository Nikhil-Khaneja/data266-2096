"""Plots throughput vs batch size from batch_scaling.csv."""
import csv
import os

import matplotlib.pyplot as plt

HW_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(HW_DIR, "results", "part_a_batch_scaling", "batch_scaling.csv")
FIG_DIR = os.path.join(HW_DIR, "figures")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    batch_sizes = []
    throughputs = []
    with open(CSV_PATH, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            batch_sizes.append(int(row["batch_size"]))
            throughputs.append(float(row["throughput_samples_per_sec"]))

    plt.figure(figsize=(7, 5))
    plt.plot(batch_sizes, throughputs, marker="o")
    plt.xscale("log", base=2)
    plt.xlabel("Batch size")
    plt.ylabel("Throughput (samples/sec)")
    plt.title("HW4.5 Part A -- throughput vs batch size (RTX 5090)")
    plt.grid(True, which="both", alpha=0.3)
    out_path = os.path.join(FIG_DIR, "part_a_throughput_vs_batch_size.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print("saved", out_path)


if __name__ == "__main__":
    main()
