from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import pandas as pd


def label_gen(ver, thr):
    match str(ver):
        case 'hybrid' | 'omp':
            return f"{ver} – {thr}t"
        case 'neon' | 'seq':
            return f"{ver}"
    raise ValueError

def chart_time(df, title: str, filename: str):
    fig, ax = plt.subplots(figsize=(9, 5))

    for (ver, thr), grupo in df.groupby(["version", "threads"]):
        grupo_sorted = grupo.sort_values("size")
        ax.plot(
            grupo_sorted["size"], grupo_sorted["time-mean"], marker="o", label=label_gen(ver, thr)
        )

    ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel("Size")
    ax.set_ylabel("Time mean (ms)")
    ax.legend(title="version – threads")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(DST / filename, dpi=150)
    plt.close(fig)


def chart_speedup(df, title: str, filename: str):
    seq = df[(df["version"] == "seq") & (df["threads"] == 1)]
    if seq.empty:
        print("[WARN] Sin secuencial, saltando.")
        return

    seq_ref = seq.set_index("size")["time-mean"]

    fig, ax = plt.subplots(figsize=(9, 5))

    for (ver, thr), grupo in df.groupby(["version", "threads"]):
        grupo_sorted = grupo.sort_values("size")
        speedup = grupo_sorted["size"].map(seq_ref) / grupo_sorted["time-mean"]
        ax.plot(grupo_sorted["size"], speedup, marker="o", label=label_gen(ver, thr))

    ax.axhline(1, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel("Size")
    ax.set_ylabel("Speedup (seq / parallel)")
    ax.legend(title="version – threads")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(DST / filename, dpi=150)
    plt.close(fig)


def chart_efficiency(df, title: str, filename: str):
    PARALLEL_VERSIONS = {"omp", "hybrid"}
    seq = df[(df["version"] == "seq") & (df["threads"] == 1)]
    if seq.empty:
        print("[WARN] Sin secuencial, saltando.")
        return

    seq_ref = seq.groupby("size")["time-mean"].mean()

    fig, ax = plt.subplots(figsize=(9, 5))

    parallel = df[df["version"].isin(PARALLEL_VERSIONS)]
    for (ver, thr), grupo in parallel.groupby(["version", "threads"]):
        grupo_sorted = grupo.sort_values("size")
        efficiency = (grupo_sorted["size"].map(seq_ref) / grupo_sorted["time-mean"]) / thr
        ax.plot(grupo_sorted["size"], efficiency, marker="o", label=label_gen(ver, thr))

    ax.axhline(1, color="gray", linestyle="--", linewidth=0.8)  # eficiencia perfecta
    ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel("Size")
    ax.set_ylabel("Efficiency (speedup / threads)")
    ax.legend(title="version – threads")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(DST / filename, dpi=150)
    plt.close(fig)

def chart_ipc(df, title: str, filename: str):
    fig, ax = plt.subplots(figsize=(9, 5))

    for (ver, thr), grupo in df.groupby(["version", "threads"]):
        grupo_sorted = grupo.sort_values("size")
        ipc = grupo_sorted["instructions"] / grupo_sorted["cycles"]
        ax.plot(grupo_sorted["size"], ipc, marker="o", label=label_gen(ver, thr))

    ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel("Size")
    ax.set_ylabel("IPC (instructions / cycles)")
    ax.legend(title="version – threads")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(DST / filename, dpi=150)
    plt.close(fig)

def chart_cache_miss_rate(df, title: str, filename: str):
    fig, ax = plt.subplots(figsize=(9, 5))

    for (ver, thr), grupo in df.groupby(["version", "threads"]):
        grupo_sorted = grupo.sort_values("size")
        miss_rate = grupo_sorted["cache-misses"] / grupo_sorted["cache-references"]
        ax.plot(grupo_sorted["size"], miss_rate, marker="o", label=label_gen(ver, thr))

    ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel("Size")
    ax.set_ylabel("Cache miss rate (misses / references)")
    ax.legend(title="version – threads")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(DST / filename, dpi=150)
    plt.close(fig)

def chart_bandwidth(df, bytes_per_element: int, title: str, filename: str):
    fig, ax = plt.subplots(figsize=(9, 5))

    for (ver, thr), grupo in df.groupby(["version", "threads"]):
        grupo_sorted = grupo.sort_values("size")
        bandwidth = (grupo_sorted["size"] * bytes_per_element) / grupo_sorted["time-mean"]
        ax.plot(grupo_sorted["size"], bandwidth, marker="o", label=label_gen(ver, thr))

    ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel("Size")
    ax.set_ylabel("Bandwidth (bytes / ms)")
    ax.legend(title="version – threads")
    ax.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(DST / filename, dpi=150)
    plt.close(fig)    


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Genera gráficas a partir de resultados de benchmarks.")
    parser.add_argument("date_time", nargs="+", help="Carpeta(s) con fecha, ej: 20260611_182724")
    args = parser.parse_args()

    for date_time in args.date_time:
        CSV = Path("results", date_time, "data.csv")
        DST = Path("charts", date_time)

        df = pd.read_csv(CSV, sep=";")
        DST.mkdir(parents=True, exist_ok=True)

        for (kernel,), group in df.groupby(["kernel"]):
            chart_time(group, f"Kernel: {kernel}", f'time_{kernel}.png')
            chart_speedup(group, f"Speedup – Kernel: {kernel}", f'speedup_{kernel}.png')
            chart_efficiency(group, f"Efficiency – Kernel: {kernel}", f'efficiency_{kernel}.png')
            chart_ipc(group, f"IPC – Kernel: {kernel}", f"ipc_{kernel}.png")
            chart_cache_miss_rate(group, f"Cache Miss Rate – Kernel: {kernel}",
                                  f"cache_miss_rate_{kernel}.png")

            if str(kernel) == "triad":
                chart_bandwidth(group, 12, f"Bandwidth – Kernel: {kernel}", f"bandwidth_{kernel}.png")