#!/usr/bin/env python3
"""Графики по CSV из llama-bench (results-sweep/).

`llama-bench` пишет свой формат, несовместимый с bench_prompts.py: одна строка —
один замер (`pp` либо `tg`) с колонками n_prompt/n_gen/avg_ts. Это синтетический
потолок железа без HTTP-обвязки — с ним сравниваются числа, снятые через сервер.

    uv run analysis/plot_sweep.py                         # results-sweep/ -> plots/sweep/
    uv run analysis/plot_sweep.py --results DIR --out DIR
"""
from __future__ import annotations

import argparse
import glob
import os

import matplotlib.pyplot as plt
import pandas as pd

PALETTE = ["#4C72E0", "#F5793B", "#12B886", "#E64980", "#8B5CF6", "#F2C037"]

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "figure.facecolor": "#FBFBFD",
    "axes.facecolor": "#F4F5F9",
    "font.size": 11,
    "axes.grid": True,
    "grid.color": "#FFFFFF",
    "grid.linewidth": 1.2,
    "axes.axisbelow": True,
    "axes.edgecolor": "#C9CDD6",
    "axes.titlecolor": "#1F2330",
    "text.color": "#2A2E3A",
    "axes.labelcolor": "#2A2E3A",
    "xtick.color": "#5A5F6E",
    "ytick.color": "#5A5F6E",
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#D5D8E0",
})


def load(results_dir: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(results_dir, "*.csv")))
    frames = [pd.read_csv(f) for f in files]
    frames = [f for f in frames if "avg_ts" in f.columns]
    if not frames:
        raise SystemExit(f"В {results_dir!r} нет CSV в формате llama-bench.")
    df = pd.concat(frames, ignore_index=True)
    df["model_name"] = (df["model_filename"].astype(str).str.split("/").str[-1]
                        .str.replace("-Instruct", "", regex=False)
                        .str.replace(".gguf", "", regex=False))
    # тип замера: prefill (n_prompt>0) или decode (n_gen>0)
    df["kind"] = df.apply(
        lambda r: f"pp{int(r['n_prompt'])}" if int(r["n_prompt"]) > 0 else f"tg{int(r['n_gen'])}",
        axis=1)
    print(f"Загружено файлов: {len(frames)}; строк: {len(df)}; "
          f"моделей: {df['model_name'].nunique()}")
    return df


def plot_threads(df: pd.DataFrame, out_dir: str) -> None:
    kinds = sorted(df["kind"].unique(), key=lambda k: (k[:2], int(k[2:])))
    models = sorted(df["model_name"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 5), squeeze=False)
    for ax, model in zip(axes[0], models):
        d = df[df["model_name"] == model]
        for i, kind in enumerate(kinds):
            sub = d[d["kind"] == kind].groupby("n_threads")["avg_ts"].mean().sort_index()
            ax.plot(sub.index, sub.values, marker="o", linewidth=2,
                    color=PALETTE[i % len(PALETTE)], label=kind)
            for x, y in sub.items():
                ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                            xytext=(0, 7), ha="center", fontsize=9)
        ax.set_title(f"llama-bench: потолок железа\n{model}")
        ax.set_xlabel("Потоков (-t)")
        ax.set_ylabel("токенов/с")
        ax.set_xticks(sorted(d["n_threads"].unique()))
        ax.legend(title="Замер")
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "sweep_threads.png")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранён график потолка: {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results-sweep", help="каталог с CSV llama-bench")
    ap.add_argument("--out", default="plots/sweep", help="каталог для графиков")
    args = ap.parse_args()
    plot_threads(load(args.results), args.out)


if __name__ == "__main__":
    main()
