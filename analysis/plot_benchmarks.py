#!/usr/bin/env python3
"""
Построение сравнительных графиков по результатам бенчмарков (results/*.csv).

Читает CSV, снятые scripts/bench_prompts.py (а также CSV из llm_benches —
первые 11 колонок совместимы), и строит:

  summary_comparison.png        сравнение серий по 4 базовым параметрам
  scaling_by_prompt_length.png  деградация параметров с ростом длины промпта
  thermal_throttling.png        RPi: температура, частота ARM, троттлинг (если есть)
  threads_scaling.png           PP vs TG по числу потоков (если в данных >1 значения -t)
  thermal_timeline.png          температура во времени по *_telemetry.csv (если есть)

Использование:
    python plot_benchmarks.py                      # results/ -> plots/
    python plot_benchmarks.py --results DIR --out DIR
    python plot_benchmarks.py --filter-device RPi4B-4GB
"""
from __future__ import annotations

import argparse
import glob
import os
import re

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# --- Базовые параметры: колонка -> (заголовок, подпись оси Y, "больше = лучше") ---
METRICS = {
    "tokens_per_second": ("Скорость генерации", "токенов/с", True),
    "time_to_first_token": ("Время до первого токена", "секунды", False),
    "generation_time": ("Время генерации", "секунды", False),
    "prompt_processing_speed": ("Скорость обработки промпта", "токенов/с", True),
}

PROMPT_ORDER = ["short", "medium", "long"]
PROMPT_LABELS = {"short": "Короткий", "medium": "Средний", "long": "Длинный"}

# Выразительная качественная палитра (яркая, контрастная, дружелюбная к дальтоникам).
PALETTE = [
    "#4C72E0",  # насыщенный синий
    "#F5793B",  # тёплый оранжевый
    "#12B886",  # изумрудный
    "#E64980",  # маджента
    "#8B5CF6",  # фиолетовый
    "#F2C037",  # янтарный
    "#20C4D9",  # бирюзовый
    "#E8384F",  # коралловый красный
]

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
    "axes.linewidth": 1.0,
    "axes.titlecolor": "#1F2330",
    "text.color": "#2A2E3A",
    "axes.labelcolor": "#2A2E3A",
    "xtick.color": "#5A5F6E",
    "ytick.color": "#5A5F6E",
    "legend.framealpha": 0.9,
    "legend.edgecolor": "#D5D8E0",
})


# ────────────────────────────── загрузка данных ─────────────────────────────

def variant_of(path: str, df: pd.DataFrame) -> str | None:
    """Метка варианта из имени файла: benchmark_results_<variant>_<model>_...

    В прогонах до 2026-08 на этом месте стояло имя устройства (RPi4B-4GB) —
    тогда варианта нет. В прогонах серии E5–E8 там тег эксперимента
    (e5-peak, e6-mlock, e8-taskset), и без него разные конфигурации одной
    и той же модели слились бы в одну серию на графике.
    """
    name = os.path.basename(path)
    m = re.match(r"benchmark_results_([^_]+)_", name)
    if not m:
        return None
    tag = m.group(1)
    if "device" in df.columns and (df["device"].astype(str) == tag).any():
        return None
    return tag


def load_data(results_dir: str) -> pd.DataFrame:
    """Загружает и объединяет CSV бенчмарков (файлы телеметрии пропускаются)."""
    files = [f for f in sorted(glob.glob(os.path.join(results_dir, "*.csv")))
             if not f.endswith("_telemetry.csv")]
    if not files:
        raise SystemExit(f"В каталоге {results_dir!r} не найдено CSV-файлов бенчмарков.")
    frames = []
    for f in files:
        df = pd.read_csv(f)
        if "prompt_type" not in df.columns:      # не наш формат (например, sweep-*.csv)
            continue
        df["variant"] = variant_of(f, df)
        frames.append(df)
    if not frames:
        raise SystemExit(f"В {results_dir!r} нет CSV в формате bench_prompts/llm_benches.")
    df = pd.concat(frames, ignore_index=True)
    print(f"Загружено файлов: {len(frames)}; строк: {len(df)}; "
          f"моделей: {df['model'].nunique()}")
    return df


def load_telemetry(results_dir: str) -> pd.DataFrame | None:
    files = sorted(glob.glob(os.path.join(results_dir, "*_telemetry.csv")))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df if not df.empty else None


def add_series(df: pd.DataFrame, include_threads: bool = True) -> pd.DataFrame:
    """Метка серии: модель + (устройство) + (бэкенд) + (потоки), если они различаются.

    Один и тот же GGUF на 2 и на 4 потоках — это два разных эксперимента,
    как и сборка с BLAS против сборки без него; в легенде они должны
    читаться раздельно.
    """
    parts = [df["model"].astype(str)]
    if "device" in df.columns and df["device"].nunique() > 1:
        parts.append(df["device"].astype(str))
    if "backend" in df.columns and df["backend"].notna().any() and df["backend"].nunique() > 1:
        parts.append(df["backend"].astype(str))
    if "variant" in df.columns and df["variant"].notna().any() and df["variant"].nunique() > 1:
        parts.append(df["variant"].fillna("базовый").astype(str))
    if "ctx_size" in df.columns and df["ctx_size"].notna().any() and df["ctx_size"].nunique() > 1:
        ctx = "ctx" + df["ctx_size"].astype("Int64").astype(str)
        parts.append(ctx.mask(df["ctx_size"].isna(), "ctx?"))
    if (include_threads and "threads" in df.columns
            and df["threads"].notna().any() and df["threads"].nunique() > 1):
        # в волнах до 2026-08-01 колонка -t не писалась: такие прогоны нельзя
        # молча смешивать с остальными, поэтому они получают отдельную метку
        thr = df["threads"].astype("Int64").astype(str) + "t"
        parts.append(thr.mask(df["threads"].isna(), "-t не записан"))
    if len(parts) == 1:
        df = df.copy()
        df["series"] = parts[0]
        return df
    df = df.copy()
    df["series"] = parts[0].str.cat([p for p in parts[1:]], sep=" · ")
    return df


def order_prompts(values) -> list[str]:
    present = list(pd.unique(values))
    ordered = [p for p in PROMPT_ORDER if p in present]
    ordered += [p for p in present if p not in PROMPT_ORDER]
    return ordered


def make_palette(names: list[str]) -> dict[str, str]:
    return {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(names)}


def save(fig: plt.Figure, out_dir: str, name: str, what: str) -> None:
    path = os.path.join(out_dir, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"Сохранён {what}: {path}")


# ────────────────────────────── графики ─────────────────────────────────────

def grouped_bar_summary(df: pd.DataFrame, out_dir: str, colors: dict) -> None:
    """Сводка: по подграфику на параметр, столбцы по типам промптов, усы = stddev."""
    series = sorted(df["series"].unique())
    prompts = order_prompts(df["prompt_type"])
    x = np.arange(len(prompts))
    width = 0.8 / max(len(series), 1)

    n = len(METRICS)
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.5 * ncols, 5 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (col, (title, ylabel, higher_better)) in zip(axes, METRICS.items()):
        for i, s in enumerate(series):
            means, stds = [], []
            for p in prompts:
                sub = df[(df["series"] == s) & (df["prompt_type"] == p)][col].dropna()
                means.append(sub.mean() if len(sub) else np.nan)
                stds.append(sub.std(ddof=0) if len(sub) > 1 else 0.0)
            offset = (i - (len(series) - 1) / 2) * width
            bars = ax.bar(x + offset, means, width, yerr=stds, capsize=3,
                          label=s, color=colors[s], edgecolor="white", linewidth=0.5)
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)

        ax.set_title(f"{title}  ({'↑ лучше' if higher_better else '↓ лучше'})",
                     fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels([PROMPT_LABELS.get(p, p) for p in prompts])
        ax.set_xlabel("Тип промпта")
        ax.legend(fontsize=9)
        ax.margins(y=0.15)

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle("Сравнение по параметрам бенчмарка", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out_dir, "summary_comparison.png", "сводный график")


def scaling_lines(df: pd.DataFrame, out_dir: str, colors: dict) -> None:
    """Зависимость параметров от длины промпта в токенах."""
    series = sorted(df["series"].unique())
    n = len(METRICS)
    ncols = 2
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.5 * ncols, 5 * nrows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (col, (title, ylabel, higher_better)) in zip(axes, METRICS.items()):
        for s in series:
            sub = (df[df["series"] == s]
                   .groupby("prompt_tokens")[col]
                   .mean()
                   .sort_index())
            ax.plot(sub.index, sub.values, marker="o", label=s,
                    color=colors[s], linewidth=2.4, markersize=7,
                    markeredgecolor="white", markeredgewidth=1.3,
                    solid_capstyle="round")
        ax.set_title(f"{title}  ({'↑ лучше' if higher_better else '↓ лучше'})",
                     fontweight="bold")
        ax.set_xlabel("Токенов в промпте")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=9)
        ax.xaxis.set_major_formatter(mticker.FormatStrFormatter("%d"))

    for ax in axes[n:]:
        ax.set_visible(False)

    fig.suptitle("Масштабирование параметров по длине промпта",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out_dir, "scaling_by_prompt_length.png", "график масштабирования")


def thermal_plots(df: pd.DataFrame, out_dir: str, colors: dict) -> None:
    """RPi-специфика: температура, частота ARM и троттлинг во время замеров."""
    if "temp_c_max" not in df.columns or df["temp_c_max"].notna().sum() == 0:
        print("Пропущен thermal_throttling.png: в данных нет RPi-телеметрии.")
        return

    d = df[df["temp_c_max"].notna()].copy()
    series = sorted(d["series"].unique())
    prompts = order_prompts(d["prompt_type"])
    x = np.arange(len(prompts))
    width = 0.8 / max(len(series), 1)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    ax_temp, ax_freq, ax_scatter, ax_thr = axes.ravel()

    # (1) Максимальная температура SoC по типам промптов
    for i, s in enumerate(series):
        vals = [d[(d["series"] == s) & (d["prompt_type"] == p)]["temp_c_max"].mean()
                for p in prompts]
        offset = (i - (len(series) - 1) / 2) * width
        bars = ax_temp.bar(x + offset, vals, width, label=s, color=colors[s],
                           edgecolor="white", linewidth=0.5)
        ax_temp.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    ax_temp.axhline(80, color="#E8384F", linestyle="--", linewidth=1.4)
    ax_temp.text(0.99, 80, " порог троттлинга 80°C", color="#E8384F", fontsize=8,
                 va="bottom", ha="right", transform=ax_temp.get_yaxis_transform())
    ax_temp.set_title("Максимальная температура SoC  (↓ лучше)", fontweight="bold")
    ax_temp.set_ylabel("°C")
    ax_temp.set_xticks(x)
    ax_temp.set_xticklabels([PROMPT_LABELS.get(p, p) for p in prompts])
    ax_temp.set_xlabel("Тип промпта")
    ax_temp.legend(fontsize=9)
    ax_temp.margins(y=0.18)

    # (2) Минимальная частота ARM — прямой индикатор просадки под нагрузкой
    if "arm_mhz_min" in d.columns and d["arm_mhz_min"].notna().any():
        lowest = float(d["arm_mhz_min"].min())
        for i, s in enumerate(series):
            vals = [d[(d["series"] == s) & (d["prompt_type"] == p)]["arm_mhz_min"].mean()
                    for p in prompts]
            offset = (i - (len(series) - 1) / 2) * width
            bars = ax_freq.bar(x + offset, vals, width, label=s, color=colors[s],
                               edgecolor="white", linewidth=0.5)
            ax_freq.bar_label(bars, fmt="%.0f", padding=2, fontsize=8)
        # Просадка частоты — это единицы процентов от 1.5 ГГц; от нуля её не видно.
        ax_freq.set_ylim(bottom=max(0.0, lowest * 0.9))
        ax_freq.set_title("Минимальная частота ARM за прогон  (↑ лучше)", fontweight="bold")
        ax_freq.set_ylabel("МГц")
        ax_freq.set_xticks(x)
        ax_freq.set_xticklabels([PROMPT_LABELS.get(p, p) for p in prompts])
        ax_freq.set_xlabel("Тип промпта")
        ax_freq.legend(fontsize=9, loc="lower right")
        ax_freq.margins(y=0.18)
    else:
        ax_freq.set_visible(False)

    # (3) Скорость генерации против температуры — видно ли деградацию от нагрева
    for s in series:
        sub = d[d["series"] == s]
        ax_scatter.scatter(sub["temp_c_max"], sub["tokens_per_second"],
                           label=s, color=colors[s], s=55, alpha=0.85,
                           edgecolor="white", linewidth=1.0)
    ax_scatter.set_title("Скорость генерации против температуры", fontweight="bold")
    ax_scatter.set_xlabel("Максимальная температура за прогон, °C")
    ax_scatter.set_ylabel("токенов/с")
    ax_scatter.legend(fontsize=9)

    # (4) Доля прогонов, в которых поднимались throttle-флаги
    flags = [("thr_now", "троттлинг"), ("cap_now", "частота\nограничена"),
             ("uv_now", "просадка\nпитания"), ("soft_now", "мягкий\nлимит")]
    present = [(c, lab) for c, lab in flags if c in d.columns]
    if present:
        fx = np.arange(len(present))
        for i, s in enumerate(series):
            sub = d[d["series"] == s]
            vals = [100.0 * pd.to_numeric(sub[c], errors="coerce").fillna(0).mean()
                    for c, _ in present]
            offset = (i - (len(series) - 1) / 2) * width
            bars = ax_thr.bar(fx + offset, vals, width, label=s, color=colors[s],
                              edgecolor="white", linewidth=0.5)
            ax_thr.bar_label(bars, fmt="%.0f%%", padding=2, fontsize=8)
        ax_thr.set_title("Доля прогонов с активным флагом  (↓ лучше)", fontweight="bold")
        ax_thr.set_ylabel("% прогонов")
        ax_thr.set_xticks(fx)
        ax_thr.set_xticklabels([lab for _, lab in present], fontsize=9)
        ax_thr.set_ylim(0, 105)
        ax_thr.legend(fontsize=9)
    else:
        ax_thr.set_visible(False)

    fig.suptitle("Тепловой режим и троттлинг Raspberry Pi", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out_dir, "thermal_throttling.png", "график термики")


def threads_scaling(df: pd.DataFrame, out_dir: str) -> None:
    """PP ≠ TG: prefill упирается в ядра, decode — в память. Нужен разброс по -t."""
    if "threads" not in df.columns or df["threads"].dropna().nunique() < 2:
        return
    d = df[df["threads"].notna()].copy()
    d["threads"] = d["threads"].astype(int)
    # число потоков здесь — ось X, поэтому в метку конфигурации оно не входит:
    # иначе сборки cpu и blis слились бы в одну кривую и усреднились между собой
    d = add_series(d, include_threads=False)
    models = sorted(d["series"].unique())
    colors = make_palette(models)
    prompts = order_prompts(d["prompt_type"])

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, (col, title, ylabel) in zip(axes, [
        ("prompt_processing_speed", "Prefill (обработка промпта)", "токенов/с"),
        ("tokens_per_second", "Decode (генерация)", "токенов/с"),
    ]):
        for model in models:
            for j, p in enumerate(prompts):
                sub = (d[(d["series"] == model) & (d["prompt_type"] == p)]
                       .groupby("threads")[col].mean().sort_index())
                if sub.empty:
                    continue
                ax.plot(sub.index, sub.values, marker="o",
                        color=colors[model], linewidth=2.2, markersize=7,
                        linestyle=["-", "--", ":"][j % 3],
                        markeredgecolor="white", markeredgewidth=1.2,
                        label=f"{model} · {PROMPT_LABELS.get(p, p)}")
        ax.set_title(f"{title}  (↑ лучше)", fontweight="bold")
        ax.set_xlabel("Потоков (-t)")
        ax.set_ylabel(ylabel)
        ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # при сравнении двух сборок линий набирается дюжина: легенда внутри осей
    # начинает закрывать данные, поэтому выносим её под фигуру одним блоком
    handles, labels = axes[0].get_legend_handles_labels()
    if len(labels) > 6:
        fig.legend(handles, labels, fontsize=8, ncol=3,
                   loc="upper center", bbox_to_anchor=(0.5, 0.06))
        bottom = 0.08 if len(labels) <= 12 else 0.14
    else:
        for ax in axes:
            ax.legend(fontsize=8)
        bottom = 0.0

    fig.suptitle("Масштабирование по числу потоков", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, bottom, 1, 0.95))
    save(fig, out_dir, "threads_scaling.png", "график по потокам")


def thermal_timeline(tel: pd.DataFrame, out_dir: str) -> None:
    """Температура и частота внутри прогонов — по посемпльной телеметрии."""
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    ax_t, ax_f = axes
    prompts = order_prompts(tel["prompt_type"])
    colors = make_palette(prompts)

    for p in prompts:
        sub = tel[tel["prompt_type"] == p]
        for run_id, g in sub.groupby("run_id"):
            g = g.sort_values("t_offset")
            ax_t.plot(g["t_offset"], g["temp_c"], color=colors[p], alpha=0.75, linewidth=1.6)
            if "arm_mhz" in g.columns:
                ax_f.plot(g["t_offset"], g["arm_mhz"], color=colors[p], alpha=0.75, linewidth=1.6)
    for p in prompts:   # отдельные записи легенды, чтобы не плодить дубликаты
        ax_t.plot([], [], color=colors[p], linewidth=2.4, label=PROMPT_LABELS.get(p, p))

    ax_t.axhline(80, color="#E8384F", linestyle="--", linewidth=1.4)
    ax_t.set_title("Температура SoC внутри прогонов", fontweight="bold")
    ax_t.set_ylabel("°C")
    ax_t.legend(fontsize=9, title="Тип промпта")
    ax_f.set_title("Частота ARM внутри прогонов", fontweight="bold")
    ax_f.set_ylabel("МГц")
    ax_f.set_xlabel("Секунд от начала запроса")

    fig.suptitle("Динамика SoC во время запросов", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, out_dir, "thermal_timeline.png", "график динамики SoC")


# ────────────────────────────── сводные таблицы ─────────────────────────────

def print_summary_table(df: pd.DataFrame) -> None:
    cols = [c for c in METRICS if c in df.columns]
    extra = [c for c in ("temp_c_max", "arm_mhz_min", "thr_now") if c in df.columns
             and df[c].notna().any()]
    agg = (df.groupby(["series", "prompt_type"])[cols + extra].mean().round(2))
    print("\n=== Средние значения по сериям и типам промптов ===")
    print(agg.to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    default_results = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "results")
    default_plots = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                 "plots")
    parser.add_argument("--results", default=default_results,
                        help="каталог с CSV-файлами (по умолчанию: results/)")
    parser.add_argument("--out", default=default_plots,
                        help="каталог для графиков (по умолчанию: plots/)")
    parser.add_argument("--filter-device", default=None,
                        help="оставить только строки с этим device")
    parser.add_argument("--filter-model", default=None,
                        help="оставить только строки, где model содержит подстроку")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    df = load_data(args.results)

    if args.filter_device:
        df = df[df["device"] == args.filter_device]
    if args.filter_model:
        df = df[df["model"].str.contains(args.filter_model, case=False, na=False)]
    if df.empty:
        raise SystemExit("После фильтрации не осталось данных.")

    df = add_series(df)
    colors = make_palette(sorted(df["series"].unique()))

    grouped_bar_summary(df, args.out, colors)
    scaling_lines(df, args.out, colors)
    thermal_plots(df, args.out, colors)
    threads_scaling(df, args.out)

    tel = load_telemetry(args.results)
    if tel is not None:
        thermal_timeline(tel, args.out)

    print_summary_table(df)


if __name__ == "__main__":
    main()
