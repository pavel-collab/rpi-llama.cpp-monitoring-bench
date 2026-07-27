#!/usr/bin/env python3
# /// script
# requires-python = ">=3.8"
# dependencies = []
# ///
"""
bench_prompts.py — бенчмарк llama-server на реальных промптах (short/medium/long).

Порт метрик из llm_benches (LM Studio) на llama.cpp + RPi-специфика этого проекта:
к каждому прогону прикладывается телеметрия SoC (температура, частота ARM,
throttle-флаги), снятая ВО ВРЕМЯ самого запроса — так видно, где sustained-режим
упирается в троттлинг.

Запускается НА Raspberry Pi (или на любой машине рядом с сервером) — нужен только
stdlib Python 3.8+, ни jq, ни bc, ни pip-пакетов. Inline-метаданные (PEP 723)
в шапке объявляют пустой список зависимостей: `uv run scripts/bench_prompts.py`
поднимет голое окружение и не потянет на Pi pandas/matplotlib.

Сервер должен быть поднят заранее, например:
    ~/llama.cpp/build/bin/llama-server -m ~/models/model.gguf \\
        -t 4 -c 8192 --host 0.0.0.0 --port 8080 --metrics

Примеры:
    ./scripts/bench_prompts.py                        # всё по умолчанию, localhost:8080
    ./scripts/bench_prompts.py --url http://192.168.0.120:8080 --threads 4
    ./scripts/bench_prompts.py --prompt-types short medium --runs 3 --n-predict 128
    ./scripts/bench_prompts.py --cool-to 55 --cooldown 15   # честный sustained-режим

CSV-схема — надмножество формата llm_benches: первые 11 колонок совпадают
один-в-один, поэтому графики строятся и по смешанным данным (Pi + Mac).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPTS_DIR = os.path.join(ROOT, "prompts")
RESULTS_DIR = os.path.join(ROOT, "results")

PROMPT_TYPES = ["short", "medium", "long"]
PROMPT_DESCRIPTIONS = {
    "short": "~50 токенов — латентность / TTFT",
    "medium": "~500-1000 токенов — типовой сценарий",
    "long": "~2000-4000 токенов — обработка контекста",
}

# Порядок колонок CSV. Первые 11 — формат llm_benches (совместимость графиков),
# дальше — расширения этого проекта.
FIELDS = [
    # --- совместимо с llm_benches ---
    "device", "model", "prompt_type", "run",
    "prompt_tokens", "completion_tokens", "total_tokens",
    "tokens_per_second", "time_to_first_token", "generation_time",
    "prompt_processing_speed",
    # --- контекст запуска ---
    "timestamp", "run_id", "prompt_file", "total_time",
    "threads", "ctx_size", "n_predict", "temperature", "backend",
    # --- тайминги самого llama.cpp (если сервер их отдал) ---
    "server_prompt_ms", "server_prompt_per_second",
    "server_predicted_ms", "server_predicted_per_second",
    "kv_cache_usage_ratio",
    # --- RPi-телеметрия за время запроса ---
    "temp_c_before", "temp_c_mean", "temp_c_max", "temp_c_after",
    "arm_mhz_before", "arm_mhz_mean", "arm_mhz_min", "arm_mhz_after",
    "core_v", "throttled_hex",
    "thr_now", "thr_occ", "uv_now", "uv_occ", "cap_now", "soft_now",
    "telemetry_samples",
]

TELEMETRY_FIELDS = [
    "timestamp", "run_id", "model", "prompt_type", "run", "t_offset",
    "temp_c", "arm_mhz", "core_v", "throttled_hex",
    "thr_now", "cap_now", "uv_now", "soft_now",
]


# ────────────────────────────── RPi-телеметрия ──────────────────────────────

class SocSampler:
    """Периодически снимает vcgencmd в фоне, пока идёт запрос.

    На машинах без vcgencmd (Mac, x86) молча деградирует до пустых значений —
    скрипт остаётся пригодным для замеров вне Pi, чтобы сравнивать железо.
    """

    def __init__(self, interval: float = 1.0, vcgencmd: str = "vcgencmd"):
        self.interval = interval
        self.vcgencmd = vcgencmd
        self.available = shutil.which(vcgencmd) is not None
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._t0 = 0.0

    def _run(self, *args: str) -> str:
        try:
            out = subprocess.run([self.vcgencmd, *args], capture_output=True,
                                 text=True, timeout=5)
            return out.stdout.strip()
        except Exception:
            return ""

    def sample(self) -> dict:
        """Один снимок: температура, частота ARM, напряжение, throttle-биты."""
        if not self.available:
            return {}
        temp = self._run("measure_temp")              # temp=54.0'C
        clock = self._run("measure_clock", "arm")     # frequency(48)=1500398464
        thr = self._run("get_throttled")              # throttled=0x0
        volt = self._run("measure_volts", "core")     # volt=0.8625V

        s: dict = {}
        m = re.search(r"temp=([\d.]+)", temp)
        if m:
            s["temp_c"] = float(m.group(1))
        m = re.search(r"=(\d+)", clock)
        if m:
            s["arm_mhz"] = int(m.group(1)) / 1e6
        m = re.search(r"volt=([\d.]+)", volt)
        if m:
            s["core_v"] = float(m.group(1))
        m = re.search(r"throttled=(0x[0-9a-fA-F]+)", thr)
        if m:
            raw = int(m.group(1), 16)
            s["throttled_hex"] = m.group(1)
            # Биты 0..3 — состояние сейчас, 16..19 — «случалось за сессию».
            s["uv_now"] = (raw >> 0) & 1
            s["cap_now"] = (raw >> 1) & 1
            s["thr_now"] = (raw >> 2) & 1
            s["soft_now"] = (raw >> 3) & 1
            s["uv_occ"] = (raw >> 16) & 1
            s["cap_occ"] = (raw >> 17) & 1
            s["thr_occ"] = (raw >> 18) & 1
            s["soft_occ"] = (raw >> 19) & 1
        return s

    # --- фоновый сбор на время одного запроса ---

    def start(self) -> None:
        self.samples = []
        self._stop.clear()
        if not self.available:
            return
        self._t0 = time.perf_counter()

        def loop() -> None:
            while not self._stop.is_set():
                s = self.sample()
                if s:
                    s["t_offset"] = round(time.perf_counter() - self._t0, 2)
                    self.samples.append(s)
                self._stop.wait(self.interval)

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self) -> list[dict]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=6)
            self._thread = None
        return self.samples

    def aggregate(self) -> dict:
        """Сводка по семплам запроса: max температуры, min частоты, OR флагов."""
        if not self.samples:
            return {"telemetry_samples": 0}
        temps = [s["temp_c"] for s in self.samples if "temp_c" in s]
        mhz = [s["arm_mhz"] for s in self.samples if "arm_mhz" in s]
        volts = [s["core_v"] for s in self.samples if "core_v" in s]
        agg: dict = {"telemetry_samples": len(self.samples)}
        if temps:
            agg["temp_c_mean"] = round(sum(temps) / len(temps), 1)
            agg["temp_c_max"] = max(temps)
        if mhz:
            agg["arm_mhz_mean"] = round(sum(mhz) / len(mhz), 1)
            agg["arm_mhz_min"] = round(min(mhz), 1)
        if volts:
            agg["core_v"] = volts[-1]
        last = self.samples[-1]
        if "throttled_hex" in last:
            agg["throttled_hex"] = last["throttled_hex"]
        # Флаг «сейчас» считаем сработавшим, если он был поднят хоть в одном семпле.
        for flag in ("thr_now", "cap_now", "uv_now", "soft_now"):
            vals = [s.get(flag, 0) for s in self.samples]
            agg[flag] = max(vals) if vals else 0
        for flag in ("thr_occ", "uv_occ"):
            agg[flag] = last.get(flag, 0)
        return agg


# ────────────────────────────── определение железа ──────────────────────────

def detect_device() -> str:
    """Короткое имя железа для колонки device и имени CSV."""
    # Raspberry Pi: /proc/device-tree/model + объём RAM
    model_path = "/proc/device-tree/model"
    if os.path.exists(model_path):
        try:
            with open(model_path, "rb") as f:
                model = f.read().decode("utf-8", "ignore").strip("\x00 \n")
        except OSError:
            model = ""
        if "Raspberry Pi" in model:
            m = re.search(r"Raspberry Pi (\d+)(?:\s+Model\s+(\w+))?", model)
            name = f"RPi{m.group(1)}{m.group(2) or ''}" if m else "RPi"
            gb = _total_ram_gb()
            return f"{name}-{gb}GB" if gb else name

    if sys.platform == "darwin":
        try:
            brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                   capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            brand = ""
        m = re.search(r"Apple (M\d+)(?:\s+(Pro|Max|Ultra))?", brand)
        if m:
            return f"{m.group(1)}-{m.group(2)}" if m.group(2) else m.group(1)
        return "Mac-Intel"

    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo") as f:
                for line in f:
                    if line.startswith("model name"):
                        return line.split(":", 1)[1].strip().replace(" ", "-")[:24]
        except OSError:
            pass
    return "Unknown"


def _total_ram_gb() -> int | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    kb = int(re.search(r"(\d+)", line).group(1))
                    return round(kb / 1024 / 1024)
    except (OSError, AttributeError, ValueError):
        return None
    return None


# ────────────────────────────── работа с сервером ───────────────────────────

def http_json(url: str, timeout: float = 10.0) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return None


def http_text(url: str, timeout: float = 10.0) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode("utf-8", "ignore")
    except Exception:
        return None


def server_props(base_url: str) -> dict:
    """/props llama-server: имя модели, n_ctx, параметры генерации."""
    props = http_json(f"{base_url}/props") or {}
    info: dict = {}
    model = props.get("model_path") or props.get("model")
    gen = props.get("default_generation_settings") or {}
    if not model:
        model = gen.get("model")
    if model:
        info["model"] = os.path.basename(str(model))
    n_ctx = gen.get("n_ctx") or props.get("n_ctx")
    if n_ctx:
        info["ctx_size"] = n_ctx
    params = gen.get("params") or gen
    for key in ("n_threads", "threads"):
        if isinstance(params, dict) and params.get(key):
            info["threads"] = params[key]
            break
    return info


def kv_cache_usage(metrics_url: str | None) -> float | None:
    """llamacpp:kv_cache_usage_ratio из /metrics (нужен --metrics у сервера)."""
    if not metrics_url:
        return None
    text = http_text(metrics_url, timeout=5)
    if not text:
        return None
    m = re.search(r"^llamacpp:kv_cache_usage_ratio\s+([\d.eE+-]+)", text, re.M)
    return float(m.group(1)) if m else None


def wait_for_server(base_url: str, attempts: int = 30) -> bool:
    for _ in range(attempts):
        if http_json(f"{base_url}/health", timeout=3) is not None or \
           http_json(f"{base_url}/props", timeout=3) is not None:
            return True
        time.sleep(1)
    return False


# ────────────────────────────── один прогон ─────────────────────────────────

def run_request(base_url: str, model: str, prompt: str, n_predict: int,
                temperature: float, timeout: float, sampler: SocSampler) -> dict:
    """Стримящий запрос к /v1/chat/completions с замером TTFT по wall-clock.

    Стрим нужен именно для честного TTFT: llama.cpp сообщает prompt_ms в timings,
    но это время prefill внутри сервера, без сетевой задержки и без ожидания
    в очереди — для «ощущаемой» латентности берём момент прихода первого токена.
    """
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": n_predict,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "cache_prompt": False,   # иначе повторный прогон считает prefill из кеша
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    res: dict = {"chunks": 0}
    before = sampler.sample()
    sampler.start()
    t_start = time.perf_counter()
    t_first: float | None = None
    usage: dict = {}
    timings: dict = {}

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "ignore").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if obj.get("usage"):
                    usage = obj["usage"]
                if obj.get("timings"):
                    timings = obj["timings"]
                choices = obj.get("choices") or []
                delta = choices[0].get("delta", {}) if choices else {}
                content = delta.get("content")
                if content:
                    if t_first is None:
                        t_first = time.perf_counter()
                    res["chunks"] += 1
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "ignore")[:400]
        raise RuntimeError(f"HTTP {e.code}: {body}") from None
    except Exception as e:
        raise RuntimeError(f"{type(e).__name__}: {e}") from None
    finally:
        t_end = time.perf_counter()
        sampler.stop()

    after = sampler.sample()
    agg = sampler.aggregate()

    ttft = (t_first - t_start) if t_first is not None else None
    total_time = t_end - t_start
    # generation_time = чистый decode (как stats.generation_time в LM Studio)
    gen_time = (t_end - t_first) if t_first is not None else None

    prompt_tokens = usage.get("prompt_tokens") or timings.get("prompt_n")
    completion_tokens = usage.get("completion_tokens") or timings.get("predicted_n") \
        or (res["chunks"] or None)
    total_tokens = usage.get("total_tokens")
    if total_tokens is None and prompt_tokens and completion_tokens:
        total_tokens = prompt_tokens + completion_tokens

    tps = (completion_tokens / gen_time) if (completion_tokens and gen_time) else None
    pps = (prompt_tokens / ttft) if (prompt_tokens and ttft) else None

    res.update({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "tokens_per_second": round(tps, 3) if tps else None,
        "time_to_first_token": round(ttft, 4) if ttft else None,
        "generation_time": round(gen_time, 4) if gen_time else None,
        "prompt_processing_speed": round(pps, 2) if pps else None,
        "total_time": round(total_time, 4),
        "server_prompt_ms": timings.get("prompt_ms"),
        "server_prompt_per_second": timings.get("prompt_per_second"),
        "server_predicted_ms": timings.get("predicted_ms"),
        "server_predicted_per_second": timings.get("predicted_per_second"),
        "temp_c_before": before.get("temp_c"),
        "temp_c_after": after.get("temp_c"),
        "arm_mhz_before": round(before["arm_mhz"], 1) if "arm_mhz" in before else None,
        "arm_mhz_after": round(after["arm_mhz"], 1) if "arm_mhz" in after else None,
    })
    res.update(agg)
    return res


def cooldown(sampler: SocSampler, seconds: float, cool_to: float | None,
             timeout: float, quiet: bool = False) -> None:
    """Пауза между прогонами: фиксированная + опционально до целевой температуры."""
    if seconds > 0:
        time.sleep(seconds)
    if cool_to is None or not sampler.available:
        return
    deadline = time.time() + timeout
    while time.time() < deadline:
        t = sampler.sample().get("temp_c")
        if t is None or t <= cool_to:
            return
        if not quiet:
            print(f"    остывание: {t:.1f}°C > {cool_to:.0f}°C ...", flush=True)
        time.sleep(5)


# ────────────────────────────── main ────────────────────────────────────────

def load_prompt(prompt_type: str, variation: int) -> str:
    path = os.path.join(PROMPTS_DIR, f"{prompt_type}_{variation}.txt")
    if not os.path.exists(path):
        sys.exit(f"Не найден файл промпта: {path}")
    with open(path, encoding="utf-8") as f:
        return f.read()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=os.environ.get("LLAMA_URL", "http://localhost:8080"),
                   help="базовый URL llama-server (по умолчанию http://localhost:8080)")
    p.add_argument("--model", default=None,
                   help="имя модели для CSV и поля model запроса (по умолчанию — из /props)")
    p.add_argument("--prompt-types", nargs="+", default=PROMPT_TYPES,
                   choices=PROMPT_TYPES, help="какие типы промптов гонять")
    p.add_argument("--runs", type=int, default=5,
                   help="сколько вариаций промпта на тип (1..5), по умолчанию 5")
    p.add_argument("--n-predict", type=int, default=128,
                   help="максимум генерируемых токенов (на RPi 500 — это очень долго)")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--threads", type=int, default=None,
                   help="значение -t сервера: пишется в CSV как параметр эксперимента")
    p.add_argument("--ctx-size", type=int, default=None, help="значение -c сервера (для CSV)")
    p.add_argument("--backend", default=None,
                   help="метка сборки для CSV и легенды графиков: cpu (по умолчанию), "
                        "openblas, blis, lmstudio, ...")
    p.add_argument("--cooldown", type=float, default=5.0,
                   help="пауза между прогонами, секунд")
    p.add_argument("--cool-to", type=float, default=None,
                   help="дополнительно ждать, пока SoC не остынет до N °C")
    p.add_argument("--cool-timeout", type=float, default=180.0,
                   help="максимум ожидания остывания, секунд")
    p.add_argument("--telemetry-interval", type=float, default=1.0,
                   help="период опроса vcgencmd во время запроса, секунд")
    p.add_argument("--telemetry-csv", action="store_true",
                   help="писать посемпльную телеметрию в отдельный CSV")
    p.add_argument("--timeout", type=float, default=1800.0,
                   help="таймаут одного запроса, секунд")
    p.add_argument("--warmup", action="store_true",
                   help="прогревочный запрос перед серией (не пишется в CSV)")
    p.add_argument("--out", default=None, help="путь к выходному CSV")
    p.add_argument("--metrics-url", default=None,
                   help="URL /metrics сервера (по умолчанию <url>/metrics)")
    p.add_argument("--no-metrics", action="store_true", help="не опрашивать /metrics")
    args = p.parse_args()

    base_url = args.url.rstrip("/")
    metrics_url = None if args.no_metrics else (args.metrics_url or f"{base_url}/metrics")

    print("=" * 60)
    print("llama.cpp benchmark на реальных промптах")
    print("=" * 60)

    if not wait_for_server(base_url, attempts=5):
        sys.exit(f"Сервер недоступен: {base_url}\n"
                 f"Поднимите llama-server -m <model.gguf> --host 0.0.0.0 --port 8080 --metrics")

    props = server_props(base_url)
    model = args.model or props.get("model") or "unknown-model"
    threads = args.threads if args.threads is not None else props.get("threads")
    ctx_size = args.ctx_size if args.ctx_size is not None else props.get("ctx_size")
    device = detect_device()

    sampler = SocSampler(interval=args.telemetry_interval)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_clean = re.sub(r"[^\w.-]+", "_", str(model))
    out_csv = args.out or os.path.join(
        RESULTS_DIR, f"benchmark_results_{device}_{model_clean}_{stamp}.csv")
    tel_csv = os.path.splitext(out_csv)[0] + "_telemetry.csv" if args.telemetry_csv else None

    print(f"  Устройство:   {device}")
    print(f"  Модель:       {model}")
    print(f"  Сервер:       {base_url}")
    print(f"  Потоки / ctx: {threads} / {ctx_size}")
    print(f"  n_predict:    {args.n_predict}   temperature: {args.temperature}")
    print(f"  Промпты:      {', '.join(args.prompt_types)} × {args.runs}")
    print(f"  Телеметрия:   {'vcgencmd, ' + str(args.telemetry_interval) + ' c' if sampler.available else 'нет (не Raspberry Pi)'}")
    print(f"  Выход:        {out_csv}")
    print()

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    if tel_csv:
        with open(tel_csv, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=TELEMETRY_FIELDS).writeheader()

    if args.warmup:
        print("Прогрев (результат не пишется)...")
        try:
            run_request(base_url, model, load_prompt("short", 1), 16,
                        args.temperature, args.timeout, sampler)
        except RuntimeError as e:
            print(f"  прогрев не удался: {e}")
        cooldown(sampler, args.cooldown, args.cool_to, args.cool_timeout)

    failures = 0
    for prompt_type in args.prompt_types:
        print("=" * 60)
        print(f"{prompt_type.upper()} ({PROMPT_DESCRIPTIONS[prompt_type]})")
        print("=" * 60)
        for run in range(1, args.runs + 1):
            prompt_file = f"{prompt_type}_{run}.txt"
            prompt = load_prompt(prompt_type, run)
            run_id = f"{stamp}_{prompt_type}_{run}"
            print(f"  {prompt_file}", flush=True)
            try:
                res = run_request(base_url, model, prompt, args.n_predict,
                                  args.temperature, args.timeout, sampler)
            except RuntimeError as e:
                failures += 1
                print(f"    ОШИБКА: {e}")
                cooldown(sampler, args.cooldown, args.cool_to, args.cool_timeout)
                continue

            row = {k: res.get(k) for k in FIELDS}
            row.update({
                "device": device, "model": model, "prompt_type": prompt_type,
                "run": run, "prompt_file": prompt_file, "run_id": run_id,
                "timestamp": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                "threads": threads, "ctx_size": ctx_size,
                "n_predict": args.n_predict, "temperature": args.temperature,
                "backend": args.backend or os.environ.get("BENCH_BACKEND") or "cpu",
                "kv_cache_usage_ratio": kv_cache_usage(metrics_url),
            })
            with open(out_csv, "a", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writerow(row)

            if tel_csv:
                with open(tel_csv, "a", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=TELEMETRY_FIELDS)
                    for s in sampler.samples:
                        w.writerow({
                            "timestamp": row["timestamp"], "run_id": run_id,
                            "model": model, "prompt_type": prompt_type, "run": run,
                            **{k: s.get(k) for k in TELEMETRY_FIELDS[5:]},
                        })

            def fmt(v, unit="", nd=2):
                return f"{v:.{nd}f}{unit}" if isinstance(v, (int, float)) else "n/a"

            line = (f"    TTFT={fmt(row['time_to_first_token'], 's', 3)}  "
                    f"decode={fmt(row['tokens_per_second'], ' tok/s')}  "
                    f"prefill={fmt(row['prompt_processing_speed'], ' tok/s')}  "
                    f"tokens={row['prompt_tokens']}→{row['completion_tokens']}")
            if row.get("temp_c_max") is not None:
                line += (f"  temp={fmt(row['temp_c_max'], '°C', 1)}"
                         f"  arm_min={fmt(row['arm_mhz_min'], ' МГц', 0)}"
                         f"{'  THROTTLED' if row.get('thr_now') else ''}")
            print(line, flush=True)

            cooldown(sampler, args.cooldown, args.cool_to, args.cool_timeout)

    print()
    print("=" * 60)
    print(f"Готово. Результаты: {out_csv}" + (f"\nТелеметрия: {tel_csv}" if tel_csv else ""))
    if failures:
        print(f"Неудачных прогонов: {failures}")
    print("=" * 60)
    print_summary(out_csv, args.prompt_types)
    print("\nГрафики:  uv run --project analysis python analysis/plot_benchmarks.py")


def print_summary(path: str, prompt_types: list[str]) -> None:
    """Сводка по типам промптов — тот же формат, что в llm_benches, плюс термика."""
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    def avg(rs: list[dict], key: str) -> float | None:
        vals = [float(r[key]) for r in rs if r.get(key)]
        return sum(vals) / len(vals) if vals else None

    def mx(rs: list[dict], key: str) -> float | None:
        vals = [float(r[key]) for r in rs if r.get(key)]
        return max(vals) if vals else None

    print("\nСводная статистика:")
    print("-------------------")
    for pt in prompt_types:
        rs = [r for r in rows if r["prompt_type"] == pt]
        if not rs:
            continue
        print(f"\n{pt} ({PROMPT_DESCRIPTIONS[pt]}):")
        for label, val, unit, nd in (
            ("Среднее время до первого токена", avg(rs, "time_to_first_token"), " с", 3),
            ("Средняя скорость генерации", avg(rs, "tokens_per_second"), " ток/с", 2),
            ("Средняя скорость обработки промпта", avg(rs, "prompt_processing_speed"), " ток/с", 2),
            ("Максимальная температура SoC", mx(rs, "temp_c_max"), " °C", 1),
            ("Минимальная частота ARM", min([float(r["arm_mhz_min"]) for r in rs
                                             if r.get("arm_mhz_min")] or [0]) or None, " МГц", 0),
        ):
            if val is not None:
                print(f"  {label}: {val:.{nd}f}{unit}")
        thr = sum(1 for r in rs if r.get("thr_now") == "1")
        if any(r.get("thr_now") for r in rs):
            print(f"  Прогонов с активным троттлингом: {thr}/{len(rs)}")


if __name__ == "__main__":
    main()
