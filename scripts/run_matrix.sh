#!/usr/bin/env bash
# run_matrix.sh — развёртка bench_prompts.py по сетке (модель × число потоков).
#
# Запускается НА Raspberry Pi. Для каждой комбинации поднимает свой llama-server
# (число потоков — параметр запуска сервера, на лету его не поменять), гоняет
# бенчмарк на реальных промптах из prompts/ и гасит сервер.
#
# Аналог sweep.sh, но по «живым» запросам через HTTP, а не по llama-bench:
# sweep.sh меряет синтетический потолок, этот скрипт — то, что видит клиент.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build/bin/llama-server}"
PORT="${PORT:-8080}"

# Метка сборки: попадает в колонку backend и в легенду графиков.
# Так одна и та же модель на сборке без BLAS и с BLIS/OpenBLAS сравнивается
# на одном рисунке:  LLAMA_SERVER=~/llama.cpp/build-blis/bin/llama-server \
#                    BACKEND_LABEL=blis ./scripts/run_matrix.sh
BACKEND_LABEL="${BACKEND_LABEL:-cpu}"
TASKSET_CPUS="${TASKSET_CPUS:-}"   # напр. "0-2": пиннинг сервера на ядра

# ── Конфигурация эксперимента (правьте под себя) ──────────────────────────
MODELS=(
  "$HOME/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
  # "$HOME/models/Qwen2.5-1.5B-Instruct-Q8_0.gguf"
  # "$HOME/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
)
THREADS=(4)               # значения -t: по серверу на каждое
CTX=8192                  # -c: длинные промпты ~2-4k токенов, с запасом
N_PREDICT=128             # сколько токенов генерировать (500 на RPi — это очень долго)
RUNS=5                    # вариаций промпта на тип (1..5)
PROMPT_TYPES=(short medium long)
COOLDOWN=10               # пауза между запросами, секунд
COOL_TO=""                # например 55 — ждать остывания SoC до N °C
EXTRA_SERVER_ARGS=(--metrics)   # напр. (--metrics --mlock) или (--metrics --no-mmap)
# ──────────────────────────────────────────────────────────────────────────

[[ -x "$LLAMA_SERVER" ]] || { echo "Не найден llama-server: $LLAMA_SERVER" >&2; exit 1; }
command -v python3 >/dev/null || { echo "Нужен python3" >&2; exit 1; }

mkdir -p "$ROOT/results"
stamp="$(date +%Y%m%d-%H%M%S)"
log="$ROOT/results/matrix-$stamp.log"
SERVER_PID=""

cleanup() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# Параллелизм отдаём llama.cpp, BLAS оставляем однопоточным: иначе BLAS и
# llama.cpp порождают воркеров на одних и тех же ядрах (oversubscription) и
# tok/s падает. GOMP_SPINCOUNT=0 — чтобы простаивающие OpenMP-потоки не жгли
# такты в busy-wait. На сборке без BLAS переменные просто игнорируются.
export BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 GOMP_SPINCOUNT=0

echo "=== matrix $stamp (backend=$BACKEND_LABEL) ===" | tee "$log"
"$LLAMA_SERVER" --version 2>&1 | tee -a "$log" || true

for model in "${MODELS[@]}"; do
  if [[ ! -f "$model" ]]; then
    echo "SKIP (нет файла): $model" | tee -a "$log"
    continue
  fi
  for t in "${THREADS[@]}"; do
    echo "[$(date +%T)] старт сервера: $(basename "$model") -t $t -c $CTX" | tee -a "$log"

    # taskset пиннит именно процесс: воркеры llama.cpp — обычные pthreads,
    # GOMP_CPU_AFFINITY на них не действует.
    launcher=()
    [[ -n "$TASKSET_CPUS" ]] && launcher=(taskset -c "$TASKSET_CPUS")

    "${launcher[@]}" "$LLAMA_SERVER" -m "$model" -t "$t" -c "$CTX" \
      --host 127.0.0.1 --port "$PORT" "${EXTRA_SERVER_ARGS[@]}" \
      >>"$log" 2>&1 &
    SERVER_PID=$!

    # Ждём готовности: /health отдаёт 200 после полной загрузки модели.
    ready=0
    for _ in $(seq 1 120); do
      if curl -s -f "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ready=1; break; fi
      kill -0 "$SERVER_PID" 2>/dev/null || break
      sleep 1
    done
    if [[ $ready -ne 1 ]]; then
      echo "Сервер не поднялся, см. $log" | tee -a "$log"
      cleanup; SERVER_PID=""
      continue
    fi

    args=(--url "http://127.0.0.1:$PORT"
          --threads "$t" --ctx-size "$CTX" --backend "$BACKEND_LABEL"
          --n-predict "$N_PREDICT" --runs "$RUNS"
          --prompt-types "${PROMPT_TYPES[@]}"
          --cooldown "$COOLDOWN" --telemetry-csv --warmup)
    [[ -n "$COOL_TO" ]] && args+=(--cool-to "$COOL_TO")

    python3 "$ROOT/scripts/bench_prompts.py" "${args[@]}" 2>&1 | tee -a "$log"

    cleanup; SERVER_PID=""
    echo "[$(date +%T)] сервер остановлен, пауза 30 c на остывание" | tee -a "$log"
    sleep 30
  done
done

echo "Готово. Лог: $log" | tee -a "$log"
echo "Графики (на машине с uv):"
echo "  uv run analysis/plot_benchmarks.py"
