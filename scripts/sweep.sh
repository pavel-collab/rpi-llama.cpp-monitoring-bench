#!/usr/bin/env bash
# sweep.sh — развёртка llama-bench по сетке параметров → один объединённый CSV.
#
# Запускается НА самой Raspberry Pi (там, где собран llama.cpp).
# Для каждой комбинации (модель × число потоков) делает отдельный прогон
# llama-bench, чтобы между ними можно было дать паузу на остывание и
# получить точку термоконтроля. Развёртку по -p/-n llama-bench делает сам.
#
# Параллельно рекомендуется запустить непрерывный термолог:
#   rpi_textfile_collector.sh csv thermal.csv 2
# и потом объединить два CSV по времени (колонка test_time в выводе llama-bench).
set -euo pipefail

LLAMA_BENCH="${LLAMA_BENCH:-$HOME/llama.cpp/build/bin/llama-bench}"

# ── Конфигурация эксперимента (правьте под себя) ──────────────────────────
MODELS=(
  "$HOME/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
  # "$HOME/models/Qwen2.5-1.5B-Instruct-Q8_0.gguf"
  # "$HOME/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
)
THREADS=(1 2 3 4)         # значения -t: по одному за прогон (точки термоконтроля)
PROMPT_TOKENS="128,512"   # значения -p (prefill); список — llama-bench развернёт сам
GEN_TOKENS="128"          # значения -n (decode)
REPS=5                    # повторов на конфиг (-r) → среднее и stddev
COOLDOWN=30               # секунд паузы между прогонами (остывание SoC)
OUTDIR="${OUTDIR:-results}"
# ──────────────────────────────────────────────────────────────────────────

[[ -x "$LLAMA_BENCH" ]] || { echo "Не найден llama-bench: $LLAMA_BENCH" >&2; exit 1; }

mkdir -p "$OUTDIR"
stamp="$(date +%Y%m%d-%H%M%S)"
combined="$OUTDIR/sweep-$stamp.csv"
log="$OUTDIR/sweep-$stamp.log"

cur_temp() { vcgencmd measure_temp 2>/dev/null | sed 's/temp=//' || echo "n/a"; }

{
  echo "=== sweep $stamp ==="
  echo "llama-bench: $LLAMA_BENCH"
  "$LLAMA_BENCH" --version 2>&1 || true
  echo "threads=${THREADS[*]} prompt=$PROMPT_TOKENS gen=$GEN_TOKENS reps=$REPS cooldown=${COOLDOWN}s"
} | tee "$log"

first=1
for model in "${MODELS[@]}"; do
  if [[ ! -f "$model" ]]; then
    echo "SKIP (нет файла): $model" | tee -a "$log"
    continue
  fi
  for t in "${THREADS[@]}"; do
    echo "[$(date +%T)] model=$(basename "$model") t=$t temp_before=$(cur_temp)" | tee -a "$log"

    tmp="$(mktemp)"
    "$LLAMA_BENCH" -m "$model" -t "$t" -p "$PROMPT_TOKENS" -n "$GEN_TOKENS" \
                   -r "$REPS" -o csv > "$tmp" 2>>"$log"

    if [[ $first -eq 1 ]]; then
      cat "$tmp" >> "$combined"      # включая заголовок
      first=0
    else
      tail -n +2 "$tmp" >> "$combined"   # без повторного заголовка
    fi
    rm -f "$tmp"

    echo "[$(date +%T)] temp_after=$(cur_temp) → cooldown ${COOLDOWN}s" | tee -a "$log"
    sleep "$COOLDOWN"
  done
done

echo "Готово. Результаты: $combined" | tee -a "$log"
