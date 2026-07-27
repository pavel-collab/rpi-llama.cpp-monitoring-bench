#!/usr/bin/env bash
# rpi_textfile_collector.sh — снимает RPi-метрики через vcgencmd.
#
# Два режима вывода:
#   prom <dir>  [interval]  — пишет <dir>/rpi_metrics.prom в формате Prometheus
#                             textfile collector (атомарной заменой файла).
#   csv  <file> [interval]  — добавляет timestamp-строки в CSV для офлайн-анализа.
#
# interval — секунды между замерами; 0 или не задан → один замер и выход.
#
# Примеры:
#   # для node_exporter (демоном через systemd), замер каждые 5 c:
#   rpi_textfile_collector.sh prom /var/lib/node_exporter/textfile_collector 5
#   # лог в CSV во время бенчмарка, каждые 2 c:
#   rpi_textfile_collector.sh csv thermal.csv 2
set -euo pipefail

VCGENCMD="${VCGENCMD:-vcgencmd}"

# Заполняет глобальные переменные одним снимком vcgencmd.
read_metrics() {
  local t f thr v n
  t=$("$VCGENCMD" measure_temp)        # temp=54.0'C
  f=$("$VCGENCMD" measure_clock arm)   # frequency(48)=1500398464
  thr=$("$VCGENCMD" get_throttled)     # throttled=0x0
  v=$("$VCGENCMD" measure_volts core)  # volt=0.8625V

  TEMP_C=${t#temp=};  TEMP_C=${TEMP_C%\'C}
  ARM_HZ=${f#*=}
  THR_HEX=${thr#throttled=}
  CORE_V=${v#volt=};  CORE_V=${CORE_V%V}

  n=$(( THR_HEX ))
  THR_INT=$n
  # Текущее состояние (биты 0..3) и «случалось за сессию» (биты 16..19).
  UV_NOW=$(((n>>0)&1));   CAP_NOW=$(((n>>1)&1));   THR_NOW=$(((n>>2)&1));   SOFT_NOW=$(((n>>3)&1))
  UV_OCC=$(((n>>16)&1));  CAP_OCC=$(((n>>17)&1));  THR_OCC=$(((n>>18)&1));  SOFT_OCC=$(((n>>19)&1))
}

emit_prom() {
  local dir="$1" out tmp
  out="$dir/rpi_metrics.prom"
  tmp="$(mktemp "${out}.XXXXXX")"   # тот же каталог → mv атомарен
  {
    echo "# HELP rpi_temp_celsius SoC temperature in Celsius."
    echo "# TYPE rpi_temp_celsius gauge"
    echo "rpi_temp_celsius ${TEMP_C}"
    echo "# HELP rpi_arm_freq_hertz Current ARM core clock in Hz."
    echo "# TYPE rpi_arm_freq_hertz gauge"
    echo "rpi_arm_freq_hertz ${ARM_HZ}"
    echo "# HELP rpi_core_volts Core voltage in volts."
    echo "# TYPE rpi_core_volts gauge"
    echo "rpi_core_volts ${CORE_V}"
    echo "# HELP rpi_throttled_state Raw throttled bitmask as integer."
    echo "# TYPE rpi_throttled_state gauge"
    echo "rpi_throttled_state ${THR_INT}"
    echo "# HELP rpi_throttled_flag Decoded throttle flags (1=active)."
    echo "# TYPE rpi_throttled_flag gauge"
    echo "rpi_throttled_flag{flag=\"under_voltage\",window=\"now\"} ${UV_NOW}"
    echo "rpi_throttled_flag{flag=\"freq_capped\",window=\"now\"} ${CAP_NOW}"
    echo "rpi_throttled_flag{flag=\"throttled\",window=\"now\"} ${THR_NOW}"
    echo "rpi_throttled_flag{flag=\"soft_temp_limit\",window=\"now\"} ${SOFT_NOW}"
    echo "rpi_throttled_flag{flag=\"under_voltage\",window=\"occurred\"} ${UV_OCC}"
    echo "rpi_throttled_flag{flag=\"freq_capped\",window=\"occurred\"} ${CAP_OCC}"
    echo "rpi_throttled_flag{flag=\"throttled\",window=\"occurred\"} ${THR_OCC}"
    echo "rpi_throttled_flag{flag=\"soft_temp_limit\",window=\"occurred\"} ${SOFT_OCC}"
  } > "$tmp"
  chmod 0644 "$tmp"   # mktemp создаёт 0600 → node_exporter (другой пользователь) не прочитает
  mv -f "$tmp" "$out"
}

emit_csv() {
  local file="$1"
  if [[ ! -f "$file" ]]; then
    echo "timestamp,temp_c,arm_hz,core_v,throttled_hex,throttled_int,uv_now,cap_now,thr_now,soft_now,uv_occ,cap_occ,thr_occ,soft_occ" >> "$file"
  fi
  echo "$(date -Iseconds),${TEMP_C},${ARM_HZ},${CORE_V},${THR_HEX},${THR_INT},${UV_NOW},${CAP_NOW},${THR_NOW},${SOFT_NOW},${UV_OCC},${CAP_OCC},${THR_OCC},${SOFT_OCC}" >> "$file"
}

mode="${1:-}"; out="${2:-}"; interval="${3:-0}"
case "$mode" in
  prom) [[ -n "$out" ]] || { echo "usage: $0 prom <dir> [interval]" >&2; exit 1; }; mkdir -p "$out" ;;
  csv)  [[ -n "$out" ]] || { echo "usage: $0 csv <file> [interval]" >&2; exit 1; } ;;
  *)    echo "usage: $0 {prom <dir>|csv <file>} [interval_seconds]" >&2; exit 1 ;;
esac

run_once() {
  read_metrics
  if [[ "$mode" == prom ]]; then emit_prom "$out"; else emit_csv "$out"; fi
}

if [[ "${interval:-0}" -gt 0 ]]; then
  while true; do run_once; sleep "$interval"; done
else
  run_once
fi
