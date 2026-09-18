# llama.cpp on Raspberry Pi 4 — benchmark & monitoring

Мини-исследование производительности inference llama.cpp на Raspberry Pi 4.
Два независимых сценария работы:

| Сценарий | Про что | Что запускается | Куда смотреть |
|----------|---------|-----------------|---------------|
| **A. Бенчмарк** | контролируемый замер latency / TPS на наборе реальных промптов, с телеметрией SoC в каждой точке | `scripts/bench_prompts.py` → CSV → `analysis/plot_benchmarks.py` → PNG | `results/`, `plots/` |
| **B. Мониторинг** | наблюдение за живым сервером в реальном времени: утилизация, температура, троттлинг, метрики llama.cpp | `node_exporter` + textfile collector на Pi, Prometheus + Grafana на другой машине | Grafana `:3000` |

Сценарии не зависят друг от друга: бенчмарк даёт воспроизводимые числа для
сравнения конфигураций, мониторинг — картину происходящего во времени. Их можно
запускать вместе (тогда графики Grafana покроют период прогона), но мониторинг
лучше держать на отдельной машине, чтобы он не искажал измеряемую утилизацию.

```
┌─────────────── Raspberry Pi 4 ───────────────┐     ┌──── Мониторящая машина ────┐
│  llama-server --metrics      → :8080/metrics  │     │   Prometheus  (:9090)      │
│  node_exporter               → :9100/metrics  │◀────│   Grafana     (:3000)      │
│  rpi_textfile_collector.sh   → rpi_metrics.prom│ scrape  docker compose up -d    │
│  bench_prompts.py / sweep.sh → results/*.csv  │────▶│   plot_benchmarks.py       │
└────────────────────────────────────────────────┘     └────────────────────────────┘
```

---

# Quick start

Python-часть управляется [uv](https://docs.astral.sh/uv/) — отдельно создавать
venv и ставить пакеты не нужно, `uv run` делает это сам по `pyproject.toml` и
`uv.lock`:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # если uv ещё нет

uv run scripts/bench_prompts.py --help            # бенчмарк (на Pi, stdlib-only)
uv run analysis/plot_benchmarks.py                # графики (на Mac): results/ → plots/
uv sync                                           # опционально: поднять .venv заранее
```

## Часть 1. Сборка llama.cpp на Raspberry Pi

Нужна 64-битная ОС: `uname -m` должен вернуть `aarch64`. На 32-битной (`armv7l`)
производительность заметно хуже и часть оптимизаций недоступна.

```bash
sudo apt update && sudo apt install -y \
    build-essential cmake git ccache libcurl4-openssl-dev python3

cd ~ && git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
cmake --build build --config Release -j4      # при OOM уменьшить: -j2 / -j1
```

- `libcurl4-openssl-dev` нужен, чтобы работал флаг `-hf` (загрузка модели прямо
  с Hugging Face); без него CMake требует `-DLLAMA_CURL=OFF`.
- `GGML_NATIVE=ON` компилирует с `-march=native` — NEON/dotprod Cortex-A72
  подхватываются сами, ручные arch-флаги не нужны.
- Сборка занимает ~5–15 минут, бинарники — в `~/llama.cpp/build/bin/`
  (`llama-server`, `llama-cli`, `llama-bench`).

Модель (для RPi 4 — 0.5B–1.5B в Q4_K_M, крупнее не влезет в RAM):

```bash
mkdir -p ~/models && cd ~/models
wget https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf
```

Проверка:

```bash
~/llama.cpp/build/bin/llama-cli -m ~/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf \
    -p "Привет!" -n 32 -t 4 -c 2048 --no-warmup
```

## Часть 2. Сборка с BLAS (второй объект тестирования)

Оптимизированная BLAS-библиотека — отдельная сборка рядом с базовой, чтобы
сравнивать их на одних и тех же промптах. **Собирайте в отдельный каталог
`build-blas` / `build-blis`, базовую сборку не перезаписывайте.**

### Вариант А — OpenBLAS (проще, из пакетов)

```bash
sudo apt install -y libopenblas-dev

cd ~/llama.cpp
cmake -B build-openblas -DCMAKE_BUILD_TYPE=Release \
      -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS \
      -DGGML_NATIVE=ON -DGGML_LTO=ON
cmake --build build-openblas --config Release -j4
```

### Вариант Б — BLIS (обычно быстрее, собирается из исходников)

```bash
cd ~ && git clone https://github.com/flame/blis && cd blis
# для RPi 4 это Cortex-A72; на RPi 5 — cortex-a76
CFLAGS="-O3 -mcpu=cortex-a72" ./configure --enable-cblas -t openmp,pthreads auto
make -j4 && sudo make install && sudo ldconfig

cd ~/llama.cpp
cmake -B build-blis -DCMAKE_BUILD_TYPE=Release \
      -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=FLAME \
      -DGGML_NATIVE=ON -DGGML_LTO=ON
cmake --build build-blis --config Release -j4
```

`GGML_BLAS_VENDOR=FLAME` — это и есть BLIS (FLAME — группа-автор библиотеки),
имя неочевидное. `GGML_LTO=ON` — link-time optimization.

### Проверка, что BLAS действительно подхватился

```bash
~/llama.cpp/build-blis/bin/llama-server --version 2>&1 | head -20
# в логе загрузки модели должна появиться строка вида: BLAS = 1
```

### Правила запуска BLAS-сборки — иначе станет медленнее

BLAS и llama.cpp порождают воркеров независимо: на 4 ядрах это
oversubscription, и tok/s падает. Параллелизм отдаём llama.cpp, BLAS оставляем
однопоточным:

```bash
export BLIS_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export GOMP_SPINCOUNT=0          # иначе простаивающие OpenMP-потоки жгут такты
taskset -c 0-2 ~/llama.cpp/build-blis/bin/llama-server \
    -m ~/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf \
    -t 3 -c 8192 --host 0.0.0.0 --port 8080 --metrics --mlock
```

- `--threads` = ядер − 1: одно ядро остаётся системе и сети, отзывчивость выше.
- Пиннинг делается через `taskset -c` на уровне процесса. `GOMP_CPU_AFFINITY`
  здесь бесполезен: воркеры llama.cpp — обычные pthreads, они его игнорируют.
- `--mlock` пиннит страницы модели в RAM.

Опционально — подготовка хоста под постоянный сервер:

```bash
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
sudo swapoff -a          # размен: вместо деградации при нехватке памяти — OOM-kill
echo madvise | sudo tee /sys/kernel/mm/transparent_hugepage/enabled  # если файл есть
```

### Чего ждать от BLAS в замерах

**BLAS ускоряет prefill, а не decode.** BLAS-бэкенд ggml включается на матмулах
с большим числом токенов в батче, то есть на обработке промпта; генерация идёт
через собственные ядра ggml, где BLAS не участвует. Практические следствия для
этого стенда:

- смотреть надо на `prompt_processing_speed` и `time_to_first_token`, а не на
  `tokens_per_second` — по одной усреднённой цифре tok/s легко померить шум;
- эффект максимален на `long`-промптах (2000–4000 токенов) и почти незаметен
  на `short`;
- `decode` между сборками должен совпасть в пределах разброса — если он «вырос»,
  скорее всего изменилось что-то ещё (потоки, температура старта).

Прогоняйте обе сборки с метками `--backend cpu` и `--backend blis` — графики
разложат их по отдельным сериям автоматически (см. Часть 4).

### Что получилось на самом деле (замер 2026-08-24)

Зеркальная развёртка `-t 1..4` на трёх моделях, 24 пары cpu/blis
(`results-blis-threads/` против волны 01.08 в `results/`):

| | `-t 1` | `-t 2` | `-t 3` | `-t 4` |
|---|---|---|---|---|
| prefill, `medium` (~330 токенов) | **+72%** | **+58%** | **+31%** | −6% |
| prefill, `short` (~50 токенов) | +6% | −8% | −22% | −**35%** |
| decode (любой промпт) | ±1% | ±1% | ±1% | ±1% |

Ожидание «decode не меняется» подтвердилось полностью: по всем 24 парам разброс
не выходит за ±3%, то есть за шум. А вот на prefill картина оказалась сложнее
ожидаемой: **выигрыш BLIS исчезает и переходит в проигрыш, когда llama.cpp сам
занимает все четыре ядра**. BLIS распараллеливает матмул внутри себя, и при
`-t 4` ему не остаётся ядер — остаются только накладные расходы на упаковку
матриц. На `short` та же упаковка не окупается уже с `-t 2`: матрицы слишком
малы. Практический вывод для этого стенда: BLIS имеет смысл при `-t ≤ 3` и
промптах от сотен токенов, а на конфигурации «4 потока + короткие запросы»
базовая сборка быстрее.

## Часть 3. Прогон бенчмарка

Промпты лежат в `prompts/`: 15 файлов — `short_1..5` (~50 токенов),
`medium_1..5` (~500–1000), `long_1..5` (~2000–4000). Внутри типа все пять
вариаций разные — так исключается кеширование промпта между прогонами.

**Шаг 1.** Поднять сервер (`--metrics` нужен, чтобы в CSV попал KV-cache):

```bash
~/llama.cpp/build/bin/llama-server -m ~/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf \
    -t 4 -c 8192 --host 0.0.0.0 --port 8080 --metrics
```

**Шаг 2.** В другом терминале — бенчмарк. Нужен только stdlib `python3`,
ни pip-пакетов, ни `jq`:

```bash
./scripts/bench_prompts.py --telemetry-csv --warmup --backend cpu
# то же через uv (шапка скрипта объявляет пустой список зависимостей,
# поэтому на Pi не тянется pandas/matplotlib):
uv run scripts/bench_prompts.py --telemetry-csv --warmup --backend cpu
```

Полезные ключи:

```bash
./scripts/bench_prompts.py --url http://192.168.0.120:8080   # гонять с Mac по сети
./scripts/bench_prompts.py --prompt-types short medium       # без длинных (они долгие)
./scripts/bench_prompts.py --n-predict 256 --runs 3
./scripts/bench_prompts.py --cool-to 55 --cooldown 15        # честный sustained-режим
./scripts/bench_prompts.py --threads 3 --backend blis        # пометить конфигурацию
```

Результат — `results/benchmark_results_<device>_<model>_<timestamp>.csv`
(плюс `..._telemetry.csv` с посемпльной телеметрией при `--telemetry-csv`).

**Шаг 3 (опционально).** Развёртка по сетке — на каждую точку поднимается свой
сервер, потому что число потоков задаётся только при старте:

```bash
# дефолты в шапке скрипта, любой параметр переопределяется из окружения
./scripts/run_matrix.sh

# та же сетка на BLAS-сборке — в CSV попадёт backend=blis
LLAMA_SERVER=~/llama.cpp/build-blis/bin/llama-server \
BACKEND_LABEL=blis TASKSET_CPUS=0-2 ./scripts/run_matrix.sh

# одна конфигурация с другими флагами сервера, в отдельный каталог
MODELS="$HOME/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf" THREADS=3 \
PROMPT_TYPES="short medium" EXTRA_SERVER_ARGS="--metrics --mlock" \
OUTDIR=results-e6 RUN_TAG=e6-mlock ./scripts/run_matrix.sh
```

Списки (`MODELS`, `THREADS`, `PROMPT_TYPES`, `EXTRA_SERVER_ARGS`) задаются одной
строкой через пробел; скаляры — `CTX`, `N_PREDICT`, `RUNS`, `COOLDOWN`,
`COOL_TO`, `OUTDIR`, `RUN_TAG`, `POST_RUN_SLEEP`. Правка шапки нужна только для
смены дефолтов: серия из нескольких конфигураций подряд гоняется через
окружение, не трогая файл (так устроен `run_series.sh`).

`RUN_TAG` попадает в имя CSV — в одном каталоге лежат прогоны одной модели с
разными флагами сервера, и по имени файла их иначе не различить. `OUTDIR`
раскладывает эксперименты по каталогам: графики строятся по каталогу целиком.

`run_matrix.sh` сам выставляет `*_NUM_THREADS=1` и `GOMP_SPINCOUNT=0`, так что
BLAS-сборка не уходит во вложенный параллелизм. В начале лога он печатает, с
какой BLAS-библиотекой слинкован бинарь: метка `BACKEND_LABEL` задаётся руками
и может врать, `ldd` — нет.

**Шаг 4 (опционально).** Синтетический потолок через `llama-bench` — то же
железо «в вакууме», без HTTP и без чат-шаблона:

```bash
./scripts/sweep.sh
# конфигурация — тоже из окружения:
MODELS="$HOME/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf" THREADS="1 2 3 4" \
OUTDIR=results-sweep ./scripts/sweep.sh
# параллельно, в другом терминале — непрерывный термолог:
./scripts/rpi_textfile_collector.sh csv results/thermal.csv 2
```

`sweep.sh` кладёт результат в `results/sweep-*.csv` (`avg_ts` / `stddev_ts` —
tok/s со стандартным отклонением). Числа `llama-bench` и `bench_prompts.py`
несопоставимы напрямую: у сервера другой профиль нагрузки. `sweep.sh` — верхняя
граница, `bench_prompts.py` — то, что доходит до клиента.

## Часть 4. Графики

Строятся на любой машине с Python-пакетами (обычно на Mac — скопируйте туда
`results/`). Окружение поднимает uv, вручную ставить ничего не нужно:

```bash
uv run analysis/plot_benchmarks.py                      # results/ → plots/
```

Первый запуск сам создаст `.venv` и поставит pandas/matplotlib/numpy по
`pyproject.toml` + `uv.lock`. Если uv не установлен:
`curl -LsSf https://astral.sh/uv/install.sh | sh`.

| Файл в `plots/` | Что показывает |
|-----------------|----------------|
| `summary_comparison.png` | 4 базовых параметра (decode tok/s, TTFT, время генерации, prefill tok/s) по типам промптов, среднее с усами stddev |
| `scaling_by_prompt_length.png` | те же параметры как функция длины промпта в токенах — деградация с ростом контекста |
| `thermal_throttling.png` | максимальная температура SoC, минимальная частота ARM, tok/s против температуры, доля прогонов с throttle-флагами |
| `threads_scaling.png` | prefill и decode отдельно по числу потоков (строится, если в данных >1 значения `-t`) |
| `thermal_timeline.png` | температура и частота внутри прогонов по `*_telemetry.csv` |

Ключи: `--filter-device RPi4B-4GB`, `--filter-model qwen`, `--results DIR --out DIR`.

Серии в легенде собираются автоматически из `модель · устройство · бэкенд ·
вариант · контекст · потоки` — компонент добавляется, только если различается
внутри набора данных. Поэтому для сравнения «cpu vs blis» достаточно сложить оба
CSV в один каталог. **Вариант** берётся из имени файла (`benchmark_results_<вариант>_…`):
именно он разводит `e6-mlock` и `e6-nommap`, которые в остальном совпадают по
модели, бэкенду и потокам. В прогонах до 2026-08-01 колонка `threads` не
писалась — такие строки получают в легенде метку `-t не записан`, чтобы не
смешиваться с остальными молча.

`llama-bench` пишет свой формат (`n_prompt`/`n_gen`/`avg_ts`), который
`plot_benchmarks.py` пропускает. Для него отдельный скрипт:

```bash
uv run analysis/plot_sweep.py                           # results-sweep/ → plots/sweep/
```

Каталоги графиков, собранные по итогам серии 2026-08-24:

| Каталог | Данные | Что отвечает |
|---------|--------|--------------|
| `plots/` | `results/`, волна 27–28.07 | 7 моделей: размер и квантование против скорости |
| `plots/threads-cpu/` | `results/`, волна 01.08 | развёртка `-t 1..4` на базовой сборке |
| `plots/threads-cpu-vs-blis/` | + `results-blis-threads/` | cpu против blis на одной сетке потоков |
| `plots/blis-models/` | `results-blis/` | волна BLIS 31.07–01.08 по моделям (без `-t`) |
| `plots/e5/` | `results-e5/` | sustained против peak |
| `plots/e6/`, `plots/e6-vs-base/` | `results-e6/` (+ база из E5) | `--mlock`, `--no-mmap`, `-c` |
| `plots/e8/`, `plots/e8-vs-plain/` | `results-e8/` (+ BLIS без маски) | `taskset -c 0-2` |
| `plots/sweep/` | `results-sweep/` | синтетический потолок `llama-bench` |

Каталоги для сравнений собираются симлинками на нужные CSV — скрипт читает один
каталог за раз и различает конфигурации по колонкам, а не по путям.

## Часть 5. Мониторинг: Prometheus + Grafana

Независимый от бенчмарка сценарий — наблюдение за живым сервером.

**Шаг 1. На Pi** — node_exporter + RPi-коллектор метрик:

```bash
# node_exporter (arm64) — см. шапку monitoring/node_exporter.service
sudo cp scripts/rpi_textfile_collector.sh /usr/local/bin/
sudo chmod +x /usr/local/bin/rpi_textfile_collector.sh
sudo cp monitoring/node_exporter.service monitoring/rpi-metrics.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now node_exporter rpi-metrics

# проверка
curl -s localhost:9100/metrics | grep rpi_temp_celsius
```

**Шаг 2. На Pi** — llama-server с `--metrics` (без флага эндпоинт `/metrics`
не поднимается):

```bash
~/llama.cpp/build/bin/llama-server -m ~/models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf \
    -t 4 -c 2048 --host 0.0.0.0 --port 8080 --metrics
```

**Шаг 3. На мониторящей машине** — Prometheus + Grafana:

```bash
# впишите IP вашей Pi вместо PI_IP в monitoring/prometheus.yml
cd monitoring
docker compose up -d
```

- Grafana: `http://localhost:3000` (admin / admin), дашборд
  «llama.cpp on Raspberry Pi 4» подключается автоматически.
- Prometheus: `http://localhost:9090`, статус источников — Status → Targets.
- Если targets красные: `localhost` внутри контейнера — это сам контейнер;
  адрес Pi должен быть её IP в сети, не `127.0.0.1`.

---

# Справочник

## Метрики, которые собираем

| Слой | Источник | Метрики |
|------|----------|---------|
| Инференс (взгляд клиента) | `bench_prompts.py` → `llama-server` | TTFT, decode tok/s, prefill tok/s, generation_time, счётчики токенов |
| Инференс (взгляд сервера) | `timings` в ответе + `/metrics` | prompt_ms, predicted_ms, prompt/predicted per second, KV-cache |
| Инференс (синтетика) | `llama-bench` через `sweep.sh` | avg_ts / stddev_ts по сетке `-p`/`-n` |
| Хост | `node_exporter` | CPU per-core, RAM, swap, disk, net |
| RPi | `vcgencmd` → textfile collector и телеметрия в CSV | температура, частота ARM, throttle-флаги, напряжение |

Отличие от «просто llama-bench»: телеметрия SoC снимается **во время каждого
запроса** и ложится в те же строки CSV — видно, при какой температуре и частоте
получена каждая точка tok/s.

## Колонки CSV `bench_prompts.py`

Совместимые с llm_benches (первые 11): `device, model, prompt_type, run,
prompt_tokens, completion_tokens, total_tokens, tokens_per_second,
time_to_first_token, generation_time, prompt_processing_speed`. Благодаря этому
CSV, снятые на Mac/LM Studio, можно класть в тот же `results/` и сравнивать
железо на одних промптах.

Расширения этого проекта: `timestamp, run_id, prompt_file, total_time, threads,
ctx_size, n_predict, temperature, backend, server_prompt_ms,
server_prompt_per_second, server_predicted_ms, server_predicted_per_second,
kv_cache_usage_ratio, temp_c_{before,mean,max,after},
arm_mhz_{before,mean,min,after}, core_v, throttled_hex, thr_now, thr_occ,
uv_now, uv_occ, cap_now, soft_now, telemetry_samples`.

Как считаются метрики:

- `time_to_first_token` — wall-clock до первого токена стрима (включает сеть и
  ожидание в очереди — то, что чувствует клиент), а не только `prompt_ms`
  сервера; серверный prefill лежит рядом в `server_prompt_ms`.
- `generation_time` — от первого токена до последнего (чистый decode).
- `tokens_per_second` = `completion_tokens / generation_time`.
- `prompt_processing_speed` = `prompt_tokens / time_to_first_token`.
- В запросе стоит `cache_prompt: false` — иначе повторный прогон считал бы
  prefill из кеша.

## Дизайн эксперимента — важное

- **Тепло — это переменная.** Различайте *peak* (холодный старт) и *sustained*
  (установившийся троттлинг). Для serving честнее sustained: гоняйте нагрузку
  минутами и смотрите, где частота ARM падает с 1.5 ГГц. Ключ `--cool-to`
  выравнивает стартовую температуру между прогонами.
- **Повторы.** `--runs 5`, фиксируйте наличие радиатора/вентилятора и ambient.
- **Один параметр за раз**, остальные зафиксированы.
- **PP ≠ TG.** Prefill (compute-bound) растёт с числом ядер и ускоряется BLAS;
  decode (memory-bound) упирается в пропускную способность LPDDR4 — это потолок
  RPi, и BLAS его не двигает.
- **Время прогона.** На RPi 4 decode — единицы токенов/с. Полная матрица
  `3 типа × 5 вариаций × n_predict=128` — десятки минут на конфигурацию;
  длинные промпты дороги ещё и на prefill. Начинайте с
  `--prompt-types short medium`.

## Параметры для развёртки

Сборка (`cpu` / `openblas` / `blis`), `-t` (потоки), квантование
(Q3/Q4_K_M/Q5/Q8), размер модели, `-c` (контекст), `-b`/`-ub` (batch), длина
prompt/gen, `-np` (слоты), `--mlock`/`--no-mmap`, пиннинг `taskset`.

## Структура репозитория

```
pyproject.toml                      uv-проект: зависимости для графиков (pandas, matplotlib, numpy)
uv.lock                             зафиксированные версии (коммитится)
prompts/                            15 промптов: short/medium/long × 5 вариаций
scripts/bench_prompts.py            бенчмарк на промптах + телеметрия SoC (stdlib-only)
scripts/run_matrix.sh               развёртка модель × потоки с перезапуском сервера
scripts/sweep.sh                    развёртка llama-bench (синтетический потолок)
scripts/rpi_textfile_collector.sh   vcgencmd → Prometheus textfile / CSV
analysis/plot_benchmarks.py         графики по results/*.csv (формат bench_prompts / llm_benches)
analysis/plot_sweep.py              графики по results-sweep/*.csv (формат llama-bench)
monitoring/                         Prometheus + Grafana + systemd-юниты
results/, plots/                    выход (в git не попадают)
```

## Дальше (не реализовано)

- Нагрузочный скрипт для `llama-server`: перцентили TTFT/TPOT под
  конкурентностью (`-np > 1`) через k6 / vLLM `benchmark_serving.py`.
- Join `sweep-*.csv` ⨝ `thermal.csv` по времени — сейчас телеметрия привязана к
  прогонам только в `bench_prompts.py`.

---

# Чек-лист экспериментов

План на два прохода: сначала вся сетка на базовой сборке (`backend=cpu`), затем
та же сетка на BLIS (`backend=blis`). Сравнение двух проходов — и есть ответ на
вопрос «что даёт BLAS».

## Модели-кандидаты для RPi 4

Все — GGUF, CPU-only. Числа ниже — **ориентир порядка величины** для Pi 4
(Cortex-A72 @1.5 ГГц, LPDDR4), 4 потока, Q4_K_M, с радиатором; ваши значения и
есть предмет измерения.

| Модель | Квант | Файл | Нужно RAM | decode, tok/s | prefill, tok/s | Зачем в наборе |
|--------|-------|------|-----------|---------------|----------------|----------------|
| Qwen2.5-0.5B-Instruct | Q4_K_M | ~0.4 ГБ | 1 ГБ | 10–15 | 40–70 | нижняя граница: показывает потолок, не упираясь в память |
| Llama-3.2-1B-Instruct | Q4_K_M | ~0.8 ГБ | 1.5 ГБ | 5–7 | 20–35 | рабочая лошадка на 4 ГБ |
| Qwen2.5-1.5B-Instruct | Q4_K_M | ~1.0 ГБ | 2 ГБ | 3–5 | 15–25 | базовая модель стенда |
| Qwen2.5-1.5B-Instruct | Q8_0 | ~1.6 ГБ | 2.5 ГБ | 2–3 | 12–20 | контроль: эффект квантования при той же архитектуре |
| Qwen2.5-3B-Instruct | Q4_K_M | ~1.9 ГБ | 3 ГБ | 1.5–2.5 | 8–15 | верхняя граница для 4 ГБ (тесно) |
| Llama-3.2-3B-Instruct | Q4_K_M | ~2.0 ГБ | 3.5 ГБ | 1.5–2.5 | 8–15 | альтернативная архитектура того же класса |
| Phi-3-mini-4k-instruct | Q4_K_M | ~2.4 ГБ | 4 ГБ | 1–2 | 6–12 | только для Pi 4 8 ГБ |

Минимальный осмысленный набор — три модели: **0.5B, 1.5B Q4_K_M, 1.5B Q8_0**.
Первые две дают ось «размер модели», вторая и третья — ось «квантование» при
неизменной архитектуре. Остальные добавляйте, если есть время и RAM.

На 4 ГБ RAM держите `-c 8192` только для моделей до 1.5B: KV-cache тоже занимает
память, а `long`-промпты требуют контекста хотя бы 4096.

## Порядок экспериментов

Каждый следующий эксперимент фиксирует победителя предыдущего — так число
прогонов растёт линейно, а не комбинаторно.

| # | Что варьируем | Что фиксируем | Команда | Что смотреть |
|---|---------------|---------------|---------|--------------|
| **E0** | ничего (пилот) | 1.5B Q4_K_M, `-t 4`, `short medium` | `./scripts/bench_prompts.py --prompt-types short medium --runs 2 --warmup` | что пайплайн работает и сколько реально идёт один прогон |
| **E1** | потоки `-t 1,2,3,4` | 1.5B Q4_K_M, `-c 8192` | `run_matrix.sh` с `THREADS=(1 2 3 4)` | `threads_scaling.png`: расхождение кривых prefill и decode |
| **E2** | модели (3–5 шт.) | `-t` = победитель E1 | `run_matrix.sh` с `MODELS=(...)` | `summary_comparison.png`: decode против размера файла модели |
| **E3** | квантование Q4_K_M / Q8_0 (та же 1.5B) | `-t` из E1 | тот же скрипт, две модели | во сколько раз decode отличается — сравнить с отношением размеров |
| **E4** | длина промпта | лучшая пара из E2 | добавить `long` в `PROMPT_TYPES` | `scaling_by_prompt_length.png`: где prefill становится дороже decode |
| **E5** | термика: с `--cool-to 50` и без | конфигурация из E4 | два прогона, различать по времени/каталогу | `thermal_throttling.png`: peak против sustained |
| **E6** | `--mlock` / `--no-mmap`, `-c 2048` против `8192` | конфигурация из E4 | правка `EXTRA_SERVER_ARGS` в `run_matrix.sh` | влияние на TTFT первого запроса и на RAM |
| **E7** | **повтор E1–E4 на BLIS** | всё остальное как в первом проходе | `LLAMA_SERVER=~/llama.cpp/build-blis/bin/llama-server BACKEND_LABEL=blis ./scripts/run_matrix.sh` | серии `cpu` против `blis` на одних рисунках |
| **E8** | BLIS: `taskset` и число потоков | лучшая модель | `TASKSET_CPUS=0-2` + `THREADS=(3 4)` | не съедает ли вложенный параллелизм выигрыш |

Между E1 и E2 полезно один раз прогнать `./scripts/sweep.sh` на той же модели —
получите синтетический потолок `llama-bench` и увидите, сколько от него доходит
до HTTP-клиента.

## Ожидаемые результаты

**E1, потоки.** Prefill растёт почти линейно от 1 к 3 потокам (compute-bound),
на 4 — плато или небольшая просадка: последнее ядро отбирают система, сеть и
сам бенчмарк. Decode прибавляет заметно только на 1→2, дальше упирается в
пропускную способность LPDDR4 (memory-bound) — кривая почти плоская. Именно это
расхождение двух панелей `threads_scaling.png` и есть главный результат
эксперимента. Ожидаемый оптимум — `-t 3` или `-t 4`.

**E2, модели.** Decode должен идти примерно обратно пропорционально размеру
файла весов: 0.5B ≈ в 3 раза быстрее 1.5B при близком отношении размеров. Если
пропорция сильно нарушена — ищите причину в памяти (swap, отсутствие `--mlock`)
или в троттлинге.

**E3, квантование.** Q4_K_M против Q8_0 на одной архитектуре: decode быстрее
примерно в 1.5–1.8 раза (отношение размеров весов), prefill — заметно меньше,
он не так жёстко упирается в память. Это хорошая проверка на вменяемость
методики: если Q8_0 «быстрее» — что-то не так с прогоном.

**E4, длина промпта.** На `short` время ответа определяется decode. На `long`
(2000–4000 токенов) при prefill ~15 tok/s TTFT уходит в **2–4 минуты** — на Pi 4
обработка промпта становится доминирующей стоимостью запроса. Это же делает
`long` самой дорогой частью прогона по времени.

**E5, термика.** Без активного охлаждения Pi 4 под непрерывной нагрузкой за
20–40 минут доходит до 80–85 °C, поднимается `thr_now`, частота ARM падает с
1500 МГц, decode проседает на 15–30%. С радиатором и вентилятором температура
держится в 60–70 °C и троттлинга нет. Прогон с `--cool-to 50` даёт *peak*-числа,
прогон подряд без пауз — *sustained*; для serving честнее второе.

**E6, флаги памяти.** `--mlock` в основном убирает разброс TTFT первого запроса
после простоя; на установившейся нагрузке эффект в пределах шума. Рост `-c` сам
по себе скорость не меняет, но занимает RAM под KV-cache — на 4 ГБ это ограничение
для моделей от 3B.

**E7, BLIS против базовой сборки.** Ожидание: **prefill вырастет, decode — нет.**
Порядок выигрыша на prefill — десятки процентов, максимум на `long`-промптах,
почти ноль на `short`. `tokens_per_second` должен совпасть с базовой сборкой в
пределах разброса; если он «улучшился» — сравниваются разные условия (потоки,
стартовая температура), а не сборки. Отрицательный результат тоже результат:
на Cortex-A72 выигрыш может оказаться скромнее, чем в публикациях по Pi 5.

**E8, потоки под BLIS.** Конфигурация «BLAS однопоточный + `--threads` = ядер−1»
должна обойти вариант, где обе стороны берут по 4 потока. Если BLIS-сборка
медленнее базовой — первым делом проверьте, что `*_NUM_THREADS=1` действительно
экспортированы: вложенный параллелизм съедает весь выигрыш и уводит в минус.

## Сколько это займёт

Оценка для 1.5B Q4_K_M, `--runs 5`, `--n-predict 128`:

| Набор промптов | Время одной конфигурации |
|----------------|--------------------------|
| `short` | ~4 мин |
| `short medium` | ~10 мин |
| `short medium long` | ~30–40 мин (доминирует prefill длинных) |

Отсюда: E1 (4 значения `-t`, `short medium`) — около 40 минут; полная сетка
E2 на пяти моделях с `long` — 3+ часа; оба прохода (cpu + blis) целиком — почти
сутки непрерывной работы Pi. Практичный план: E1–E3 гонять на `short medium`,
`long` включать только в E4 и E7 для одной-двух лучших конфигураций.

Запускайте длинные прогоны под `tmux`/`nohup` — обрыв SSH убьёт бенчмарк.

## Журнал

Отмечайте по мере прохождения; CSV накапливаются в `results/` и попадают на
графики автоматически.

- [x] E0 пилот — 27.07, пайплайн работает, время прогона измерено
- [x] E1 потоки — 01.08, `results/` на Pi: `-t 1..4` × 3 модели, `short medium`.
      Оптимум decode — `-t 3` (Qwen-1.5B-Q4: 3.48 т/с против 3.36 на `-t 4`),
      но TTFT продолжает падать до `-t 4` (40.3 → 21.2 с). Выбор зависит от
      того, что оптимизируется: пропускная способность или латентность
- [x] E2 модели — 27–28.07, 7 моделей, `results/`
- [x] E3 квантование — 28.07, Q4_K_M против Q8_0 на Qwen-1.5B
- [x] E4 длина промпта — 27–28.07, `long` входил в первую волну
- [x] E5 термика — 24.08, `results-e5/`. Sustained против peak: decode
      **−3.0% на `short` и −3.5% на `medium`**, TTFT не меняется вовсе (±0.4%).
      Без пауз на остывание Pi доходит до 74–75 °C против 63–64 °C с паузой
      30 с, но `throttle_flags` остаётся `0x0` — предсказанного падения на
      15–30% нет, пассивного охлаждения хватает
- [x] E6 флаги памяти — 24.08, `results-e6/`. `--mlock` +0.7/−2.6%,
      `--no-mmap` −2.9/−3.4%, `-c 2048` −3.5% — **все три в пределах шума**,
      и их разброс совпадает по величине с термическим эффектом из E5
      (у этих прогонов `temp_c_max` 67–72 °C против 63.5 у базы), то есть
      объясняется температурой, а не флагами. На 3B `-c 2048` против `-c 8192`
      дал 1.74 т/с байт в байт (Δ +0.2%): пока модель влезает в RAM, размер
      контекста на скорость не влияет
- [x] Сборка BLIS готова — 31.07 (BLIS в `/usr/local/lib`). Бинарь llama.cpp той
      сборки не сохранился, `build/` пересобран 01.08 без BLAS — 24.08 собран
      отдельный `build-blis/` (2 мин), обе сборки живут рядом
- [x] E7 BLIS — 24.08, `results-blis-threads/`: развёртка `-t 1..4` × 3 модели,
      зеркало прогона 01.08, 24 пары cpu/blis. **Decode не меняется (±3%,
      шум), prefill +72/+58/+31% на `medium` при `-t 1/2/3` и −6% при `-t 4`;
      на `short` −8/−22/−35% при `-t 2/3/4`.** Разбор — в разделе «Что
      получилось на самом деле». Волна 31.07–01.08 (`results-blis/`, 6 моделей,
      все три типа промптов) остаётся как есть: `-t` в тех CSV не записан
- [x] E8 BLIS + `taskset -c 0-2` — 24.08, `results-e8/`. При `-t 3` маска не
      даёт ничего (decode −0.4…−1.6%, TTFT ±2.5%). При `-t 4` — **четыре потока
      на три ядра**: TTFT +93% на `short` и +47% на `medium`, prefill
      5.73 → 3.33 т/с, decode −6…−7%. Правило: число потоков не должно
      превышать число ядер в маске
- [x] Синтетический потолок `llama-bench` — 24.08, `results-sweep/`
      (Qwen-1.5B-Q4, `-t 1..4`). Prefill 2.34 → 4.64 → 6.87 → **8.93 т/с**
      (почти линейно по ядрам), decode 1.77 → 3.30 → **3.52** → 3.47 т/с —
      плато уже на третьем ядре. Числа через HTTP-сервер при `-t 3` (prefill
      6.98, decode 3.62 т/с на `short`) сходятся с синтетикой в пределах 2% —
      обвязка сервера и SSE-стриминг на этих скоростях не стоят ничего,
      измеренное «сверху» можно сравнивать с публикуемыми `llama-bench`-числами
- [x] Графики построены — 24.08, восемь каталогов в `plots/` (см. Часть 4),
      выводы записаны здесь и в личной вики

Известные дефекты накопленных данных:

- в волнах июля колонка `threads` пустая — скрипт стал её писать только к
  прогону 01.08. Восстановить задним числом нечем, поэтому сравнения по
  потокам строятся на данных от 01.08 и новее;
- в `results-blis/` метка сборки записана как `blias` (опечатка в
  `BACKEND_LABEL` при запуске) — исправлена на `blis` 24.08, иначе группировка
  по `backend` разносила один и тот же прогон на две серии;
- прогоны E5–E8 сравниваются с базой, снятой в разные часы одного дня, а
  температура старта у них различается на 5–10 °C. Для эффектов масштаба
  «десятки процентов» (BLIS на prefill) это неважно, но всё, что укладывается
  в ±3.5%, отличить от термического дрейфа этими данными нельзя — именно
  поэтому E6 записан как «эффекта нет», а не как «эффект −3%».

Для каждого прогона фиксируйте то, чего нет в CSV: охлаждение (пассивное /
активное), температура в комнате, питание (официальный БП или нет), версия
llama.cpp (`llama-server --version`), не крутилось ли что-то ещё на Pi.
