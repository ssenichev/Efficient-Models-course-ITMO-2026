# Mac: исходная eager PyTorch CPU / MPS и native F32

Общий корпус: 90 фраз × 5, голос af_heart, speed 1, seed 42. Модель PyTorch не экспортировалась и не квантизовалась.

| Configuration | N | p50, ms | p99, ms | RTF | Footprint p50, MiB | MLX paired speedup vs row |
|---|---:|---:|---:|---:|---:|---:|
| MLX F32 GPU | 450 | 318 | 821 | 0.0518 | 1064 | 1.00× |
| ET FP32 CPU | 450 | 467 | 1363 | 0.0791 | 2227 | 1.49× |
| PyTorch FP32 CPU | 450 | 513 | 1427 | 0.0854 | 3037 | 1.64× |
| PyTorch FP32 MPS* | 450 | 360 | 1353 | 0.0664 | 6084 | 1.07× |

## Что даёт MLX относительно MPS в этой серии

- Paired median RTF speedup: 1.068×. Aggregate RTF 0.0518 против 0.0664 включает дорогой первый проход MPS; это другая агрегация.
- p99 latency ниже на 39.3%; median endpoint footprint меньше в 5.72×.
- CPU time / audio second: MLX 0.0288, MPS 0.0147. У MPS меньше CPU work; энергия GPU не измерялась. MLX не лидирует по каждой метрике.

## Проходы корпуса

| Configuration | Pass 1 RTF | Pass 2 | Pass 3 | Pass 4 | Pass 5 |
|---|---:|---:|---:|---:|---:|
| MLX F32 GPU | 0.0515 | 0.0516 | 0.0518 | 0.0519 | 0.0521 |
| ET FP32 CPU | 0.0774 | 0.0803 | 0.0796 | 0.0789 | 0.0794 |
| PyTorch FP32 CPU | 0.0856 | 0.0852 | 0.0858 | 0.0854 | 0.0850 |
| PyTorch FP32 MPS* | 0.1114 | 0.0553 | 0.0551 | 0.0549 | 0.0553 |

Дополнительно на Mac: ExecuTorch mixed INT8 CPU даёт 1.216× по paired RTF относительно исходной eager PyTorch FP32 CPU. Это включает различия graph/frontend/threadpool и не доказывает сохранения качества.

MPS* использует штатный `disable_complex=True` Kokoro: real STFT вместо complex STFT. CPU оставлен с исходным complex STFT. Автоматический MPS CPU fallback отключён.
Python KPipeline/Misaki отличается от Swift G2P; одинаковый seed не означает одинаковый RNG/выход. Это сравнение полных реализаций, не чистый эффект framework.
В PyTorch reset seed выполняется перед таймером, генерация noise — внутри; в Swift reset seed также входит в timing. Память относится ко всему процессу, включая Python/runtime/frontend/cache; компоненты отдельно не профилировались.
MLX app ограничивает recycled-buffer cache 128 MiB (не всю GPU-память); PyTorch MPS использует стандартную cache policy. Разница footprint включает эту настройку, поэтому не приписывается только framework.
PyTorch CPU: 4 intra-op / 1 inter-op threads; ExecuTorch: стандартный pool. Нативная main-матрица и этот eager baseline запущены последовательно на Mac.
MPS/CPU original checkpoint, SHA, версия PyTorch и параметры сохранены в raw JSON; полное Python environment — pytorch-reference-environment.txt.
