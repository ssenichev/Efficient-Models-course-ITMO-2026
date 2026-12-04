# VoiceLab: расширенный нативный performance benchmark

90 синтетических английских фраз × 5 проходов. По 450 измерений на условие, 150 на группу длины.
Загрузка, SHA, запись WAV и воспроизведение исключены из latency. G2P, alignment, RNG и materialization включены.

**iPhone не сбалансирован по thermal state:** initial F32 nominal/fair, поздние условия serious. Повтор того же F32 в конце медленнее в 1.69× по paired RTF; это сопоставимо с межbackend ratios. Эффект backend/битности не отделён от изменения состояния. Контроль: [THERMAL_RECHECK.md](THERMAL_RECHECK.md).

| Platform | Configuration | N | p50, ms | p95, ms | p99, ms | RTF | Footprint p50, MiB | Peak RSS, MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| macOS | MLX F32 | 450 | 317.7 | 757.9 | 821.0 | 0.0518 | 1063.7 | 836.4 |
| macOS | MLX F16 | 450 | 362.4 | 871.0 | 900.7 | 0.0522 | 809.0 | 490.0 |
| macOS | MLX W8 | 450 | 331.0 | 783.0 | 837.4 | 0.0530 | 1020.9 | 784.9 |
| macOS | MLX W4 | 450 | 334.0 | 803.2 | 907.3 | 0.0540 | 1019.2 | 773.1 |
| macOS | ET FP32 CPU | 450 | 467.3 | 1191.7 | 1363.1 | 0.0791 | 2226.6 | 2620.4 |
| macOS | ET W8A8 CPU | 450 | 427.1 | 1079.1 | 1227.9 | 0.0716 | 1780.9 | 1896.5 |
| iOS | MLX F32 | 450 | 724.3 | 1757.7 | 1957.5 | 0.1161 | 913.6 | 698.0 |
| iOS | MLX F16 | 450 | 1045.8 | 2544.8 | 2663.9 | 0.1518 | 733.1 | 384.7 |
| iOS | MLX W8 | 450 | 1112.1 | 2670.5 | 2866.3 | 0.1764 | 879.4 | 626.3 |
| iOS | MLX W4 | 450 | 1301.6 | 3133.3 | 3385.2 | 0.2080 | 862.4 | 614.1 |
| iOS | ET FP32 CPU | 450 | 1212.8 | 2958.8 | 3272.2 | 0.1952 | 1577.4 | 2299.4 |
| iOS | ET W8A8 CPU | 450 | 1315.3 | 3109.1 | 3505.3 | 0.2100 | 1322.4 | 1835.3 |

## Парное сравнение с ET FP32 CPU

Сопоставлены медианы RTF каждого одинакового текста. Интервал: bootstrap по 90 текстам, не по независимым запускам устройства.

| Platform | Configuration | Median speedup, × | Corpus bootstrap 95% |
|---|---|---:|---|
| macOS | MLX F32 | 1.490 | [1.482, 1.501] |
| macOS | MLX F16 | 1.475 | [1.470, 1.491] |
| macOS | MLX W8 | 1.471 | [1.457, 1.479] |
| macOS | MLX W4 | 1.454 | [1.446, 1.469] |
| macOS | ET FP32 CPU | 1.000 | [1.000, 1.000] |
| macOS | ET W8A8 CPU | 1.114 | [1.110, 1.121] |
| iOS | MLX F32 | 1.652 | [1.641, 1.667] |
| iOS | MLX F16 | 1.287 | [1.277, 1.293] |
| iOS | MLX W8 | 1.096 | [1.083, 1.109] |
| iOS | MLX W4 | 0.938 | [0.934, 0.952] |
| iOS | ET FP32 CPU | 1.000 | [1.000, 1.000] |
| iOS | ET W8A8 CPU | 0.921 | [0.908, 0.930] |

## Что показывают измерения

- **macOS: MLX F32 / GPU против ET FP32 / CPU** — 1.49× по paired RTF. p99 821 против 1363 ms; endpoint footprint 1064 против 2227 MiB.
- **macOS: F16 против F32 внутри MLX** — 0.99× по paired RTF, footprint меняется на -23.9%. Длина готового аудио меняется на +12.0%, поэтому RTF и абсолютную latency следует читать вместе.
- **macOS: минимальный aggregate RTF** — MLX F32 (0.0518); минимальный p99 — MLX F32 (821 ms). Это выбор по performance, без новой оценки качества.
- **iOS: MLX F32 / GPU против ET FP32 / CPU** — 1.65× по paired RTF. p99 1958 против 3272 ms; endpoint footprint 914 против 1577 MiB.
- **iOS: F16 против F32 внутри MLX** — 0.78× по paired RTF, footprint меняется на -19.8%. Длина готового аудио меняется на +10.5%, поэтому RTF и абсолютную latency следует читать вместе.
- **iOS: минимальный aggregate RTF** — MLX F32 (0.1161); минимальный p99 — MLX F32 (1958 ms). Это выбор по performance, без новой оценки качества.

## Битность внутри MLX

| Platform | Variant | Paired RTF speedup vs F32 | Weight payload, MiB | Audio duration / F32 |
|---|---|---:|---:|---:|
| macOS | MLX F16 | 0.992 | 155.95 | 1.120 |
| macOS | MLX W8 | 0.985 | 275.84 | 1.000 |
| macOS | MLX W4 | 0.979 | 269.57 | 1.004 |
| iOS | MLX F16 | 0.778 | 155.95 | 1.105 |
| iOS | MLX W8 | 0.665 | 275.84 | 1.000 |
| iOS | MLX W4 | 0.571 | 269.57 | 1.002 |

## CPU time и загрузка

| Platform | Variant | CPU sec / audio sec | CPU sec / wall sec | Load + SHA, sec |
|---|---|---:|---:|---:|
| macOS | MLX F32 | 0.029 | 0.56 | 0.263 |
| macOS | MLX F16 | 0.029 | 0.56 | 0.116 |
| macOS | MLX W8 | 0.031 | 0.58 | 0.192 |
| macOS | MLX W4 | 0.030 | 0.56 | 0.197 |
| macOS | ET FP32 CPU | 0.555 | 7.01 | 0.340 |
| macOS | ET W8A8 CPU | 0.472 | 6.58 | 0.168 |
| iOS | MLX F32 | 0.056 | 0.48 | 0.390 |
| iOS | MLX F16 | 0.060 | 0.39 | 0.197 |
| iOS | MLX W8 | 0.062 | 0.35 | 0.338 |
| iOS | MLX W4 | 0.083 | 0.40 | 0.325 |
| iOS | ET FP32 CPU | 0.932 | 4.77 | 0.406 |
| iOS | ET W8A8 CPU | 0.960 | 4.57 | 0.167 |

## Срезы по длине

| Platform | Variant | Bucket | N | p50, ms | p99, ms | Aggregate RTF |
|---|---|---|---:|---:|---:|---:|
| macOS | MLX F32 | short | 150 | 152 | 181 | 0.0547 |
| macOS | MLX F32 | medium | 150 | 318 | 372 | 0.0527 |
| macOS | MLX F32 | long | 150 | 688 | 846 | 0.0507 |
| macOS | MLX F16 | short | 150 | 164 | 195 | 0.0550 |
| macOS | MLX F16 | medium | 150 | 362 | 443 | 0.0529 |
| macOS | MLX F16 | long | 150 | 795 | 918 | 0.0514 |
| macOS | MLX W8 | short | 150 | 154 | 189 | 0.0561 |
| macOS | MLX W8 | medium | 150 | 331 | 394 | 0.0543 |
| macOS | MLX W8 | long | 150 | 704 | 856 | 0.0519 |
| macOS | MLX W4 | short | 150 | 157 | 201 | 0.0569 |
| macOS | MLX W4 | medium | 150 | 334 | 454 | 0.0551 |
| macOS | MLX W4 | long | 150 | 717 | 938 | 0.0529 |
| macOS | ET FP32 CPU | short | 150 | 220 | 300 | 0.0812 |
| macOS | ET FP32 CPU | medium | 150 | 467 | 550 | 0.0775 |
| macOS | ET FP32 CPU | long | 150 | 1073 | 1429 | 0.0794 |
| macOS | ET W8A8 CPU | short | 150 | 203 | 253 | 0.0741 |
| macOS | ET W8A8 CPU | medium | 150 | 427 | 515 | 0.0707 |
| macOS | ET W8A8 CPU | long | 150 | 967 | 1286 | 0.0716 |
| iOS | MLX F32 | short | 150 | 346 | 432 | 0.1255 |
| iOS | MLX F32 | medium | 150 | 724 | 873 | 0.1179 |
| iOS | MLX F32 | long | 150 | 1567 | 1979 | 0.1134 |
| iOS | MLX F16 | short | 150 | 486 | 577 | 0.1623 |
| iOS | MLX F16 | medium | 150 | 1046 | 1319 | 0.1521 |
| iOS | MLX F16 | long | 150 | 2325 | 2734 | 0.1497 |
| iOS | MLX W8 | short | 150 | 528 | 654 | 0.1907 |
| iOS | MLX W8 | medium | 150 | 1113 | 1372 | 0.1796 |
| iOS | MLX W8 | long | 150 | 2398 | 2997 | 0.1721 |
| iOS | MLX W4 | short | 150 | 610 | 747 | 0.2203 |
| iOS | MLX W4 | medium | 150 | 1305 | 1604 | 0.2115 |
| iOS | MLX W4 | long | 150 | 2866 | 3452 | 0.2040 |
| iOS | ET FP32 CPU | short | 150 | 567 | 726 | 0.2076 |
| iOS | ET FP32 CPU | medium | 150 | 1213 | 1471 | 0.1966 |
| iOS | ET FP32 CPU | long | 150 | 2656 | 3539 | 0.1920 |
| iOS | ET W8A8 CPU | short | 150 | 651 | 791 | 0.2380 |
| iOS | ET W8A8 CPU | medium | 150 | 1315 | 1548 | 0.2138 |
| iOS | ET W8A8 CPU | long | 150 | 2792 | 3736 | 0.2028 |

## Ограничения

- MLX acoustic model использует GPU, ExecuTorch acoustic model — CPU. Общий Swift G2P включает MLX BART fallback для неизвестных слов; его device отдельно не фиксировался. CPU здесь обозначает backend акустической модели, не гарантирует отсутствие GPU во всём frontend.
- Сравниваются целые конфигурации с общим Swift frontend и разными адаптациями графа; это не изолированное сравнение framework.
- Original MLX repository bf16 хранит F32. F16 — сохранённая производная версия с F16 весами; dtype всех промежуточных операций не заявляется.
- W8/W4 MLX и INT8 ExecuTorch имеют разное покрытие quantization. Bits не определяют одинаковую точность всего графа.
- Одно приложение-процесс на конфигурацию, фиксированный порядок конфигураций; нет независимых запусков и контроля фоновой нагрузки.
- На iPhone начальный MLX F32 был nominal/fair, а поздние условия преимущественно serious. Это несбалансированная по тепловому состоянию серия: CPU/GPU и precision ratios не изолируют backend / bits от нагрева и порядка.
- p99 по 450 наблюдениям опирается на несколько самых медленных запросов; для группы длины N=150 ещё менее устойчив.
- Footprint снят на границах запросов и может пропустить кратковременный пик. Peak RSS — максимум OS за жизнь этого процесса, включая load/warmup.
- При загрузке MLX acoustic model recycled-buffer cache ограничен 128 MiB; это не лимит всей памяти. У других runtime cache policy остаётся стандартной. Эффект этих настроек отдельно не выделен.
- CPU time включает потоки процесса, не равен wall time или энергии. Энергия и реальный streaming TTFA не измерялись.
- Новая оценка качества/ASR не выполнялась по запросу пользователя; waveform проверяется на непустой конечный массив.
