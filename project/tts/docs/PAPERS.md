# Первоисточники и обзор

Текущий проект включает MLX GPU и ExecuTorch/XNNPACK CPU. StyleTTS 2 и iSTFTNet объясняют архитектуру
Kokoro; статьи о PTQ дают контекст для добавленного динамического INT8
экспорта. Калибровочные абляции остаются дальнейшей работой.

## MLX и готовая Swift-реализация

[MLX documentation](https://ml-explore.github.io/mlx/),
[MLX Audio Swift v0.1.8](https://github.com/Neywa-Labs/mlx-audio-swift/tree/df2a2546705f50ca267037702a34cd63aa6e35a6).

MLX — framework вычислений на Apple Silicon с unified-memory моделью,
отложенным выполнением и CPU/GPU backend. Для нашего MVP нейросетевая часть
направляется в Metal GPU, английский G2P выполняется на host. Общий SwiftUI app
использует готовую реализацию Kokoro и готовые checkpoint. Нативные GPU/CPU сравнения выполнены как сравнение целых реализаций. Эффективность показывается
через фактические latency/RTF и allocator memory на Mac и iPhone.

Источники повторно проверены 4 декабря 2026. Ниже обзор для выбора методов; подробные схемы,
формулы и сопоставление с фактически полученным графом расширяются после экспорта.
Результаты авторов не переносятся на iPhone без собственных экспериментов.

## 1. Архитектурная основа: StyleTTS 2

Li et al., NeurIPS 2023.
[Статья](https://arxiv.org/abs/2306.07691),
[код авторов](https://github.com/yl4579/StyleTTS2).

Работа сочетает style diffusion, differentiable duration modeling и adversarial
обучение с речевой моделью-дискриминатором. Для нашего проекта полезны
разделение duration/acoustic/decoder частей и понимание мест, где ошибка
квантизации меняет ритм и качество. Kokoro использует производную архитектуру,
но не является полной реализацией StyleTTS 2: его model card указывает отсутствие
diffusion и опубликованного encoder. Нельзя приписывать Kokoro все блоки и
результаты исходной статьи. В отчёте потребуется схема именно используемого
inference-графа, а не схема обучения StyleTTS 2.

## 2. Вокодер: iSTFTNet

Kaneko et al., ICASSP 2022.
[Статья](https://arxiv.org/abs/2203.02395),
[страница авторов](https://www.kecl.ntt.co.jp/people/kaneko.takuhiro/projects/istftnet/).

Часть восстановления waveform переносится из свёрточной сети в inverse STFT.
Это уменьшает необходимую нейросетевую обработку высокой временной размерности.
Для переноса на телефон важно, что complex/STFT операции могут не поддерживаться
экспортом или delegate. Их замена вещественными операциями — отдельное изменение
модели: сначала проверяется FP32/FP32 эквивалентность, затем эффект INT8.
Предположение «вокодер следует полностью квантизовать» требует проверки: мелкие
ошибки спектрального выхода могут превратиться в слышимые артефакты.

## 3. Целочисленная арифметика: Jacob et al.

CVPR 2018.
[Статья](https://arxiv.org/abs/1712.05877).

Affine quantization описывает значение через scale и zero point:
`x ≈ scale × (q − zero_point)`. Матрицы вычисляются с целочисленным накоплением,
после чего результат масштабируется. Практическая связь: W8A8, калибровка
диапазонов, requantization и необходимость поддерживаемого backend kernel.
Симуляция округления весов в FP32 не эквивалентна ускоренному INT8 inference.
Исходные результаты относятся к другим сетям; качество TTS и выигрыш на Apple
CPU измеряются заново.

## 4. Практика PTQ: Wu et al.

2020, техническая работа NVIDIA.
[Статья](https://arxiv.org/abs/2004.09602).

Авторы рассматривают выбор quantization parameters, calibration и workflow
с переходом к более сложным методам при деградации качества. Для проекта это
основание проверить per-channel веса, отделить calibration от evaluation и
возвращать чувствительные блоки в FP32. Абляции должны менять один фактор:
granularity, набор модулей или способ калибровки. Заявленное авторами сохранение
точности исследованных сетей не является гарантией для синтеза речи.

## 5. Квантизация разных TTS: Park et al.

2026, preprint, submitted to ICASSP 2027; рецензирование не подтверждено.
[Статья](https://arxiv.org/abs/2609.28974),
[код и run records](https://github.com/uxfacdev/tts-ptq-map).

Сравниваются несколько TTS-архитектур и схем PTQ. Главное для нашего дизайна:
чувствительность компонентов зависит от модели, а меньший bit width не
гарантирует выигрыш времени на конкретном CPU. Это мотивирует staged ablations,
разделение simulated quantization и реальных kernels, прослушивание и профилирование
на устройстве. Ограничения: предсказанный MOS — proxy, аппаратная платформа
авторов отличается от нашей. Воспроизведение части подхода полезно, но эта работа
не заменяет собственную оценку и не доказывает заранее полезность выбранной схемы.

## Инженерные первоисточники

- [Kokoro model card](https://huggingface.co/hexgrad/Kokoro-82M) — параметры,
  архитектурные ссылки, частота вывода и лицензия; не отдельная полноценная статья.
- [PyTorch Mobile status](https://docs.pytorch.org/docs/main/utils/mobile_optimizer.html) — переход к ExecuTorch.
- [ExecuTorch XNNPACK quantization](https://docs.pytorch.org/executorch/stable/backends/xnnpack/xnnpack-quantization.html) — backend-specific PT2E.
- [ExecuTorch iOS](https://docs.pytorch.org/executorch/stable/apple-runtime.html) — интеграция runtime; точную версию фиксировать вместе с exporter.
- [Apple MLComputeUnits](https://developer.apple.com/documentation/coreml/mlcomputeunits) —
  `cpuOnly`, `cpuAndNeuralEngine`, `all`. Разрешение ANE не означает, что весь граф
  выполнился на ANE; проверять план выполнения/профиль.

## Как обзор превращается в эксперименты

| Основание | Проверка в проекте |
|---|---|
| Duration/acoustic/decoder имеют разные роли | Абляция квантизованных модулей, отдельная проверка ритма и произношения |
| iSTFT и экспортные замены меняют граф | Контроль original FP32 → adapted FP32 → ET FP32 |
| Quantization требует реальной integer арифметики | Quantization manifest + delegate profile |
| Калибровка влияет на точность | Разные длины/типы calibration, held-out evaluation |
| Bit width не предсказывает latency | Сопоставимые FP32/INT8 CPU-замеры на Mac и iPhone |

## Экспортная адаптация текущего CPU-расширения

[Исходники адаптации](https://huggingface.co/lee-futo/Kokoro-82M-executorch/tree/2cbd639c9297983f201c8a1eb3300c786ca977f6/export)
и [PT2E/XNNPACK quantization, v1.5.0](https://github.com/pytorch/executorch/blob/v1.5.0/docs/source/backends/xnnpack/xnnpack-quantization.md).

В проекте применены динамические scan-LSTM без padding, выделение predict/vocode,
реальный STFT-путь Kokoro и явный шум. INT8 использует round-to-nearest и dynamic
activation quantization, с float style-проекциями. GPTQ из исходного exporter
не включён. Собственные Linux-проверки и ограничения описаны в
[EXECUTORCH_PREPARATION.md](../reports/EXECUTORCH_PREPARATION.md).
