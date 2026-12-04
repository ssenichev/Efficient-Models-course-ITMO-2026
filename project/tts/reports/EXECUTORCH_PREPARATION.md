# ExecuTorch/XNNPACK: подготовка FP32 и INT8

Реализованы pinned экспортёр, Python text → speech, CPU benchmark, установка
bundle и два варианта в VoiceLab. Готовые `.pte` выполнены на Linux x86_64,
затем в нативном Release app на Mac и физическом iPhone. Основной итог:
[EXECUTORCH_APPLE_RESULTS.md](EXECUTORCH_APPLE_RESULTS.md).

| Вариант | PTE, MiB | Quantized weights predict / vocode | Контроль runtime |
|---|---:|---:|---|
| fp32 | 310.32 | 0 / 0 | passed |
| int8 | 106.63 | 88 / 88 | passed |

Размер INT8 меньше на 65.6%. Это mixed W8A8: style/embedding/recurrent loop
секции остаются float. Основные графы не содержат оставшихся вне XNNPACK Q/DQ;
подробные delegated/portable counts и SHA — в data/executorch-bundle-manifest.json.

FP32 на двух независимых текстах совпал по durations с адаптированной eager
моделью; относительная ошибка waveform 0.0169 / 0.0181. INT8 изменяет durations
и waveform (relative L2 около 1.33); эта величина не является MOS/разборчивостью.
Результат FP32 относится к adapted graph, не к проверке исходного complex/STFT
графа или побитовой эквивалентности MLX.

Полный smoke test: 14 WAV, включая 2 warmup, 12 фиксированных измерений.
Все mono 24 kHz, конечные samples, корректные длины, clipping не обнаружен.
По 4 потока PyTorch и ExecuTorch. Один проход на VM: RTF FP32 0.886, INT8 1.114.
Скорость INT8 на этой VM не улучшилась; это не оценка ARM CPU на Mac/iPhone.
Raw JSON/CSV и сводка: [EXECUTORCH_LINUX_RESULTS.md](EXECUTORCH_LINUX_RESULTS.md).

## ASR proxy

Pinned Wav2Vec2-base-960h распознал все 81 слово шести английских фраз
в каждом из двух условий, WER 0/81 = 0%. Удаляются регистр и пунктуация;
референсы и гипотезы сохранены в data/executorch-asr.json. Это малый ASR smoke
набор, не MOS и не экспертная оценка естественности. Нужны оценки слушателей.

## Проверки и следующий шаг

Пройдены 11 общих Python tests и 7 exporter tests. Выполнены реальный экспорт,
проверка хешей и inference FP32/INT8, полный batch и дополнительный ASR proxy.
Swift прошёл компиляцию и линковку Xcode 27.2 для macOS и iOS. Нативные
predict/vocode вызовы проверены синтезом в обоих режимах на двух устройствах.

CPU RTF Mac: 0.0764 / 0.0716; iPhone: 0.1258 / 0.1425, FP32 / INT8.
По 18 фиксированных запросов на условие; улучшение INT8 на Mac не повторилось
на iPhone. Следующий шаг — оценки слушателя. Инструкция воспроизведения:
[EXECUTORCH.md](../docs/EXECUTORCH.md).
