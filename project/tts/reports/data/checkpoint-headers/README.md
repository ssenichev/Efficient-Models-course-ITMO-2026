# Checkpoint storage audit

Original и W8 headers сохранены HTTP Range-запросами точных snapshots.
W4 header прочитан из полностью скачанного файла, SHA проверен.
F16 header прочитан из сохранённой локальной производной original checkpoint.

- Original: mlx-community/Kokoro-82M-bf16, a71e4d38b236d968966a2002c4c895dbd12b1c3c.
- W8: mlx-community/Kokoro-82M-8bit, 7e173a214392b1e0cb397e71c9745cbd14c06063.
- W4: mlx-community/Kokoro-82M-4bit, e4468a460f6f70b9125a003e0adb1ab7d4904bbd.
- F16: все floating tensors original преобразованы в float16, MLX Swift 0.33.0.

Original / W8 / W4: kokoro-v1_0.safetensors; F16: model.safetensors.
F16 / W4 receipts: ../mlx16-audit.json и ../mlx4-audit.json.
Аудит описывает storage dtype и зарегистрированные параметры, не dtype всех
промежуточных операций. U32 хранит упакованные low-bit значения.

Воспроизведение original/W8 headers: python3 scripts/inspect_checkpoint_headers.py.
Точное скачивание трёх публичных snapshots: python3 scripts/prefetch_mlx.py.
Локальный F16 создаёт SpeechEngine.swift при выборе соответствующего preset.
