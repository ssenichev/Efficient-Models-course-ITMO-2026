# Checkpoint storage audit

Заголовки safetensors скачаны HTTP Range-запросами; tensor payload не скачивался.
Точные snapshots:

- [Original repository bf16](https://huggingface.co/mlx-community/Kokoro-82M-bf16/tree/a71e4d38b236d968966a2002c4c895dbd12b1c3c)
- [8-bit](https://huggingface.co/mlx-community/Kokoro-82M-8bit/tree/7e173a214392b1e0cb397e71c9745cbd14c06063)

Файл в обоих случаях: kokoro-v1_0.safetensors. Воспроизведение:
`python3 scripts/inspect_checkpoint_headers.py` из корня project/tts.

Это анализ storage dtype. Он не профилирует арифметику всех операторов.
U32 в quantized weight хранит упакованные low-bit значения.
