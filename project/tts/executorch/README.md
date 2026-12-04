# VoiceLab ExecuTorch

Изолированное окружение экспорта и CPU inference Kokoro FP32 / mixed INT8.
Основная инструкция: [docs/EXECUTORCH.md](../docs/EXECUTORCH.md).

Запуск из `project/tts`: `bash scripts/prepare_executorch.sh`, затем
`bash scripts/install_et_assets.sh`. Готовые bundle можно установить без
повторного экспорта. Не коммитить веса и `.venv`.

Модули: `assets` → `export` → `verify_bundle` → `runtime` / `benchmark`.
Веса оригинального Kokoro, PyTorch/ExecuTorch/TorchAO и Apple runtime закреплены.
Техническая проверка не заменяет оценку качества слушателями.
