# Запуск VoiceLab на Mac и iPhone

Основной сценарий — локальная английская TTS Kokoro-82M. Один app содержит
MLX F32 / F16 / mixed W8 / mixed W4 и ExecuTorch FP32 / mixed INT8.
Актуальные измерения и ограничения: [PERFORMANCE.md](PERFORMANCE.md),
[отчёт](../reports/PERFORMANCE_RESULTS.md). Ранние сессии из 6 фраз сохранены
отдельно; для нового benchmark используется корпус из 90 текстов.

## Mac

Нужны Apple Silicon, macOS 15+, полный Xcode 26+ со Swift 6.2 и Metal Toolchain,
XcodeGen и сеть для подготовки ресурсов. `brew install xcodegen` устанавливает
генератор проекта; сам Xcode устанавливается отдельно из App Store / Apple Developer.
После установки открыть Xcode и завершить первоначальную настройку. В
Xcode → Settings → Locations выбрать установленный Xcode для Command Line Tools.
Metal Toolchain находится в Xcode → Settings → Components.

Из корня репозитория:

```bash
cd project/tts
brew install xcodegen
bash scripts/mlx_mac.sh
```

Если активен только `/Library/Developer/CommandLineTools`, можно выбрать полный
Xcode для одной команды:

```bash
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer bash scripts/mlx_mac.sh
```

Выбрать MLX original F32 и нажать «Озвучить». Сначала загружаются ресурсы;
следующие синтезы выполняются локально. F16 один раз сохраняется из original
в отдельный checkpoint; W8/W4 — отдельные готовые модели. Для CPU сначала
установить FP32/INT8 bundle и пересобрать app: [EXECUTORCH.md](EXECUTORCH.md).

Для точного повторения версии весов перед первым benchmark:

```bash
python3 scripts/prefetch_mlx.py
bash scripts/native_benchmark_mac.sh mlx-bf16,mlx-fp16,mlx-8bit,mlx-4bit 1 \
  --benchmark-performance --benchmark-limit 3 --benchmark-no-wav
```

Это подготовка и короткий smoke, его не включать в итоговую статистику.

## iPhone

```bash
bash scripts/mlx_open_xcode.sh
```

1. Подключить iPhone по USB, разблокировать и подтвердить доверие Mac.
2. На **iPhone** включить Settings → Privacy & Security → Developer Mode.
3. На **Mac**, Xcode → Settings → Apple Accounts, добавить свой Apple Account.
4. В левом Project Navigator выбрать верхний синий значок VoiceLab.
   В открывшейся панели TARGETS выбрать VoiceLab → Signing & Capabilities.
5. Включить Automatically manage signing, выбрать Team и уникальный Bundle ID.
   Локальная подпись сохраняется в игнорируемом `apple/Config/Local.xcconfig`.
6. В верхней панели Xcode выбрать подключённый iPhone и нажать ▶ Run.
7. Если сертификат не доверен: **на iPhone** открыть Settings → General →
   VPN & Device Management → Developer App → свой Apple Account → Trust.

При ошибке «Your team has no devices» сначала дождаться появления реального
разблокированного телефона в Xcode → Window → Devices and Simulators.
При ошибке SSH-подписи открыть `scripts/build_ios.command` на Mac в Terminal;
пароль связки ключей вводится только локально и не сохраняется в проекте.

Для большой серии подготовить модели на Mac, затем скопировать их в cache
нашего app и запустить benchmark:

```bash
bash scripts/prepare_performance_iphone.sh YOUR_IPHONE_NAME
```

Телефон должен быть разблокирован при старте каждого процесса. Во время
синтеза app отключает auto-lock. После первого provisioning повторный запуск
с готовыми ресурсами описан в [PERFORMANCE.md](PERFORMANCE.md).

## Сохранение

При обычном использовании каждый синтез сохраняет WAV / JSON / CSV.
На Mac кнопка «Сохранить результаты в папку…» копирует сессию в выбранную
папку; «Открыть папку результатов» показывает её в Finder. На iPhone доступны
Share / AirDrop. Performance CLI работает без записи WAV; JSON содержит
материализованный размер аудио, latency, CPU time, память и thermal state.

Публичные checkpoint не требуют Hugging Face token. Для локальной сборки
не нужен GitHub PAT. Для iPhone нужна настроенная локальная Apple Team.
