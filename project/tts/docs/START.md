# Запуск VoiceLab на Mac и iPhone

Mac и физический iPhone уже проверены: получены реальные WAV/JSON/CSV.
Инструкции ниже позволяют повторить запуск с нуля. Batch original/8-bit на Mac
и 8-bit на iPhone уже получены. При наличии времени полезно повторить оба Mac
checkpoint ещё 2–3 раза с теми же шестью фразами.
Разбор имеющихся результатов: [LOCAL_ANALYSIS.md](../reports/LOCAL_ANALYSIS.md).

На Mac используйте **«Сохранить результаты в папку…»**: выбрать, например,
Downloads, затем «Сохранить сюда». В выбранном месте появится папка
`VoiceLab-<session>` с `results.json`, `results.csv` и WAV. Кнопка
«Открыть папку результатов» показывает также прежние сессии после перезапуска.
Эти кнопки входят в исправление экспорта v0.2.1.

Актуальная ветка работы — **MLX, Mac и iPhone**. Старый `mac_smoke.sh` с CPU больше
не нужен. У текущей сессии Linux; собрать Apple app здесь невозможно.

## 1. Подготовить Mac

Установить/открыть полный Xcode 26+ и завершить установку его компонентов. В
Xcode → Settings → Locations выбрать этот Xcode для Command Line Tools.
Нужен нативный arm64 terminal, macOS 15+, несколько GB для сборки/весов.

Распаковать новый архив `efficient-tts-mlx.zip` в корень своего репозитория.
Он добавляет/обновляет только `project/tts/`. Если вы уже меняли эти файлы,
сначала сохраните изменения.

```bash
cd project/tts
brew install xcodegen
bash scripts/mlx_mac.sh
```

Откроется VoiceLab. Оставить BF16, нажать «Озвучить», дождаться первой загрузки
и услышать фразу. Далее нажать «Запустить 6 фраз» и экспортировать результаты.
Первый проход обычно медленнее из-за подготовки GPU. Для первой проверки нам
достаточно работающего BF16 на Mac, не нужно запускать все варианты сразу.

Если скрипт сообщает о недоступном Xcode, сначала проверить `xcode-select -p`
и `xcodebuild -version`. `/Library/Developer/CommandLineTools` означает отдельный
пакет инструментов; для приложения нужен полный Xcode. Если он установлен как
`/Applications/Xcode.app`, можно выбрать его только для одной сборки:

```bash
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer bash scripts/mlx_mac.sh
```

Открыть Xcode и завершить запрошенную первоначальную настройку. Для MLX также
нужен Metal Toolchain в Xcode → Settings → Components. Источник:
[Apple: выбор Xcode](https://developer.apple.com/documentation/xcode/configuring-command-line-tools-settings).

Вернуть в диалог: **«собралось, речь есть»** и JSON/WAV либо текст ошибки.
При проблеме сборки приложить `artifacts/mlx-mac-build.log` и версии Xcode/macOS.
Apple Account, Hugging Face token и GitHub PAT для этого шага не нужны.

## 2. После Mac — iPhone

```bash
bash scripts/mlx_open_xcode.sh
```

1. Подключить iPhone по USB, подтвердить доверие и включить Developer Mode.
2. В Xcode → Settings → Apple Accounts (в некоторых версиях Accounts) войти
   в свой Apple Account, если ещё не вошли.
3. В target VoiceLab → Signing & Capabilities выбрать Team и уникальный Bundle ID.
4. Выбрать iPhone как Run Destination; выполнить Run. Scheme использует Release.
5. На iPhone выбрать BF16 → «Озвучить» → «6 фраз» → экспорт через AirDrop.
6. Когда это работает, повторить с 8-bit. Для офлайн-демо сначала скачать ресурсы
   и получить одну фразу, затем проверить новый синтез в авиарежиме.

Если Developer Mode отсутствует: сначала выбрать подключённый iPhone в Xcode,
дождаться pairing, затем на телефоне открыть Settings → Privacy & Security →
Developer Mode. Включение потребует перезапуска и подтверждения. Инструкция:
[Apple Developer Mode](https://developer.apple.com/documentation/xcode/enabling-developer-mode-on-a-device).

Если Signing сообщает `Your team has no devices` и provisioning profile не
создаётся: подключить разблокированный iPhone кабелем, подтвердить доверие,
дождаться pairing в Devices and Simulators / Device Hub и выбрать именно этот
iPhone как run destination. Далее проверить Automatically manage signing и Team,
при наличии нажать Register Device / Try Again.

Проверка видимости устройства в терминале:

```bash
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun devicectl list devices
```

Если после установки появляется `Developer App Certificate is not trusted`,
действия выполняются **на iPhone**: Настройки → Основные → VPN и управление
устройством → Приложение разработчика / Developer App → свой Apple Account →
«Доверять» и подтверждение. Во время проверки сертификата телефон должен иметь
доступ к интернету. Если система попросит перезапуск, выполнить его. Затем на
Mac повторить Run (⌘R) в Xcode. Это отдельный шаг от Developer Mode и доверия Mac.

Пароль Apple Account и 2FA вы вводите сами в Xcode. Для личного устройства
достаточно бесплатной учётной записи. Симулятор не заменяет реальный iPhone.

## 3. Перед защитой

Обе CPU-точности и MLX уже исполнены в Release на Mac и физическом iPhone.
Автоматические команды и актуальные результаты: [EXECUTORCH.md](EXECUTORCH.md)
и [EXECUTORCH_APPLE_RESULTS.md](../reports/EXECUTORCH_APPLE_RESULTS.md).
Авторская A/B-проверка выявила шумы и искажения INT8; для демонстрации
выбирать FP32 CPU или MLX. Отзывы: [EXPERT_LISTENING.md](../reports/EXPERT_LISTENING.md).

Короткое видео синтеза / воспроизведения и проверка новой фразы после подготовки
кэша без сети остаются дополнительными материалами. Имя BF16 в UI повторяет
repository; аудит конкретных весов обнаружил F32 storage.
