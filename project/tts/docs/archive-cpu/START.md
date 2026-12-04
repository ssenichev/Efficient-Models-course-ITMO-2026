# Что требуется для старта

## Уже согласовано

Дедлайн основной части — 5 декабря 2026. Английский основной, ExecuTorch допустим.
Репозиторий: `ssenichev/Efficient-Models-course-ITMO-2026`. Пока пользователь
сам запускает команды на Mac и возвращает результаты. У текущей сессии Linux
x86_64; доступа к Apple GPU, iPhone и Xcode нет.

## Доступы и токены

| Ресурс | Что действительно нужно |
|---|---|
| GitHub | Репозиторий читается. Создание blob через подключённый коннектор вернуло 403 `Resource not accessible by integration`; для публикации требуется исправить доступ либо выполнить push локально |
| GitHub PAT, если понадобится | Fine-grained, только этот репозиторий, Contents: read/write; Pull requests: read/write для PR. Никаких admin/delete прав. Токен задаётся локально через credential manager/secret, не в коде/чате |
| Hugging Face | Выбранные публичные веса загружаются без `HF_TOKEN`. Read-only токен опционален при rate limits; gated-модель пока не нужна |
| Apple Account | Вход в Xcode пользователем для подписи и запуска на личном iPhone. Пароль/2FA агенту не передаются |
| Apple Developer Program | Платная подписка не нужна для запуска на личном устройстве через Xcode; может понадобиться для распространения/TestFlight |
| Docker Hub | Не нужен для Dockerfile и локальной сборки. Write token понадобится только если отдельно публикуем image |
| Облачный GPU | Только если строгий MPS baseline не удастся. Доступ к собственной CUDA-машине/Colab предпочтительнее покупки вслепую |
| TTS/LLM API | Не нужны: инференс локальный |

Apple: [testing on personal devices](https://developer.apple.com/help/account/membership/programs-overview/).
Если потребуется удалённый Mac, достаточно ограниченного доступа к каталогу
проекта и терминалу; автоматический доступ к Apple Account не требуется.

## Mac и iPhone

На Mac: свободное место ориентировочно 20–30 GB с Xcode и окружениями, нативный
arm64 terminal, Python 3.11, uv, Git, Homebrew/espeak-ng, Xcode и Command Line
Tools, версия Xcode с поддержкой установленной iOS. Объём RAM и точные версии ОС
записать до эксперимента. На iPhone: Developer Mode, доверие Mac, USB-подключение
на первом запуске, свободное место под приложение/веса/WAV. Микрофон и доступ к
контактам TTS-демонстрации не требуются.

## Первая последовательность на Mac

Для подготовленного ZIP: распаковать его **в корень существующего репозитория**.
Он добавляет `project/tts/` и не перезаписывает корневой README или домашние задания.
Если такой каталог уже существует, сначала сохранить его изменения.

```bash
# Находясь в корне вашего локального Efficient-Models-course-ITMO-2026:
unzip ~/Downloads/efficient-tts-starter.zip
cd project/tts
bash scripts/mac_smoke.sh
```

Ветка `codex/tts-project-plan` пока не опубликована: GitHub-коннектор отказал
в записи. После настройки доступа инструкция будет дополнена `git fetch/switch`.

Если uv/espeak-ng отсутствуют: `brew install uv espeak-ng`. Если Xcode ещё не
готов, можно сначала выполнить Python baseline; для iOS Xcode обязателен.
Команда `download` загружает веса в `artifacts/kokoro`, а не весь HF-репозиторий.

Вернуть в диалог: `artifacts/environment.json`, `runs/*/metadata.json`,
`runs/*/summary.json`, `runs/*/measurements.jsonl`, по 1–2 WAV, версии macOS/Xcode/iOS
и полный текст ошибки, если она возникла. Для первой проверки достаточно CPU и
ошибки MPS; не тратить время на самостоятельную смену зависимостей.

`mac-hardware-private.txt` и `ios-devices-private.txt` могут содержать serial/UDID.
Они остаются локально; отправляются только модель устройства, RAM и версии ПО.
Не коммитить `artifacts/`, `runs/`, `.env` и модельные веса в Git.

## Что ещё нужно решить

Кто сможет прослушать 12 пар WAV 4 декабря, в каких наушниках и с каким владением
английским; есть ли у одного из слушателей опыт аудио/TTS. Для полноценной
валидации нужны люди: их оценки нельзя сгенерировать автоматически.
