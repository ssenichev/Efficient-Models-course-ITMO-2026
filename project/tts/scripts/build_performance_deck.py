"""Build the performance-focused storyboard from complete measured native sessions."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = ['mlx32', 'mlx16', 'mlx8', 'mlx4', 'et32', 'et8']
LABEL = {'mlx32': 'MLX F32', 'mlx16': 'MLX F16', 'mlx8': 'MLX mixed W8',
         'mlx4': 'MLX mixed W4', 'et32': 'ET FP32 CPU', 'et8': 'ET mixed W8A8 CPU'}
REPO = 'https://github.com/ssenichev/Efficient-Models-course-ITMO-2026'


def build(path, output):
    data = json.loads(path.read_text())
    results = data['summary']
    for platform in ['macOS', 'iOS']:
        if set(results.get(platform, {})) != set(ORDER):
            raise ValueError(f'Require all six native conditions on {platform}')
        if any(m['n'] != 450 or m['uniquePrompts'] != 90 for m in results[platform].values()):
            raise ValueError('Require complete 90 × 5 sessions')
    comparisons = data['pairedVersusETFP32']
    within = data['pairedVersusMLXF32']
    mac, phone = results['macOS'], results['iOS']
    slides = []

    def slide(section, title, bullets=None, notes='', sources=None, image=None, table=None, cover=False):
        item = dict(section=section, title=title, bullets=bullets or [], notes=notes, sources=sources or [])
        if image:
            item['image'] = 'reports/figures/' + image + '.svg'
            if not (ROOT / item['image']).exists(): raise FileNotFoundError(item['image'])
        if table: item['table'] = table
        if cover: item['cover'] = True
        slides.append(item)

    def graph(title, name, note, section='Измерения'):
        source = 'Данные: reports/data/performance-summary.json · полные сессии: reports/data/performance-*.json'
        if name.startswith('performance-pytorch'):
            source = 'Данные: reports/data/pytorch-reference-summary.json · raw: reports/data/pytorch-reference-*.json и native Mac F32'
        elif name == 'performance-thermal-recheck':
            source = 'Данные: reports/data/thermal-recheck-summary.json · raw: reports/data/diagnostics/iphone-late-f32.json'
        slide(section, title, notes=note, image=name,
              sources=[source])

    def speed(platform, c): return comparisons[platform][c]['medianSpeedup']
    def fastest(platform, candidates=ORDER): return min(candidates, key=lambda c: results[platform][c]['aggregateRTF'])
    best_mac, best_phone = fastest('macOS'), fastest('iOS')
    total = sum(m['n'] for variants in results.values() for m in variants.values())
    slide('Efficient NN · результаты', 'VoiceLab: сколько даёт MLX на Apple Silicon', [
        f'{total:,} измеренных запросов: 90 текстов × 5 проходов × 12 условий.'.replace(',', ' '),
        'Mac и iPhone: MLX F32 / F16 / W8 / W4 и ExecuTorch FP32 / INT8 CPU.',
        f'MLX F32 против ET FP32: {speed("macOS", "mlx32"):.2f}× на Mac, {speed("iOS", "mlx32"):.2f}× на iPhone.',
        'Основной результат — задержка, хвосты распределения, CPU time и память.'
    ], 'Ratios — медианы парных RTF одинаковых текстов. MPS и MLX используют GPU. На iPhone F32 шёл в nominal/fair, поздние варианты — в serious; backend и нагрев не разделены.', cover=True)
    slide('Мотивация', 'Локальному ассистенту нужен быстрый голос', [
        'Ответ локальной LLM можно озвучить прямо на устройстве.',
        'Задержка зависит от длины ответа; одного среднего времени недостаточно.',
        'Память TTS важна для будущего совместного запуска с LLM.',
        'Проверяем, даёт ли меньшая битность полезный выигрыш на реальном железе.'
    ], 'LLM, совместная нагрузка и энергопотребление в этот эксперимент не входят. Основной сценарий — английская речь одним голосом.')
    slide('План работ', 'Собраны приложение, модели и воспроизводимый benchmark', [
        'Интегрированы MLX/Metal и ExecuTorch/XNNPACK в один SwiftUI app.',
        'Экспортированы собственные FP32 / dynamic W8A8 .pte; подготовлен MLX F16.',
        'Корпус расширен с 6 до 90 текстов; добавлены 5 проходов и системные counters.',
        'Собраны исходные JSON, таблицы, графики и автономная HTML/PDF-презентация.'
    ], 'Предыдущая экспертная проверка сохранена в reports/EXPERT_LISTENING.md. В новой серии качество повторно не оценивалось.')
    slide('Эксперимент', 'Шесть конфигураций повторяются на обоих устройствах', table={
        'headers': ['Конфигурация', 'Исполнение', 'Подготовка весов'], 'rows': [
            ['MLX F32', 'Metal GPU', 'original repository bf16: фактически F32'],
            ['MLX F16', 'Metal GPU', 'сохранённая F16-производная original'],
            ['MLX mixed W8 / W4', 'Metal GPU', 'готовые affine-кванты, group size 64'],
            ['ExecuTorch FP32', 'XNNPACK CPU', 'собственный torch.export → .pte'],
            ['ExecuTorch mixed W8A8', 'XNNPACK CPU', 'PT2E dynamic quantization → .pte']
        ]}, notes='Mac17,2: Apple M5, 16 GiB; iPhone18,3: iPhone 17. Release, Xcode 27.2. CPU/GPU — backend акустической модели. Общий G2P имеет MLX BART fallback; его device отдельно не фиксировался. MLX использует Metal, не ANE.')
    slide('Стек', 'Один интерфейс вызывает два независимых engine', [
        'SwiftUI / AVFoundation: ввод текста, выбор модели, звук и экспорт результатов.',
        'MLX Audio Swift v0.1.8; MLX Swift 0.33.0; Metal GPU.',
        'PyTorch 2.14.0, ExecuTorch 1.5.0, TorchAO 0.18.0; XNNPACK CPU.',
        'Наш код: экспорт, app-интеграция, F16-конверсия, corpus runner и анализ.'
    ], 'Акустическая модель CPU исполняется в ExecuTorch. Swift G2P содержит словарь/правила и MLX BART fallback для неизвестных слов; frontend включён в timing. Eager PyTorch / MPS — отдельный baseline.',
          sources=['https://github.com/Neywa-Labs/mlx-audio-swift/tree/df2a2546705f50ca267037702a34cd63aa6e35a6', 'https://github.com/pytorch/executorch/tree/v1.5.0'])
    slide('Модель', 'Kokoro-82M сохраняет общий TTS-сценарий', [
        '82 млн параметров; открытый checkpoint hexgrad/Kokoro-82M, Apache-2.0.',
        'Текст → английский G2P → predictor → длительности → vocoder → waveform.',
        'Общий голос af_heart, speed 1, seed 42, выход 24 kHz.',
        'Для переносимого CPU-графа адаптированы alignment, RNG и операции vocoder.'
    ], 'Kokoro опирается на архитектурные идеи StyleTTS2 / iSTFTNet. Адаптации и разные frontend/chunking входят в сравнение полных реализаций.',
          sources=['https://huggingface.co/hexgrad/Kokoro-82M', 'https://arxiv.org/abs/2306.07691', 'https://arxiv.org/abs/2203.02395'])
    slide('Протокол', '450 запросов на условие позволяют увидеть хвосты', [
        '90 уникальных синтетических английских фраз: по 30 short / medium / long.',
        'Длины: 7, 16–18 и 33–43 слова; темы — ответы и уведомления ассистента.',
        'Пять проходов; одинаковое детерминированное перемешивание на каждом pass.',
        'Новый app-процесс на конфигурацию, 3 warmup, локальные ресурсы, без WAV I/O.'
    ], 'Нет 450 независимых запусков устройства: каждый вариант измерен одним процессом. Порядок конфигураций фиксирован. Пилот Mac, пересёкшийся со сном, исключён; итоговый Mac-прогон защищён от сна/App Nap.',
          sources=['Корпус: data/performance_prompts.json · протокол: docs/PERFORMANCE.md'])
    slide('Метрики', 'Latency и RTF отвечают на разные вопросы', [
        'Latency: текст → все готовые host samples; p50 / p95 / p99 в миллисекундах.',
        'RTF = время синтеза / длительность речи; меньше 1 означает быстрее real time.',
        'CPU time — user + system по потокам; footprint и lifetime peak RSS — отдельно.',
        'Load time включает локальную загрузку, G2P и SHA; streaming TTFA не измеряется.'
    ], 'G2P, alignment, RNG и materialization включены в latency. Загрузка, SHA, проверка waveform, запись файла и playback исключены. Aggregate RTF = сумма времени синтеза / сумма длительностей аудио.')
    slide('Точность', 'Названия 16 / 8 / 4 bit не описывают весь граф', [
        'Original checkpoint с именем bf16 содержит F32-веса — это наш baseline.',
        'F16 получен преобразованием floating tensors и сохранён отдельным safetensors.',
        'MLX W8/W4 квантизуют часть весов: остальные тензоры остаются F32.',
        'ExecuTorch W8A8 имеет другое покрытие; dtype всех активаций не профилировался.'
    ], 'MLX W8 упаковывает веса, соответствующие 16,1% baseline elements. Поэтому от W4 нельзя ожидать четырёхкратного сокращения всей модели.',
          sources=['reports/CHECKPOINT_COMPARISON.md · reports/data/checkpoint-audit.json · reports/data/mlx4-audit.json'])
    for platform, title in [('macOS', 'Mac: точные значения задержки и RTF'), ('iOS', 'iPhone: тот же корпус и шесть конфигураций')]:
        rows = []
        for c in ORDER:
            m = results[platform][c]
            rows.append([LABEL[c], *[f'{m[k]*1000:.0f}' for k in ['latencyP50', 'latencyP95', 'latencyP99']], f'{m["aggregateRTF"]:.4f}', f'{m["footprintP50MiB"]:.0f}'])
        slide('Результаты · ' + platform, title, table={'headers': ['Конфигурация', 'p50, ms', 'p95, ms', 'p99, ms', 'RTF', 'RAM*, MiB'], 'rows': rows},
              notes='N=450 на строку, по 5 измерений каждого из 90 текстов. * RAM = медианный phys_footprint на границах запросов; не peak. CPU и GPU относятся к разным backend.',
              sources=['reports/PERFORMANCE_RESULTS.md · reports/data/performance-summary.csv'])
        if platform == 'iOS': slides[-1]['notes'] += ' F32: nominal/fair; остальные — преимущественно serious.'
    graph('Медиана и p99 показывают обычный и медленный запрос', 'performance-latency', 'Каждая пара столбцов — p50 и p99 по 450 наблюдениям. Более светлый столбец — p99; шкала в секундах. Смешаны три длины, срезы далее.')
    graph(f'MLX F32: {speed("macOS", "mlx32"):.2f}× / {speed("iOS", "mlx32"):.2f}× к CPU baseline', 'performance-paired-speedup', 'Mac / iPhone: медиана 90 отношений median RTF текста. 95% bootstrap — по текстам. На iPhone MLX F32: nominal/fair, CPU: преимущественно serious; отношение смешивает backend и нагрев.')
    graph('RTF нормализует задержку на длину готовой речи', 'performance-rtf', 'Ниже — быстрее. RTF=0,1 означает 10 секунд речи за 1 секунду синтеза. Эти столбцы — перцентили индивидуальных RTF; aggregate RTF в таблицах считается отдельно.')
    graph('Одинаковый текст не гарантирует одинаковую длину речи', 'performance-audio-duration',
          f'F16 к F32: суммарное аудио +{(mac["mlx16"]["audioTotalSeconds"]/mac["mlx32"]["audioTotalSeconds"]-1)*100:.1f}% на Mac, +{(phone["mlx16"]["audioTotalSeconds"]/phone["mlx32"]["audioTotalSeconds"]-1)*100:.1f}% на iPhone. Поэтому latency и RTF могут давать разные выводы. Это измерение длительности, без повторной оценки качества.')
    graph('ECDF показывает всю задержку, включая редкие выбросы', 'performance-ecdf-latency', 'По оси Y — доля запросов, завершившихся к времени X. Кривая левее означает меньшие задержки на выбранном корпусе. Ступени отражают в том числе три группы длины.')
    graph('После нормализации на аудио распределение меняется', 'performance-ecdf-rtf', 'ECDF индивидуального RTF. Различия waveform duration между реализациями учитываются знаменателем; это не оценка качества или одинаковости звучания.')
    graph('Задержку нужно сравнивать отдельно по длине текста', 'performance-length-p50', 'Медиана на 150 наблюдениях каждой длины: 30 текстов × 5 проходов. Такой срез отделяет обычный короткий ответ от длинного сообщения ассистента.')
    graph('p99 длинных ответов определяет ожидание пользователя', 'performance-length-p99', 'На группу длины только N=150: эмпирический p99 зависит примерно от двух самых медленных запросов. Это наблюдение текущей серии, не гарантированный SLO.')
    graph('Размер входа объясняет часть разброса latency', 'performance-latency-vs-length', 'Одна точка — один синтез. X — символы входного текста, не число фонем и не длительность аудио. Корреляция не устанавливает причину выбросов.')
    graph('Меньший формат сравнивается с исходным MLX F32', 'performance-mlx-precision', 'Выше 1 — быстрее; ниже 1 — медленнее. Native Mac: nominal. На iPhone F32 nominal/fair, остальные serious: это последовательный sweep, изолированный эффект битности не установлен.')
    graph('Размер весов и process RAM — разные величины', 'performance-memory', 'Footprint включает учёт памяти процесса, в том числе GPU-ledger; RSS — резидентные страницы. Lifetime peak RSS включает load/warmup. Эти две метрики нельзя вычитать друг из друга.')
    graph('Скорость и footprint показывают практический компромисс', 'performance-memory-speed', 'Левее и ниже — меньше footprint и aggregate RTF; шкалы панелей независимы. Точки характеризуют этот corpus/run. Кратковременный максимум footprint и совместная LLM-нагрузка не измерены.')
    graph('Модель W4 не обязана быть вдвое меньше W8', 'performance-storage', 'Слева — registered tensor payload MLX без voice/cache, справа — compiled PTE (graph + weights). Между панелями разные объекты. Mixed-квантизация оставляет много F32; F16 преобразует все floating weight tensors.')
    graph('GPU-путь меняет загрузку CPU, а не только latency', 'performance-cpu', 'Сумма user+system CPU seconds / сумма audio seconds. Учитываются потоки только этого процесса. GPU time, энергопотребление и расход батареи этим графиком не измеряются.')
    graph('Подготовка модели — отдельная задержка', 'performance-load', 'Один load на конфигурацию; локальные файлы уже подготовлены. Включены SHA и G2P. Это диагностическая величина, без p99 загрузки и без заявления о cold start.')
    graph('Пять проходов проверяют устойчивость результата', 'performance-pass-drift', 'Каждая точка — aggregate RTF отдельного pass по всем 90 текстам. Изменение означает drift в этой серии; его причина требует отдельного эксперимента.')
    graph('На iPhone условия сравнения менялись из-за нагрева', 'performance-thermal', 'Состояние снято после каждого запроса. Начальный MLX F32: nominal/fair; поздние условия — преимущественно serious. Это ограничивает CPU/GPU и precision-сравнение; nominal тоже не гарантирует постоянную частоту.')
    thermal_path = ROOT / 'reports/data/thermal-recheck-summary.json'
    if thermal_path.exists():
        probe = json.loads(thermal_path.read_text())
        graph(f'Поздний F32: наблюдаемое замедление {probe["pairedSlowdown"]["medianSpeedup"]:.2f}×', 'performance-thermal-recheck',
              'Тот же iPhone, те же 90 текстов и SHA F32. Начало: 5 повторов, конец: 1. Это парный диагностический контроль, отдельно от main sweep. Время, thermal state и другие изменения состояния не разделены; причинность не установлена.')
    slide('Вывод · MLX / CPU', 'Насколько MLX лучше — ответ зависит от устройства', [
        f'Mac: F32 MLX / GPU даёт {speed("macOS", "mlx32"):.2f}× по paired RTF к ET FP32 / CPU.',
        f'iPhone: наблюдаемое отношение {speed("iOS", "mlx32"):.2f}×; thermal state различались.',
        f'Footprint MLX / ET: {mac["mlx32"]["footprintP50MiB"]:.0f} / {mac["et32"]["footprintP50MiB"]:.0f} MiB на Mac; {phone["mlx32"]["footprintP50MiB"]:.0f} / {phone["et32"]["footprintP50MiB"]:.0f} MiB на iPhone.',
        f'CPU time / audio: у MLX меньше в {mac["et32"]["cpuSecondsPerAudioSecond"]/mac["mlx32"]["cpuSecondsPerAudioSecond"]:.1f}× на Mac и {phone["et32"]["cpuSecondsPerAudioSecond"]/phone["mlx32"]["cpuSecondsPerAudioSecond"]:.1f}× на iPhone.'
    ], 'Сравниваются полные реализации с разными backend и адаптациями. Чистый вклад framework этими CPU/GPU отношениями не выделяется; для равной F32-битности используется отдельный eager опыт.')
    if thermal_path.exists():
        slides[-1]['bullets'][1] = f'iPhone: GPU/CPU в sweep {speed("iOS", "mlx32"):.2f}×; тот же F32 к концу медленнее в {probe["pairedSlowdown"]["medianSpeedup"]:.2f}×.'
        slides[-1]['notes'] += ' Для iPhone преимущество backend не отделено от изменения состояния устройства.'
    reference_path = ROOT / 'reports/data/pytorch-reference-summary.json'
    if reference_path.exists():
        reference = json.loads(reference_path.read_text())
        rs = reference['summary']
        names = {'mlx32': 'MLX F32 GPU', 'et32': 'ET FP32 CPU', 'ptcpu': 'PyTorch FP32 CPU', 'ptmps': 'PyTorch FP32 MPS'}
        rows = [[names[c], f'{m["latencyP50"]*1000:.0f}', f'{m["latencyP99"]*1000:.0f}', f'{m["aggregateRTF"]:.4f}', f'{m["footprintP50MiB"]:.0f}',
                 f'{reference["pairedMLXVersus"][c]["medianSpeedup"]:.2f}×'] for c, m in rs.items()]
        slide('Mac · исходная PyTorch', 'Равная F32-битность: добавлены eager CPU и MPS',
              table={'headers': ['Конфигурация', 'p50, ms', 'p99, ms', 'RTF', 'RAM*, MiB', 'MLX speedup'], 'rows': rows},
              notes='По 450 запросов. MLX speedup = paired RTF строки / MLX F32. *RAM = медианный endpoint footprint процесса. PyTorch CPU: 4 threads; MPS: штатный real STFT, автоматический CPU fallback отключён. Python / Swift G2P различаются.',
              sources=['reports/PYTORCH_REFERENCE.md · reports/data/pytorch-reference-*.json'])
        ref_title = f'MLX: {reference["pairedMLXVersus"]["ptmps"]["medianSpeedup"]:.2f}× к PyTorch MPS по RTF' if 'ptmps' in rs else 'MLX сравнивается с исходной PyTorch'
        graph(ref_title, 'performance-pytorch-reference',
              'FP32 weights, Mac. MPS* использует upstream disable_complex=True / real STFT. Eager Kokoro не экспортировался. Это полные pipeline с разными frontend / STFT. Aggregate RTF включает первый проход; paired ratio использует медианы текстов.')
        factor = rs['ptmps']['footprintP50MiB'] / rs['mlx32']['footprintP50MiB'] if 'ptmps' in rs else None
        resource_note = 'Footprint включает model, runtime, frontend и cache; их вклад отдельно не профилировался. CPU seconds / audio seconds — работа CPU, не энергия и не GPU time.'
        if 'ptmps' in rs:
            resource_note = f'CPU sec / audio sec: MLX {rs["mlx32"]["cpuSecondsPerAudioSecond"]:.3f}, MPS {rs["ptmps"]["cpuSecondsPerAudioSecond"]:.3f}; здесь MPS лучше. MLX recycled-buffer cache ограничен 128 MiB, MPS — defaults. Footprint включает весь процесс; компоненты RAM и энергия не измерялись.'
        graph(f'MLX: footprint в {factor:.1f}× меньше MPS в этой серии' if factor else 'Память и CPU time дополняют сравнение runtime',
              'performance-pytorch-resources', resource_note)
        graph('Первый проход и повторные запросы имеют разную цену', 'performance-pytorch-pass-drift',
              'Все конфигурации: 3 warmup по одному тексту каждой длины, затем 5 проходов 90 текстов. Изменение RTF по pass наблюдается напрямую; вклад компиляции, кэшей и фоновой нагрузки отдельно не профилировался.')
        extra = sum(v['n'] for k, v in rs.items() if k.startswith('pt'))
        slides[0]['bullets'][-1] = f'Дополнительно {extra} запросов исходной PyTorch FP32: CPU и MPS на Mac.'
        if thermal_path.exists() and 'ptmps' in rs:
            slides[0]['bullets'][2] = f'Mac: MLX / MPS {reference["pairedMLXVersus"]["ptmps"]["medianSpeedup"]:.2f}× по RTF; iPhone: drift F32 {probe["pairedSlowdown"]["medianSpeedup"]:.2f}×.'
    slide('Вывод · битность', 'Меньше бит не означает пропорционально быстрее', [
        'Paired RTF относительно MLX F32; больше 1 — быстрее:',
        'Mac: ' + ' · '.join(f'{LABEL[c]} {within["macOS"][c]["medianSpeedup"]:.2f}×' for c in ['mlx16', 'mlx8', 'mlx4']),
        'iPhone: ' + ' · '.join(f'{LABEL[c]} {within["iOS"][c]["medianSpeedup"]:.2f}×' for c in ['mlx16', 'mlx8', 'mlx4']),
        'Следует выбирать по latency и RAM на целевом устройстве, а не по названию checkpoint.'
    ], 'Ширина весов — один фактор: coverage, kernels и накладные расходы различаются. На iPhone эти ratios смешаны с нагревом и порядком; эффект битности отдельно не установлен.')
    slide('Вывод · CPU', 'INT8 даёт компактную программу, скорость проверяется отдельно', [
        'Размер PTE: 310,3 → 106,6 MiB, сокращение на 65,6%.',
        f'Mac: ET INT8 к FP32 — {speed("macOS", "et8"):.2f}× по paired RTF.',
        f'iPhone: ET INT8 к FP32 — {speed("iOS", "et8"):.2f}× по paired RTF.',
        'Реальный ExecuTorch запуск выполнен на обоих устройствах; требование mobile runtime закрыто.'
    ], 'W8A8 — dynamic mixed quantization. Ранее один эксперт предпочёл FP32 во всех 3 A/B-парах; INT8 имел слышимые артефакты. В этой серии качество повторно не измерялось.')
    if reference_path.exists() and reference.get('pairedETINT8VersusOriginalCPU'):
        slides[-1]['bullets'][-1] = f'На Mac INT8 к исходной eager PyTorch FP32 CPU: {reference["pairedETINT8VersusOriginalCPU"]["medianSpeedup"]:.2f}× по paired RTF.'
        slides[-1]['notes'] += ' PyTorch CPU: 4 threads, ET: стандартный pool; frontend/graph также различаются.'
    slide('Практический выбор', 'Для демо выбираем конфигурацию по измеренному профилю', [
        f'Если приоритет — throughput на Mac: {LABEL[best_mac]} в этой серии.',
        f'iPhone: минимальный RTF {LABEL[best_phone]}, но thermal state условий различались.',
        'Для ограниченной RAM сравниваем footprint; для ожидания пользователя — p99 latency.',
        'Разницу в несколько процентов нужно перепроверить независимыми сессиями.'
    ], 'Это минимальный наблюдавшийся RTF, без доказательства устойчивого лидерства близких вариантов. Следующие шаги: streaming TTFA, совместный LLM, profiler и энергозамеры.')
    slide('Границы вывода', 'Этот benchmark полезен для выбора конфигурации', [
        'Один Mac и один iPhone; один процесс на условие; фиксированный порядок условий.',
        'На iPhone сравнения смешаны с нагревом; пять повторов не равны независимым сессиям.',
        'G2P fallback может использовать MLX; энергия, LLM-конкуренция и streaming TTFA не измерялись.',
        'Следующий строгий опыт: независимые сессии, counterbalanced order и профиль операторов.'
    ], 'Новый корпус синтетический, английский, один голос. Метрики не гарантируют производительность другого языка, голоса, backend, устройства или версии библиотек.')
    slide('Воспроизводимость', 'Все числа восстанавливаются из сохранённых JSON', [
        'Сборка Mac: bash scripts/mlx_mac.sh; ресурсы CPU — scripts/install_et_assets.sh.',
        'Замеры: python3 scripts/performance_matrix.py mac | ios --device NAME.',
        'Анализ: scripts/analyze_performance.py; исходные сессии в reports/data/.',
        'Презентация: build_performance_deck.py → build_html_slides.py → render_html_slides.py.'
    ], 'Полные команды, фиксированные зависимости, подготовка F16 и iPhone cache: README.md / docs/PERFORMANCE.md. В timing нет сетевого скачивания.', sources=[REPO])
    slide('Приложение · ExecuTorch', 'Экспорт разделяет predictor и vocoder', [
        'Kokoro eager → exportable graph; duration alignment и noise — host-side Swift.',
        'Два метода PTE: predict → duration / features; vocode → waveform.',
        'XNNPACK делегирует поддержанные узлы; portable kernels выполняют остальные.',
        'Manifest фиксирует source revision, SHA, shape bounds и runtime version.'
    ], 'Dynamic W8A8 применён к поддерживаемым Linear/Conv; часть recurrent/embedding/style операций остаётся FP32. Это самостоятельная инженерная адаптация открытой модели.',
          sources=['Код: executorch/voicelab_et/export.py · apple/VoiceLab/ETKokoro.swift · docs/EXECUTORCH.md'])
    slide('Приложение · статистика', 'Перцентили и интервалы имеют явное определение', [
        'p(q): линейная интерполяция сортированного ряда при h=(N−1)×q.',
        'Speedup текста = median RTF baseline / median RTF candidate.',
        'Итоговый speedup = медиана 90 парных отношений; 5 000 bootstrap resamples.',
        '95% интервал описывает вариацию по текстам этого корпуса.'
    ], 'Нельзя трактовать интервал как неопределённость по устройствам или независимым сессиям. Неуспешные provisioning/locked-device попытки не входят в latency; их журналы сохранены отдельно.')
    slide('Приложение · источники', 'Код, версии и данные позволяют проверить выводы', [
        'Kokoro: checkpoint hexgrad/Kokoro-82M; architecture references StyleTTS2 / iSTFTNet.',
        'MLX Audio Swift: закреплённый commit; MLX Swift 0.33.0.',
        'ExecuTorch 1.5.0 / TorchAO 0.18.0; pinned exporter lock и Swift Package.resolved.',
        'Первичные результаты: performance-*.json, summary JSON/CSV; обзор статей — docs/PAPERS.md.'
    ], 'Подробные версии и SHA: reports/data/performance-build-info.json, checkpoint-audit.json, mlx4-audit.json, executorch-bundle-manifest.json. Историческая проверка качества оставлена в отдельном отчёте.',
          sources=[REPO, 'https://github.com/ml-explore/mlx', 'https://github.com/pytorch/executorch', 'https://huggingface.co/hexgrad/Kokoro-82M'])
    output.write_text(json.dumps(slides, ensure_ascii=False, indent=2) + '\n')
    print(f'{len(slides)} slides from {total} measured requests: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=ROOT / 'reports/data/performance-summary.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'slides/content.json')
    args = parser.parse_args()
    build(args.summary, args.output)
