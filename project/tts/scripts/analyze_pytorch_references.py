"""Compare complete original eager CPU/MPS references with the native F32 paths."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from analyze_performance import metrics, paired, save

ROOT = Path(__file__).resolve().parents[1]
LABELS = {'mlx32': 'MLX F32 GPU', 'et32': 'ET FP32 CPU', 'ptcpu': 'PyTorch FP32 CPU', 'ptmps': 'PyTorch FP32 MPS*'}
COLORS = {'mlx32': '#245b91', 'et32': '#855099', 'ptcpu': '#cc6d32', 'ptmps': '#25967a'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reports', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports')
    args = parser.parse_args()
    expected = {p['id']: p['text'] for p in json.loads((ROOT / 'data/performance_prompts.json').read_text())}
    corpus_sha = hashlib.sha256((ROOT / 'data/performance_prompts.json').read_bytes()).hexdigest()
    groups, details = {}, {}
    for key in ['mlx32', 'et32']:
        d = json.loads((args.output / f'data/performance-macOS-{key}.json').read_text())
        groups[key] = [r for r in d['measurements'] if not r['warmup']]
    for path in args.reports:
        d = json.loads(path.read_text())
        if d.get('schemaVersion') != 3 or d['benchmark']['corpusSHA256'] != corpus_sha:
            raise ValueError('Incorrect reference schema/corpus')
        rows = [r for r in d['measurements'] if not r['warmup']]
        if len(rows) != 450 or Counter(r['promptID'] for r in rows) != Counter({p: 5 for p in expected}):
            raise ValueError('Require complete 90 × 5 original reference')
        if any(expected[r['promptID']] != r['text'] or r['audioSaved'] for r in rows):
            raise ValueError('Changed corpus or WAV policy')
        model = rows[0]['model']
        if model['runtime'] != 'PyTorch' or model['precision'] != 'fp32':
            raise ValueError('Only eager FP32 CPU / MPS references are compared')
        key = 'ptmps' if model['backend'].startswith('MPS') else 'ptcpu'
        if key in groups: raise ValueError('Duplicate reference')
        groups[key] = rows
        details[key] = {'model': model, 'sessionID': d['sessionID']}
        target = args.output / f'data/pytorch-reference-{key}.json'
        if path.resolve() != target.resolve(): shutil.copyfile(path, target)
    stats = {key: {**metrics(rows), 'byPass': {str(p): metrics([r for r in rows if r['performance']['context']['pass'] == p])
                                             for p in range(5)}} for key, rows in groups.items()}
    comparisons = {key: paired(groups[key], groups['mlx32']) for key in groups}
    int8_report = json.loads((args.output / 'data/performance-macOS-et8.json').read_text())
    int8_rows = [r for r in int8_report['measurements'] if not r['warmup']]
    cpu_acceleration = paired(groups['ptcpu'], int8_rows) if 'ptcpu' in groups else None
    result = {'scope': 'Mac whole TTS pipelines, same 90 texts × 5; Python Misaki vs Swift frontend; FP32 weights',
              'summary': stats, 'references': details, 'pairedMLXVersus': comparisons,
              'pairedETINT8VersusOriginalCPU': cpu_acceleration,
              'caveat': 'MPS uses upstream disable_complex real STFT; CPU original complex STFT; PyTorch CPU threads=4; ET pool default. No isolated framework attribution.'}
    (args.output / 'data/pytorch-reference-summary.json').write_text(json.dumps(result, indent=2) + '\n')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'svg.fonttype': 'path',
                         'axes.spines.top': False, 'axes.spines.right': False})
    keys = [k for k in LABELS if k in stats]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    x = np.arange(len(keys))
    for shift, field, alpha in [(-.19, 'latencyP50', 1), (.19, 'latencyP99', .45)]:
        axes[0].bar(x + shift, [stats[k][field] for k in keys], .36, color=[COLORS[k] for k in keys], alpha=alpha, label=field.removeprefix('latency'))
    axes[0].set_ylabel('Text-to-host latency (s)'); axes[0].legend(); axes[0].set_title('Mac · 450 requests per condition')
    axes[1].bar(x, [stats[k]['aggregateRTF'] for k in keys], color=[COLORS[k] for k in keys])
    axes[1].set_ylabel('Aggregate RTF (lower is better)'); axes[1].set_title('FP32 · different pipeline implementations')
    for ax in axes:
        ax.set_xticks(x, [LABELS[k] for k in keys], rotation=20, ha='right'); ax.grid(axis='y', alpha=.2)
    save(fig, 'performance-pytorch-reference', args.output / 'figures')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    for ax, field, label in [(axes[0], 'footprintP50MiB', 'Median endpoint process footprint (MiB)'),
                              (axes[1], 'cpuSecondsPerAudioSecond', 'Process CPU seconds / audio second')]:
        ax.bar(x, [stats[k][field] for k in keys], color=[COLORS[k] for k in keys])
        ax.set_xticks(x, [LABELS[k] for k in keys], rotation=20, ha='right')
        ax.set_ylabel(label); ax.grid(axis='y', alpha=.2)
    axes[0].set_title('Whole process footprint')
    axes[1].set_title('CPU work (not energy)')
    save(fig, 'performance-pytorch-resources', args.output / 'figures')
    fig, ax = plt.subplots(figsize=(14, 5), constrained_layout=True)
    for key in keys:
        values = [stats[key]['byPass'][str(p)]['aggregateRTF'] for p in range(5)]
        ax.plot(range(1, 6), values, '.-', label=LABELS[key], color=COLORS[key], lw=2, ms=9)
    ax.set_xlabel('Pass through the same 90 texts'); ax.set_ylabel('Aggregate RTF (lower is better)')
    ax.set_xticks(range(1, 6)); ax.set_title('Mac FP32 · three warmup texts before pass 1'); ax.legend(); ax.grid(alpha=.2)
    save(fig, 'performance-pytorch-pass-drift', args.output / 'figures')
    lines = ['# Mac: исходная eager PyTorch CPU / MPS и native F32', '',
             'Общий корпус: 90 фраз × 5, голос af_heart, speed 1, seed 42. Модель PyTorch не экспортировалась и не квантизовалась.', '',
             '| Configuration | N | p50, ms | p99, ms | RTF | Footprint p50, MiB | MLX paired speedup vs row |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for key in keys:
        m = stats[key]
        lines.append(f"| {LABELS[key]} | {m['n']} | {m['latencyP50']*1000:.0f} | {m['latencyP99']*1000:.0f} | {m['aggregateRTF']:.4f} | {m['footprintP50MiB']:.0f} | {comparisons[key]['medianSpeedup']:.2f}× |")
    if 'ptmps' in stats:
        a, b = stats['mlx32'], stats['ptmps']
        lines += ['', '## Что даёт MLX относительно MPS в этой серии', '',
                  f"- Paired median RTF speedup: {comparisons['ptmps']['medianSpeedup']:.3f}×. Aggregate RTF {a['aggregateRTF']:.4f} против {b['aggregateRTF']:.4f} включает дорогой первый проход MPS; это другая агрегация.",
                  f"- p99 latency ниже на {(1-a['latencyP99']/b['latencyP99'])*100:.1f}%; median endpoint footprint меньше в {b['footprintP50MiB']/a['footprintP50MiB']:.2f}×.",
                  f"- CPU time / audio second: MLX {a['cpuSecondsPerAudioSecond']:.4f}, MPS {b['cpuSecondsPerAudioSecond']:.4f}. У MPS меньше CPU work; энергия GPU не измерялась. MLX не лидирует по каждой метрике."]
    lines += ['', '## Проходы корпуса', '', '| Configuration | Pass 1 RTF | Pass 2 | Pass 3 | Pass 4 | Pass 5 |', '|---|---:|---:|---:|---:|---:|']
    for key in keys:
        lines.append('| ' + LABELS[key] + ' | ' + ' | '.join(f"{stats[key]['byPass'][str(p)]['aggregateRTF']:.4f}" for p in range(5)) + ' |')
    if cpu_acceleration:
        lines += ['', f"Дополнительно на Mac: ExecuTorch mixed INT8 CPU даёт {cpu_acceleration['medianSpeedup']:.3f}× по paired RTF относительно исходной eager PyTorch FP32 CPU. Это включает различия graph/frontend/threadpool и не доказывает сохранения качества."]
    lines += ['', 'MPS* использует штатный `disable_complex=True` Kokoro: real STFT вместо complex STFT. CPU оставлен с исходным complex STFT. Автоматический MPS CPU fallback отключён.',
              'Python KPipeline/Misaki отличается от Swift G2P; одинаковый seed не означает одинаковый RNG/выход. Это сравнение полных реализаций, не чистый эффект framework.',
              'В PyTorch reset seed выполняется перед таймером, генерация noise — внутри; в Swift reset seed также входит в timing. Память относится ко всему процессу, включая Python/runtime/frontend/cache; компоненты отдельно не профилировались.',
              'MLX app ограничивает recycled-buffer cache 128 MiB (не всю GPU-память); PyTorch MPS использует стандартную cache policy. Разница footprint включает эту настройку, поэтому не приписывается только framework.',
              'PyTorch CPU: 4 intra-op / 1 inter-op threads; ExecuTorch: стандартный pool. Нативная main-матрица и этот eager baseline запущены последовательно на Mac.',
              'MPS/CPU original checkpoint, SHA, версия PyTorch и параметры сохранены в raw JSON; полное Python environment — pytorch-reference-environment.txt.', '']
    (args.output / 'PYTORCH_REFERENCE.md').write_text('\n'.join(lines))
    print(args.output / 'PYTORCH_REFERENCE.md')


if __name__ == '__main__': main()
