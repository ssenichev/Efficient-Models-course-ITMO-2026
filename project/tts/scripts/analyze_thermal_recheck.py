"""Analyze the late iPhone F32 diagnostic without mixing it into the main sweep."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from analyze_performance import metrics, paired, save

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('late', type=Path)
    parser.add_argument('--baseline', type=Path, default=ROOT / 'reports/data/performance-iOS-mlx32.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'reports')
    args = parser.parse_args()
    early, late = [json.loads(p.read_text()) for p in [args.baseline, args.late]]
    if early['hardware'] != late['hardware'] or early['benchmark']['corpusSHA256'] != late['benchmark']['corpusSHA256']:
        raise ValueError('Recheck requires identical hardware and corpus')
    a, b = [[r for r in d['measurements'] if not r['warmup']] for d in [early, late]]
    if len(a) != 450 or len(b) != 90 or len({r['promptID'] for r in b}) != 90:
        raise ValueError('Require 450 early / 90 late observations')
    if a[0]['model']['artifactSHA256'] != b[0]['model']['artifactSHA256']:
        raise ValueError('Checkpoint changed')
    ma, mb = metrics(a), metrics(b)
    slowdown = paired(b, a)  # late RTF / early RTF, matched on text/voice/seed/speed.
    summary = {'scope': 'Diagnostic repeat after the fixed-order iPhone sweep, not a main condition',
               'earlySession': early['sessionID'], 'lateSession': late['sessionID'], 'early': ma, 'late': mb,
               'pairedSlowdown': slowdown, 'artifactSHA256': a[0]['model']['artifactSHA256'],
               'caveat': 'Time/order/thermal state covary; observed drift does not isolate a thermal cause. Late app build only changed display/metadata strings/version.'}
    target = args.output / 'data/diagnostics/iphone-late-f32.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    if args.late.resolve() != target.resolve(): shutil.copyfile(args.late, target)
    (args.output / 'data/thermal-recheck-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12, 'svg.fonttype': 'path',
                         'axes.spines.top': False, 'axes.spines.right': False})
    def by_prompt(rows):
        result = defaultdict(list)
        for r in rows: result[r['promptID']].append(r)
        return result
    left, right = by_prompt(a), by_prompt(b)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    colors = {'short': '#245b91', 'medium': '#25967a', 'long': '#cc6d32'}
    for bucket, color in colors.items():
        ids = [p for p in left if left[p][0]['performance']['context']['bucket'] == bucket]
        axes[0].scatter([statistics.median(r['synthesisSeconds']/r['audioSeconds'] for r in left[p]) for p in ids],
                        [right[p][0]['synthesisSeconds']/right[p][0]['audioSeconds'] for p in ids], label=bucket, color=color, s=35)
    bounds = [min(axes[0].get_xlim()[0], axes[0].get_ylim()[0]), max(axes[0].get_xlim()[1], axes[0].get_ylim()[1])]
    axes[0].plot(bounds, bounds, '--', color='black', lw=1, label='equal RTF')
    axes[0].set_xlabel('Initial F32: per-text median RTF (5 repeats)')
    axes[0].set_ylabel('Late F32: per-text RTF (1 repeat)'); axes[0].legend(fontsize=10)
    axes[0].set_title('Same 90 texts · same F32 artifact SHA'); axes[0].grid(alpha=.2)
    axes[1].bar([0, 1], [ma['aggregateRTF'], mb['aggregateRTF']], color=['#245b91', '#cc6d32'])
    axes[1].set_xticks([0, 1], ['Initial F32\n450 requests', 'Late F32\n90 requests'])
    axes[1].set_ylabel('Aggregate RTF'); axes[1].set_title('Observed drift · not isolated thermal causality')
    axes[1].grid(axis='y', alpha=.2)
    save(fig, 'performance-thermal-recheck', args.output / 'figures')
    lines = ['# iPhone: поздний контроль исходного F32', '',
             f"Те же 90 текстов, artifact SHA `{summary['artifactSHA256']}`. Основная серия и этот контроль не объединяются.", '',
             '| Phase | N | p50, ms | p99, ms | RTF | Thermal after |', '|---|---:|---:|---:|---:|---|']
    for name, m in [('initial', ma), ('late', mb)]:
        lines.append(f"| {name} | {m['n']} | {m['latencyP50']*1000:.0f} | {m['latencyP99']*1000:.0f} | {m['aggregateRTF']:.4f} | {m['thermalAfter']} |")
    lines += ['', f"Медианное парное замедление по RTF: {slowdown['medianSpeedup']:.3f}×; corpus bootstrap 95% {slowdown['corpusBootstrap95']}.",
              'Начальный F32 был nominal/fair, поздние условия основного sweep — serious. Контроль показывает изменение той же конфигурации во времени; нагрев, порядок и иные изменения состояния не разделены.',
              'Поэтому сравнения iPhone между backend / bits нельзя представлять как изолированный эффект backend / precision. Для этого нужны охлаждение, независимые сессии и сбалансированный порядок.',
              'N=90 позднего контроля недостаточно для устойчивого p99; основной вывод основан на парных RTF. Финальная сборка меняла только display/metadata strings и version; acoustic inference/timing не менялись.', '']
    (args.output / 'THERMAL_RECHECK.md').write_text('\n'.join(lines))
    print(args.output / 'THERMAL_RECHECK.md')


if __name__ == '__main__': main()
