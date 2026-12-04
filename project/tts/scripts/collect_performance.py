"""Copy completed matrix reports and provenance into a portable folder (run on Mac)."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, default=ROOT / 'artifacts/performance-export')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    provenance = {'sourceSnapshotScope': 'Working-tree files at collection, not a binary build receipt; measured binary hashes are in performance-build-info.json',
                  'indexes': {}, 'reports': [], 'sourceSHA256': {}}
    seen = set()
    for index in args.index:
        jobs = json.loads(index.read_text())
        provenance['indexes'][str(index)] = jobs
        for job in jobs:
            if job['exitCode'] or not job['report']: continue
            key = job['platform'] + '-' + job['preset']
            if key in seen: raise ValueError('Select only one successful session per condition: ' + key)
            seen.add(key)
            source = ROOT / job['report']
            report = json.loads(source.read_text())
            expected = report['benchmark']['uniquePrompts'] * report['benchmark']['repeats']
            rows = [r for r in report['measurements'] if not r['warmup']]
            if len(rows) != expected: raise ValueError('Incomplete successful report: ' + str(source))
            target = args.output / (key + '.json')
            shutil.copyfile(source, target)
            provenance['reports'].append({'file': target.name, 'sessionID': report['sessionID'],
                'sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'job': job})
    for path in [*sorted((ROOT / 'apple/VoiceLab').glob('*.swift')), ROOT / 'apple/project.yml',
                 ROOT / 'apple/Dependencies/Package.resolved', ROOT / 'data/performance_prompts.json']:
        provenance['sourceSHA256'][str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    (args.output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    print(f'{len(seen)} completed conditions copied to {args.output}')


if __name__ == '__main__': main()
