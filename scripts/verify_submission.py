"""Restore bundled SCREEN data, rerun the pipeline, and check reference results."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

SOURCE = '246d3d365d5898f6fdf5240264215e49b082d743'

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=Path('data/processed/screen/verified'))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root)
    package_manifest = root / 'PACKAGE-MANIFEST.json'
    if package_manifest.exists():
        for name, expected in json.loads(package_manifest.read_text(encoding='utf-8'))['files'].items():
            path = root / name
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected['sha256']:
                raise RuntimeError(f'Package integrity check failed: {name}')
        print('Package file hashes: passed', flush=True)
    run = args.run_dir.resolve()
    if run.exists() and any(run.iterdir()):
        parser.error('Choose a new, empty --run-dir; existing results are never overwritten.')
    run.mkdir(parents=True, exist_ok=True)
    logs = run / 'logs'
    logs.mkdir()
    env = os.environ.copy()
    # Verified against the committed baseline. Set before NumPy loads in each child.
    env['NPY_DISABLE_CPU_FEATURES'] = 'X86_V3'
    def execute(command, name):
        with (logs / (name + '.txt')).open('w', encoding='utf-8') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        if result.returncode:
            raise RuntimeError(f'{name} failed: see {logs / (name + ".txt")}')
        print(name + ': passed', flush=True)
    source = root / 'data/raw/screen-source'
    if not source.exists():
        bundle = root / 'data/raw/screen-source.bundle'
        if not bundle.exists():
            raise FileNotFoundError('Obtain the pinned dataset as described in README.md.')
        execute(['git', 'clone', str(bundle), str(source)], 'restore-dataset')
        execute(['git', '-C', str(source), 'checkout', SOURCE], 'pin-dataset')
    execute([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], 'tests')
    for module in ['src.data.preprocess', 'src.sentiment.baseline', 'src.analysis.temporal',
                   'src.analysis.story_trends', 'src.topics.baseline', 'src.topics.prepare_pilot']:
        execute([sys.executable, '-m', module, '--run-dir', str(run)], module)
    checks = {}
    def check(name, condition):
        checks[name] = bool(condition)
    def read(path):
        return json.loads(path.read_text(encoding='utf-8'))
    def lf(path):
        return path.read_bytes().replace(b'\r\n', b'\n')
    ref = root / 'results/story_level'
    for folder, reference, names in [
        ('data', ref/'data', ['split_manifest.csv', 'excluded_records.csv']),
        ('temporal', root/'results/temporal', ['month_sentiment.csv', 'quarter_sentiment.csv']),
        ('story_trends', ref/'temporal', ['month_comparison.csv','quarter_comparison.csv',
                                        'month_comparison.svg','quarter_comparison.svg'])]:
        for name in names:
            check(folder+'/'+name, lf(run/folder/name) == lf(reference/name))
    actual = read(run/'data/preprocessing.json')
    expected = read(ref/'data/preprocessing.json')
    for key in expected:
        if key not in ('dataset_sha256','review_manifest_sha256'):
            check('preprocessing/'+key, actual[key] == expected[key])
    check('dataset LF-normalized hash', hashlib.sha256(lf(run/'processed/articles.jsonl')).hexdigest() == expected['dataset_sha256'])
    check('review manifest LF-normalized hash', hashlib.sha256(lf(root/'annotations/review_manifest.csv')).hexdigest() == expected['review_manifest_sha256'])
    metrics = read(run/'sentiment/metrics.json')
    reference_metrics = read(ref/'sentiment/metrics.json')
    for key in reference_metrics:
        if key not in ('run_utc', 'dataset_sha256'):
            check('sentiment/'+key, metrics[key] == reference_metrics[key])
    def predictions(path):
        return {(r['doc_id'],r['model']):(r['split'],r['reference'],r['prediction'])
                for r in (json.loads(line) for line in path.read_text(encoding='utf-8').splitlines())}
    check('all sentiment prediction labels', predictions(run/'sentiment/predictions.jsonl') == predictions(ref/'sentiment/predictions.jsonl'))
    topics = read(run/'topics/exploration.json')
    check('topic training texts', topics['unique_training_texts'] == 261)
    for topic, count in [('Policy/Lawsuits/Bans',161),('School/Education',149),('Addiction/Overuse',134)]:
        check('topic cues/'+topic, topics['keyword_candidate_counts_not_prevalence'][topic] == count)
    check('topics remain exploratory', topics['macro_f1'] is None and topics['held_out_texts_used'] == 0)
    rows = list(csv.DictReader((run/'story_trends/quarter_comparison.csv').open(encoding='utf-8', newline='')))
    summary = {'passed': all(checks.values()), 'checks': checks,
               'python': platform.python_version(), 'platform': platform.platform(),
               'environment': {'NPY_DISABLE_CPU_FEATURES': env['NPY_DISABLE_CPU_FEATURES']},
               'versions': {x:importlib.metadata.version(x) for x in ['numpy','scikit-learn','scipy','pandas','matplotlib','joblib']},
               'source_commit': SOURCE, 'test_evaluations': metrics['evaluations']['test'],
               'quarter_rows_checked': len(rows),
               'scope': 'Computational verification only; final report/course format and slides require team review.'}
    (run/'verification.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    failed = [k for k,v in checks.items() if not v]
    print(f'{len(checks)-len(failed)}/{len(checks)} reference checks passed; details: {run / "verification.json"}')
    if failed:
        print('FAILED: '+', '.join(failed))
        return 1
    return 0

if __name__ == '__main__':
    sys.exit(main())
