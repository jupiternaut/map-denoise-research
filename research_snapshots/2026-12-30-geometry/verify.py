"""Reconcile the published tables. Python 3.9+, no data downloads."""
import csv
import hashlib
import math
from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parent
SCALE = '20261230T004412Z-geometry-scale-codex'
TRACE = '20261230T005626Z-geometry-trace-codex'
VIEWS = '20261230T011516Z-geometry-witnesses-codex'


def check(actual, expected):
    if actual != expected:
        raise ValueError(f'{actual} != {expected}')


def rows(run, table):
    with (ROOT / 'data' / run / table).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def aggregate(run, table, fields, **selection):
    """Check both group totals against individual scenes before combining."""
    totals = []
    scenes = set()
    for group, count in [('six', 6), ('nine', 9)]:
        data = [r for r in rows(run, f'{group}_{table}.csv')
                if all(r[k] == v for k, v in selection.items())]
        parts = [r for r in data if r['scene'] != 'all']
        check(len(parts), count)
        scenes.update(r['scene'] for r in parts)
        summary, = [r for r in data if r['scene'] == 'all']
        subtotal = [sum(int(r[k]) for r in parts) for k in fields.split()]
        check(subtotal, [int(summary[k]) for k in fields.split()])
        totals.append(subtotal)
    check(len(scenes), 15)
    return tuple(map(sum, zip(*totals)))


def main():
    if not __debug__:
        raise SystemExit('Run without -O to enable the finite grid assertions')
    files = (ROOT / 'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for line in files:
        digest, name = line.split('  ', 1)
        check(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), digest)
    check(len(list((ROOT / 'reports').glob('*/REPORT.md'))), 61)
    print('Verified', len(files), 'files and 61 reports')

    same, = aggregate(SCALE, 'fixed_oracle', 'immovable', name='all', d='5')
    causes = aggregate(TRACE, 'fixed_causes', 'n blocked empty nohit rank gate stored legal alt',
                       name='causes')
    check(same, 2027)
    check(causes, (same, 216, 0, 644, 929, 238, 1320, 1167, 2027))
    check(sum(causes[1:6]), same)
    print('41-42 | unchanged, stored hit, eligible hit:', same, *causes[6:8])

    def cuts(name, subset):
        return aggregate(VIEWS, 'fixed_cuts', 'n possible top mean robust', name=name, subset=subset)

    for label, expected in [('photo', (185, 139, 96)), ('depth', (243, 150, 63)),
                            ('joint', (189, 120, 70))]:
        result = cuts('old19_' + label, 'rank')
        check(result, (929, 929, *expected))
        print('43 | rank errors, available, top, mean, robust:', label, result)
    check(cuts('old19_joint', 'gate')[-1], 54)
    check(cuts('rays_joint', 'weak'), (226, 226, 13, 9, 6))
    check(cuts('layers_joint', 'weak'), (226, 1, 0, 0, 0))
    method = 'old19_joint_robust'
    for mode, pair in [('fixed', (2247, 3277)), ('full', (3210, 4240))]:
        table = mode + '_scores'
        before, = aggregate(VIEWS, table, 'bad', name='C')
        after, healed, added = aggregate(VIEWS, table, 'bad recover newbad_C', name=method)
        check((before, after), pair)
        check(before - healed + added, after)
        print('43 |', mode, before, '-', healed, '+', added, '=', after)
    check(aggregate(VIEWS, 'fixed_scores', 'n edits blind recover direct_C newbad_C lost_C',
                    name=method), (36554, 3750, 1023, 124, 60, 1154, 1229))
    matched = [r for r in rows(VIEWS, 'matched.csv') if r['name'] == 'old19_joint']
    check(len(matched), 15)
    check(sum(int(r['net']) for r in matched), -1030)
    check(round(math.fsum(float(r['rand']) for r in matched), 2), -917.63)
    runpy.run_path(str(ROOT / 'src' / VIEWS / 'theory.py'))


if __name__ == '__main__':
    main()
