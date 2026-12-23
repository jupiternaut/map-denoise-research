"""Check public outcome counts and contrasts. Python 3.9+ standard library only."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1] / 'research_snapshots/2026-12-23-depth-completion'
DATA = BASE / 'data'


def check(value, label):
    if not value:
        raise ValueError(label)


def read_json(name):
    return json.loads((DATA / name).read_bytes())


def check_early():
    groups = defaultdict(dict)
    with (DATA / 'early.csv').open(encoding='utf-8', newline='') as f:
        for row in csv.DictReader(f):
            group = groups[row['cohort']]
            key = row['scan'], row['query']
            check(key not in group, ('duplicate', row['cohort'], key))
            group[key] = row
    expected = {
        'ray114': (114, 5, 3), 'target50': (50, 0, 2), 'extra101': (101, 0, 4),
        'views111': (111, 10, 11), 'light80': (80, 0, 18), 'geo80': (80, 18, 17),
        'geo3450': (3450, 2585, 2640), 'first80': (80, 19, 0), 'first650': (650, 429, 432)
    }
    check(set(groups) == set(expected), 'historical cohorts')
    for name, group in groups.items():
        result = (len(group), *(sum(v[key] == 'G' for v in group.values()) for key in 'ab'))
        check(result == expected[name], (name, result))
        print(name, 'rows/good A/good B', result)

    def keys(name, tag):
        return {k for k, v in groups[name].items() if v['diagnostic'] == tag}

    check([len(keys('ray114', t)) for t in ('outside', 'weak', 'supported')] == [50, 50, 14], '114 split')
    check(keys('ray114', 'weak') == set(groups['target50']), 'weak to 50')
    x, y = keys('target50', '0'), keys('extra101', '0')
    check(len(x) == 35 and len(y) == 76 and x | y == set(groups['views111']), '35 + 76')
    check(all(v['b'] != 'G' for tag in ('target50', 'extra101')
              for v in groups[tag].values() if v['diagnostic'] == '0'), 'zero votes')
    check(keys('views111', '0') == set(groups['light80']) == set(groups['geo80'])
          == set(groups['first80']), 'same 80')
    for group, counts in [('views111', [31, 25, 18]), ('light80', [55, 44, 25])]:
        check([sum(int(v['diagnostic']) >= i for v in groups[group].values())
               for i in [1, 2, 3]] == counts, group)
    check([len(keys('first80', k)) for k in ['outside', 'edge', 'unknown', 'eligible']]
          == [70, 1, 2, 7], '80 foreground audit')
    check(sum(v['a'] == 'G' for v in groups['first80'].values() if v['diagnostic'] == 'outside') == 18, 'background hits')
    check(sum(v['a'] == '-' and v['b'] == 'G' for v in groups['first650'].values()) == 1, 'first650 fills')


def summarize(stage):
    counts = defaultdict(Counter)
    pairs = defaultdict(Counter)
    scans = set()
    with (DATA / (stage + '.csv')).open(encoding='ascii', newline='') as f:
        rows = csv.reader(f)
        methods = next(rows)[2].split('|')
        for scan, flags, outcomes, n in rows:
            n, flags = int(n), int(flags)
            check(n > 0 and len(outcomes) == len(methods) and set(outcomes) <= set('GMB-'), 'invalid cell')
            scans.add(int(scan))
            result = dict(zip(methods, outcomes))
            check(not (flags & 8) or flags & 4, 'correct selected candidate must exist')
            masks = {'all': True, 'single': flags & 1, 'seven': flags & 2,
                     'both': (flags & 3) == 3, 'oracle7': (flags & 6) == 6,
                     'empty7': (flags & 2) and result['hit'] == '-'}
            for tag, include in masks.items():
                if not include:
                    continue
                c = counts[tag]
                c['rows'] += n
                if flags & 8:
                    c['chosen'] += n
                for a, outcome in result.items():
                    c[a, outcome] += n
                pairs[tag][result['review'], result[methods[-1]]] += n
    meta = read_json('runs.json')
    ref = meta['main' if stage == 'main' else 'review']
    check(scans == set(ref['test']), 'scene list')
    check(ref['sealed_utc'] < ref['evaluation_utc'], 'seal timing')
    splits = meta['review']['splits']
    dev = splits['A'] + splits['B'] + splits['C'] if stage == 'review' else (
        meta[stage].get('training', meta[stage].get('trained')) + meta[stage].get('calibration'))
    check(not scans.intersection(dev) and len(dev) == len(set(dev)), 'split overlap')

    def stats(tag, method):
        c = counts[tag]
        return tuple([c['rows']] + [c[method, v] for v in 'GB-'])

    for tag in ['all', 'single', 'seven', 'both', 'empty7', 'oracle7']:
        print(stage, tag, 'N/G/B/empty', {a: stats(tag, a) for a in methods})
    return counts, pairs, stats


def check_ranks(stage, counts):
    report = read_json(stage + '_ranking.json')
    gates = report['gates']
    summaries = defaultdict(Counter)
    for blocked, loss, status, n in gates:
        name = [['accepted', 'only_risk'], ['only_info', 'both']][blocked][loss]
        summaries[name]['rows'] += n
        summaries[name][status] += n
    for name, c in summaries.items():
        check([c['rows'], c['G'], c['B']] == read_json('diagnosis.json')[stage][name], (stage, name))
    empty = counts['empty7']
    check(summaries['accepted']['rows'] == empty['rows'] - empty['risk', '-'], 'gate coverage')
    check(summaries['accepted']['G'] == empty['risk', 'G'], 'gate correctness')
    total = empty['rows']
    k = total - empty['review', '-']
    for budget in [k, total // 10, total // 4, total // 2]:
        result = {}
        for method, ordered in report['order'].items():
            check(len(ordered) == total and set(ordered) <= set('GMB'), 'rank length')
            top = ordered[:budget]
            result[method] = (top.count('G'), top.count('B'))
        print(stage, 'equal writes', budget, 'G/B', result)
        if budget == k:
            target = (371, (16, 269), (41, 238)) if stage == 'bridge' else (34, (18, 5), (19, 10))
            check((k, result['review'], result['risk']) == target, 'same count check')


def run():
    manifest = json.loads(Path(__file__).with_name('DTU_DEPTH_20261223_MANIFEST.json').read_bytes())
    for name, digest in manifest['sha256'].items():
        path = Path(__file__).resolve().parents[1] / name
        data = path.read_bytes().replace(b'\r\n', b'\n')
        check(hashlib.sha256(data).hexdigest() == digest, 'hash mismatch ' + name)
    check_early()
    review, _, prev = summarize('review')
    back, _, bridge = summarize('bridge')
    current, pairs, new = summarize('main')
    for group in review:
        check(all(prev(group, a) == bridge(group, a) for a in ['hit', 'plain', 'review']), 'old models changed')
    check(prev('seven', 'review') == (1841, 87, 638, 945), 'previous exam')
    check(prev('oracle7', 'review') == (615, 79, 115, 343), 'previous 615')
    check(bridge('oracle7', 'risk') == (615, 62, 66, 442), 'replay 615')
    check(review['oracle7']['chosen'] == 178 and back['oracle7']['chosen'] == 167, 'candidate selection')
    check(new('all', 'risk') == (25321, 20211, 660, 542), 'all')
    check(new('seven', 'risk') == (786, 76, 288, 381), 'seven')
    check(new('empty7', 'risk') == (385, 4, 0, 381), 'empty')
    for tag, expected in [('all', (1349, 855)), ('seven', (11, 22))]:
        gains = sum(n for (old, end), n in pairs[tag].items() if old != 'G' and end == 'G')
        losses = sum(n for (old, end), n in pairs[tag].items() if old == 'G' and end != 'G')
        check((gains, losses) == expected, (tag, gains, losses))
    check_ranks('bridge', back)
    check_ranks('main', current)
    print('PASS', len(manifest['sha256']), 'hashes; public tables only')


if __name__ == '__main__':
    run()
