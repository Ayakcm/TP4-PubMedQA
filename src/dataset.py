import json
import random
import urllib.request
from pathlib import Path

LABELS = ['yes', 'no', 'maybe']
SEED = 42


def splits():
    path = Path('data.json')
    if not path.exists():
        urllib.request.urlretrieve('https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json', path)
    data = json.loads(path.read_bytes())
    rows = [(k, x['QUESTION'], ' '.join(x['CONTEXTS']), x['final_decision'])
            for k, x in sorted(data.items())]
    for i in range(3):
        assert len({r[i].strip().casefold() for r in rows}) == len(rows) == 1000
    rng = random.Random(SEED)
    train, val, test = [], [], []
    for label in LABELS:
        group = [r for r in rows if r[-1] == label]
        rng.shuffle(group)
        group = group[:round(.2 * len(group))]
        n = round(.2 * len(group))
        val.extend(group[:n])
        test.extend(group[n:2*n])
        train.extend(group[2*n:])
    for part in (train, val, test):
        rng.shuffle(part)
    assert len(train + val + test) == 200
    return train, val, test


def reward(answer, target):
    return int(answer.strip().lower() == target and target in LABELS)


