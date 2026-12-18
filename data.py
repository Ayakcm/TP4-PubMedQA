"""Pinned labeled corpus and PMID-level provenance."""
import hashlib
import json
import random
import urllib.request
from collections import Counter
from pathlib import Path

LABELS = ('yes','no','maybe')
SEED = 2042
SHA = '8b3276be8942ebbd77f3ddcda12c1749bf0e490045a736fd8438ee40cf37a41d'
URL = 'https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json'


def split(path,prior):
    path=Path(path)
    if not path.exists():
        path.write_bytes(urllib.request.urlopen(URL,timeout=90).read())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==SHA, 'Dataset revision changed'
    raw=json.loads(path.read_bytes())
    old=set(sum(prior.values(),[]))
    assert len(raw)==1000 and len(old)==300 and old<=raw.keys()
    assert len({r['QUESTION'].strip().casefold() for r in raw.values()})==1000
    assert len({' '.join(r['CONTEXTS']).strip().casefold() for r in raw.values()})==1000
    rng=random.Random(SEED)
    groups={k:list(v) for k,v in dict(train=prior['train'],validation=prior['validation'],
                                     test=[],excluded=prior['retired']+prior['final']).items()}
    # Stratified quotas from 386 yes, 237 no and 77 maybe in the untouched pool.
    for label,n_test,n_val in zip(LABELS,[77,48,15],[44,27,9]):
        pool=sorted(k for k,r in raw.items() if k not in old and r['final_decision']==label)
        rng.shuffle(pool)
        groups['test']+=pool[:n_test]
        groups['validation']+=pool[n_test:n_test+n_val]
        groups['train']+=pool[n_test+n_val:]
    for ids in groups.values():
        rng.shuffle(ids)
    assert list(map(len,groups.values()))==[600,120,140,140]
    assert set(sum(groups.values(),[]))==set(raw) and not old.intersection(groups['test'])
    def row(k):
        r=raw[k]
        return dict(pmid=k,question=r['QUESTION'],context=' '.join(r['CONTEXTS']),gold=r['final_decision'])
    return groups,{name:[row(k) for k in groups[name]] for name in ('train','validation','test')}


def extract(text):
    word=text.strip().lower()
    return word if word in LABELS else 'invalid'


def binary_reward(completions,gold,**kwargs):
    return [int(extract(a)==y and y in LABELS) for a,y in zip(completions,gold,strict=True)]
