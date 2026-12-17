import time
import torch
from .dataset import LABELS


@torch.no_grad()
def evaluate(data, rows, policy=None):
    x, ms = data
    start = time.perf_counter()
    logits = x[:, -3:] if policy is None else policy(x)
    predictions = [LABELS[i] for i in logits.argmax(1).tolist()]
    duration = (time.perf_counter()-start)*1000
    matrix = torch.zeros(3, 3, dtype=torch.int)
    examples = []
    for (pmid, q, _, y), answer in zip(rows, predictions):
        matrix[LABELS.index(y), LABELS.index(answer)] += 1
        examples.append(dict(pmid=pmid, question=q, gold=y, predicted=answer))
    per_class = {}
    for i, label in enumerate(LABELS):
        tp = matrix[i,i].item()
        p = tp/max(1, matrix[:,i].sum().item())
        r = tp/max(1, matrix[i].sum().item())
        per_class[label] = dict(precision=p, recall=r, f1=2*p*r/(p+r) if p+r else 0.)
    return dict(accuracy=matrix.trace().item()/len(rows),
                macro_f1=sum(v['f1'] for v in per_class.values())/3,
                confusion=matrix.tolist(), classes=per_class,
                invalid_rate=sum(p not in LABELS for p in predictions)/len(rows),
                mean_ms=(sum(ms)+duration)/len(rows), predictions=examples)


def five(metrics):
    cases = metrics['predictions']
    wrong = [x for x in cases if x['gold'] != x['predicted']]
    right = [x for x in cases if x['gold'] == x['predicted']]
    return (wrong[:2]+right+wrong[2:])[:5]
