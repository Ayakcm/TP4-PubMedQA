from collections import Counter
from data import LABELS
from inference import predict


def score(rows,predictions):
    labels=(*LABELS,'invalid')
    cm=[[0]*4 for _ in LABELS]
    cases=[]
    for r,p in zip(rows,predictions,strict=True):
        cm[LABELS.index(r['gold'])][labels.index(p['predicted'])]+=1
        cases.append(dict(pmid=r['pmid'],question=r['question'],gold=r['gold'],**p))
    counts=[sum(row[i] for row in cm) for i in range(4)]
    per={}
    for i,key in enumerate(LABELS):
        tp=cm[i][i]
        per[key]=dict(precision=tp/max(counts[i],1),recall=tp/max(sum(cm[i]),1),
                      f1=2*tp/max(counts[i]+sum(cm[i]),1),support=sum(cm[i]))
    n=len(rows)
    return dict(accuracy=sum(cm[i][i] for i in range(3))/n,
                macro_f1=sum(v['f1'] for v in per.values())/3,
                balanced_accuracy=sum(v['recall'] for v in per.values())/3,
                min_recall=min(v['recall'] for v in per.values()),
                invalid_rate=counts[3]/n,counts=dict(zip(labels,counts)),
                peak_share=max(counts)/n,confusion=cm,per_class=per,
                mean_ms=sum(p.get('ms',0) for p in predictions)/n,predictions=cases)


def evaluate(model,tok,rows,batch_size=2):
    model.eval()
    predictions=[]
    for i in range(0,len(rows),batch_size):
        predictions+=predict(model,tok,rows[i:i+batch_size])
    return score(rows,predictions)


def majority(train,rows):
    label=Counter(x['gold'] for x in train).most_common(1)[0][0]
    return score(rows,[{'predicted':label} for _ in rows])


def rank(m):
    return m['macro_f1'],m['balanced_accuracy'],m['accuracy'],-m['invalid_rate']


def five(m):
    errors=[x for x in m['predictions'] if x['gold']!=x['predicted']]
    hits=[x for x in m['predictions'] if x['gold']==x['predicted']]
    return (errors[:2]+hits+errors[2:])[:5]
