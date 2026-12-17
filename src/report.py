import json
from pathlib import Path
import matplotlib.pyplot as plt
from .evaluate import five
from .inference import BASE


def plots(log, curves):
    Path('results/plots').mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for name, curve in curves.items():
        axes[0].plot(range(1, len(curve)+1), curve, label=name, alpha=.8)
    axes[0].set(xlabel='Rollout batch', ylabel='Mean binary reward', ylim=(0,1))
    axes[0].legend()
    log.set_index('run')[['accuracy', 'macro_f1']].plot.bar(ax=axes[1], rot=0, ylim=(0,1))
    axes[1].set_title('Validation')
    fig.savefig('results/plots/training.png', dpi=150)
    plt.close(fig)


def report(metrics, log, winner):
    Path('results/metrics.json').write_text(json.dumps(metrics, indent=2), encoding='utf8')
    lines = ['## Measured results', '', '| Evaluation | Accuracy | Macro F1 | Invalid | Mean ms |',
             '|---|---:|---:|---:|---:|']
    for name, m in metrics.items():
        lines.append(f"| {name} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | {m['invalid_rate']:.3f} | {m['mean_ms']:.1f} |")
    lines += ['', '## Validation experiments', '', '| Run | LR | Rank | G | Epochs | Mean reward | Accuracy | Macro F1 | Seconds |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in log.itertuples():
        lines.append(f'| {r.run} | {r.lr} | {r.rank} | {r.generations} | {r.epochs} | {r.mean_reward:.3f} | {r.accuracy:.3f} | {r.macro_f1:.3f} | {r.seconds:.3f} |')
    a, b, t = metrics.values()
    conclusion = (f"Selected {winner} by validation macro F1 with accuracy as tie-breaker. "
                  f"Validation macro F1 changed by {b['macro_f1']-a['macro_f1']:+.3f}, "
                  f"accuracy by {b['accuracy']-a['accuracy']:+.3f}. "
                  "Only 40 examples were used for selection. Class imbalance, truncation and the frozen encoder limit generalization. "
                  "Zero invalid outputs follows from constrained decoding.")
    lines += ['', conclusion, '', '## Five test predictions', '', '| PMID | Question | Gold | Prediction |', '|---|---|---|---|']
    for e in five(t):
        lines.append('| ' + ' | '.join(str(v).replace('|','/').replace('\n',' ') for v in e.values()) + ' |')
    body = '\n'.join(lines)
    readme = Path('README.md')
    if readme.exists():
        intro = readme.read_text(encoding='utf-8-sig').split('## Measured results')[0]
        readme.write_text(intro.rstrip() + '\n\n' + body + '\n', encoding='utf8')
    card = f"""---
base_model: {BASE}
datasets:
- qiaojin/PubMedQA
---
# PubMedQA classroom policy

A custom rank-limited residual over the yes/no/maybe logits of {BASE}.
120 training abstracts, 40 validation and 40 test. GRPO samples groups of G responses.
Correct earns 1 and all else earns 0. Two clipped updates per batch of eight, epsilon 0.2, seed 42.
Use the selected row below. This is a custom PyTorch adapter. Place policy.pt under adapter/
and run predict(Encoder(), reload_policy(), question, abstract) from src.inference in the project.
Educational use only. Unsuitable for clinical decisions.

"""
    Path('adapter/README.md').write_text(card+body, encoding='utf8')
    return conclusion

