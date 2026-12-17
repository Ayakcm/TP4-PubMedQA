import time
import torch
from .inference import Policy, DEVICE
from .dataset import LABELS, SEED, reward

CONFIGS = [
    dict(lr=.001, rank=2, generations=8, epochs=2),
    dict(lr=.004, rank=2, generations=8, epochs=2),
    dict(lr=.004, rank=2, generations=16, epochs=2),
    dict(lr=.004, rank=2, generations=16, epochs=4)
]


def features(encoder, rows):
    x, ms = zip(*(encoder.encode(q, c) for _, q, c, _ in rows))
    return torch.stack(x), list(ms)


def fit(x, rows, cfg):
    torch.manual_seed(SEED)
    model = Policy(x.shape[1]-3, cfg['rank'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=0)
    g = cfg['generations']
    assert g >= 2 and len(rows) % 8 == 0
    history = []
    start = time.perf_counter()
    # The frozen GPU backbone has already run. Tiny policy updates run on CPU.
    for epoch in range(cfg['epochs']):
        for ids in torch.randperm(len(rows)).split(8):
            batch = x[ids]
            with torch.no_grad():
                old = model(batch).log_softmax(-1)
                actions = torch.multinomial(old.exp(), g, replacement=True)
                scores = torch.tensor([[reward(LABELS[a], rows[i][-1]) for a in group]
                                       for i, group in zip(ids.tolist(), actions.tolist())], dtype=torch.float)
                advantage = (scores - scores.mean(1, keepdim=True)) / (scores.std(1, keepdim=True) + 1e-6)
                log_old = old.gather(1, actions)
                history.append(scores.mean().item())
            for _ in range(2):
                log_new = model(batch).log_softmax(-1).gather(1, actions)
                ratio = (log_new - log_old).exp()
                loss = -torch.minimum(ratio*advantage, ratio.clamp(.8, 1.2)*advantage).mean()
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
    assert model.up.weight.abs().sum() > 0 and torch.isfinite(model(x)).all()
    return model, history, time.perf_counter()-start
