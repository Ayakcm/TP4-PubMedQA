import time
from pathlib import Path

import torch
from torch import nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from .dataset import LABELS

BASE = 'HuggingFaceTB/SmolLM2-135M-Instruct'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
LIMIT = 384


class Encoder:
    def __init__(self):
        source = 'small' if Path('small/model.safetensors').exists() else BASE
        self.tok = AutoTokenizer.from_pretrained(source)
        self.lm = AutoModelForCausalLM.from_pretrained(
            source, dtype=torch.float16 if DEVICE == 'cuda' else torch.float32
        ).eval().to(DEVICE)
        tokens = [self.tok.encode(x, add_special_tokens=False) for x in LABELS]
        assert all(len(t) == 1 for t in tokens)
        self.head = self.lm.lm_head.weight.detach()[[t[0] for t in tokens]].float()

    def prompt(self, question, context):
        def render(c):
            return self.tok.apply_chat_template([
                dict(role='system', content='Answer from the abstract alone. Output exactly yes, no or maybe. Use maybe for inconclusive evidence.'),
                dict(role='user', content=f'Abstract: {c}\nQuestion: {question}')
            ], add_generation_prompt=True, tokenize=True)
        budget = LIMIT - len(render('')) - 4
        if budget < 32:
            raise ValueError('Please shorten the question.')
        ids = self.tok.encode(context, add_special_tokens=False)
        if len(ids) > budget:
            context = self.tok.decode(ids[:budget//3]) + ' ... ' + self.tok.decode(ids[-(budget//2 + budget//7):])
        result = render(context)
        assert len(result) <= LIMIT
        return torch.tensor([result], device=DEVICE)

    @torch.no_grad()
    def encode(self, question, context):
        start = time.perf_counter()
        h = self.lm.model(self.prompt(question, context), use_cache=False).last_hidden_state[0, -1].float()
        features = torch.cat((h, self.head @ h)).cpu()
        return features, (time.perf_counter() - start)*1000


class Policy(nn.Module):
    """LoRA on the three allowed output rows, with fixed scale 1."""
    def __init__(self, width, rank):
        super().__init__()
        self.down = nn.Linear(width, rank, bias=False)
        self.up = nn.Linear(rank, 3, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return x[..., -3:] + self.up(self.down(x[..., :-3]))


def reload_policy(path='adapter/policy.pt'):
    state = torch.load(path, map_location='cpu', weights_only=True)
    rank, width = state['down.weight'].shape
    policy = Policy(width, rank)
    policy.load_state_dict(state)
    return policy.eval()


def predict(encoder, policy, question, context):
    start = time.perf_counter()
    with torch.no_grad():
        x, _ = encoder.encode(question, context)
        answer = LABELS[policy(x).argmax().item()]
    return answer, time.perf_counter()-start

