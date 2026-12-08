
import argparse
import csv
import json
import math
import os
import random
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 1. CONFIGURATION
# ==========================================

URL = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"

D_MODEL = 128
N_LAYERS = 4
N_HEADS = 4
D_FF = 512
CONTEXT = 128
DROPOUT = 0.1
LR = 1e-3
SEED = 42

PROMPT = "князь андрей"
WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")


# ==========================================
# 2. ARGUMENTS AND PATHS
# ==========================================

parser = argparse.ArgumentParser()
parser.add_argument("--fast", action="store_true")
parser.add_argument("--bpe", type=str, default=None)
args = parser.parse_args()

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent

ARTIFACTS = BASE / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)

CORPUS_PATH = BASE / "corpus.txt"

BPE_PATH = (
    Path(args.bpe).expanduser().resolve()
    if args.bpe
    else ROOT / "pt01" / "artifacts" / "bpe.json"
)

STEPS = 200 if args.fast else 2000
BATCH = 16 if args.fast else 32
EVAL_INTERVAL = 25 if args.fast else 100
GEN_TOKENS = 40 if args.fast else 80
EVAL_WORDS = 300 if args.fast else 2000
SAMPLE_STEPS = [0, 50, 100, STEPS] if args.fast else [0, 100, 500, STEPS]
SAMPLE_LENGTH = 60

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.set_num_threads(min(4, os.cpu_count() or 2))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 3. LOAD CORPUS
# ==========================================

print("\n========== ЗАГРУЗКА КОРПУСА ==========")

if not CORPUS_PATH.exists():
    print("Скачиваем «Войну и мир»...")
    urllib.request.urlretrieve(URL, CORPUS_PATH)

raw = CORPUS_PATH.read_text(
    encoding="utf-8",
    errors="replace"
)

raw = raw.lower().replace("ё", "е")
words = WORD_RE.findall(raw)

assert len(words) > 300000

split = int(len(words) * 0.9)

train_words = words[:split]
val_words = words[split:]

print("Всего слов:", len(words))
print("Обучающих слов:", len(train_words))
print("Проверочных слов:", len(val_words))


# ==========================================
# 4. LOAD PT01 BPE
# ==========================================

print("\n========== ЗАГРУЗКА BPE ИЗ PT01 ==========")

with open(BPE_PATH, encoding="utf-8") as f:
    bpe_data = json.load(f)

merges = [tuple(x) for x in bpe_data["merges"]]

assert len(merges) >= 200

print("BPE-слияний:", len(merges))

alphabet = set("".join(words))
base_symbols = alphabet | {"</w>"}

vocab = set(base_symbols)

for a, b in merges:
    vocab.add(a + b)

vocab_tokens = sorted(vocab)

token_to_id = {
    token: i
    for i, token in enumerate(vocab_tokens)
}

VOCAB_SIZE = len(vocab_tokens)

pair_ranks = {
    pair: rank
    for rank, pair in enumerate(merges)
}


def encode_word(word):

    symbols = list(word) + ["</w>"]

    while len(symbols) > 1:

        best_rank = None
        best_pair = None

        for i in range(len(symbols) - 1):

            pair = (symbols[i], symbols[i + 1])
            rank = pair_ranks.get(pair)

            if rank is not None:
                if best_rank is None or rank < best_rank:
                    best_rank = rank
                    best_pair = pair

        if best_pair is None:
            break

        a, b = best_pair
        merged = []
        i = 0

        while i < len(symbols):

            if (
                i + 1 < len(symbols)
                and symbols[i] == a
                and symbols[i + 1] == b
            ):
                merged.append(a + b)
                i += 2
            else:
                merged.append(symbols[i])
                i += 1

        symbols = merged

    return symbols


# Tokenize unique words once
word_cache = {}

for i, word in enumerate(dict.fromkeys(words), 1):

    pieces = encode_word(word)

    assert all(p in token_to_id for p in pieces)

    word_cache[word] = pieces

    if i % 10000 == 0:
        print("Обработано:", i, "/", len(set(words)))


def flatten(words_list):

    return np.fromiter(
        (
            token_to_id[t]
            for word in words_list
            for t in word_cache[word]
        ),
        dtype=np.int32
    )


train_ids = flatten(train_words)
val_ids = flatten(val_words)

print("Размер BPE:", VOCAB_SIZE)
print("Train tokens:", len(train_ids))
print("Validation tokens:", len(val_ids))


# ==========================================
# 5. TRANSFORMER ARCHITECTURE
# ==========================================

class CausalSelfAttention(nn.Module):

    def __init__(self, d_model, n_heads, context, dropout):

        super().__init__()

        assert d_model % n_heads == 0

        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        mask = torch.tril(
            torch.ones(context, context, dtype=torch.bool)
        )

        self.register_buffer(
            "causal_mask",
            mask,
            persistent=False
        )

    def forward(self, x):

        B, T, C = x.shape

        qkv = self.qkv(x).view(
            B, T, 3, self.n_heads, self.head_dim
        )

        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv.unbind(0)

        scores = (
            q @ k.transpose(-2, -1)
        ) / math.sqrt(self.head_dim)

        mask = self.causal_mask[:T, :T]

        scores = scores.masked_fill(
            ~mask,
            float("-inf")
        )

        weights = F.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        out = weights @ v

        out = out.transpose(1, 2).contiguous()
        out = out.view(B, T, C)

        return self.resid_dropout(self.proj(out))


class FeedForward(nn.Module):

    def __init__(self, d_model, d_ff, dropout):

        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):

    def __init__(self, d_model, n_heads, d_ff, context, dropout):

        super().__init__()

        self.ln1 = nn.LayerNorm(d_model)

        self.attention = CausalSelfAttention(
            d_model, n_heads, context, dropout
        )

        self.ln2 = nn.LayerNorm(d_model)

        self.ff = FeedForward(d_model, d_ff, dropout)

    def forward(self, x):

        x = x + self.attention(self.ln1(x))
        x = x + self.ff(self.ln2(x))

        return x


class TinyTransformer(nn.Module):

    def __init__(self, vocab_size):

        super().__init__()

        self.context = CONTEXT
        self.vocab_size = vocab_size

        self.token_embedding = nn.Embedding(
            vocab_size, D_MODEL
        )

        self.position_embedding = nn.Embedding(
            CONTEXT, D_MODEL
        )

        self.embedding_dropout = nn.Dropout(DROPOUT)

        self.blocks = nn.ModuleList([
            TransformerBlock(
                D_MODEL, N_HEADS, D_FF, CONTEXT, DROPOUT
            )
            for _ in range(N_LAYERS)
        ])

        self.ln_final = nn.LayerNorm(D_MODEL)

        self.lm_head = nn.Linear(
            D_MODEL, vocab_size
        )

        self.apply(self.init_weights)

    @staticmethod
    def init_weights(module):

        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, 0, 0.02)

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, 0, 0.02)

        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):

        B, T = idx.shape

        positions = torch.arange(T, device=idx.device)

        x = (
            self.token_embedding(idx)
            + self.position_embedding(positions)
        )

        x = self.embedding_dropout(x)

        for block in self.blocks:
            x = block(x)

        logits = self.lm_head(self.ln_final(x))

        loss = None

        if targets is not None:

            loss = F.cross_entropy(
                logits.reshape(-1, self.vocab_size),
                targets.reshape(-1)
            )

        return logits, loss


# ==========================================
# 6. TRAINING UTILITIES
# ==========================================

def make_windows(data, n=20, seed=123):

    rng = np.random.default_rng(seed)

    starts = rng.integers(
        0, len(data) - CONTEXT - 1, size=n
    )

    x = np.stack([
        data[i:i + CONTEXT] for i in starts
    ]).astype(np.int64)

    y = np.stack([
        data[i + 1:i + CONTEXT + 1] for i in starts
    ]).astype(np.int64)

    return x, y


def get_batch(data):

    starts = np.random.randint(
        0, len(data) - CONTEXT - 1, size=BATCH
    )

    x = np.stack([
        data[i:i + CONTEXT] for i in starts
    ]).astype(np.int64)

    y = np.stack([
        data[i + 1:i + CONTEXT + 1] for i in starts
    ]).astype(np.int64)

    return (
        torch.tensor(x, dtype=torch.long, device=DEVICE),
        torch.tensor(y, dtype=torch.long, device=DEVICE)
    )


@torch.no_grad()
def evaluate(model, x_data, y_data):

    was_training = model.training
    model.eval()

    losses = []

    for i in range(0, len(x_data), 4):

        x = torch.tensor(
            x_data[i:i+4],
            dtype=torch.long,
            device=DEVICE
        )

        y = torch.tensor(
            y_data[i:i+4],
            dtype=torch.long,
            device=DEVICE
        )

        _, loss = model(x, y)

        losses.append((loss.item(), len(x)))

    model.train(was_training)

    return sum(v*n for v, n in losses) / sum(n for _, n in losses)


# ==========================================
# 7. TEXT ENCODING AND GENERATION
# ==========================================

def encode_prompt(prompt):

    prompt_words = WORD_RE.findall(
        prompt.lower().replace("ё", "е")
    )

    ids = []

    for word in prompt_words:
        ids.extend(
            token_to_id[t]
            for t in word_cache.get(word, encode_word(word))
        )

    if not ids:
        raise ValueError("Пустая затравка")

    return ids


def decode_ids(ids):

    result = ""

    for idx in ids:

        token = vocab_tokens[int(idx)]

        if token.endswith("</w>"):
            result += token[:-4] + " "
        else:
            result += token

    return result.strip()


@torch.no_grad()
def generate(
    model,
    prompt,
    max_new_tokens,
    temperature=1.0,
    top_p=None,
    seed=42
):

    was_training = model.training
    model.eval()

    prompt_ids = encode_prompt(prompt)

    idx = torch.tensor(
        [prompt_ids],
        dtype=torch.long,
        device=DEVICE
    )

    rng = torch.Generator(device=DEVICE)
    rng.manual_seed(seed)

    generated = []

    for _ in range(max_new_tokens):

        logits, _ = model(idx[:, -CONTEXT:])
        logits = logits[:, -1, :]

        if temperature == 0:

            next_id = torch.argmax(
                logits, dim=-1, keepdim=True
            )

        else:

            probs = F.softmax(
                logits / temperature, dim=-1
            )

            if top_p is not None:

                sorted_probs, sorted_ids = torch.sort(
                    probs, descending=True, dim=-1
                )

                cumulative = torch.cumsum(
                    sorted_probs, dim=-1
                )

                remove = (
                    cumulative - sorted_probs
                ) >= top_p

                sorted_probs = sorted_probs.masked_fill(
                    remove, 0
                )

                filtered = torch.zeros_like(probs).scatter(
                    1, sorted_ids, sorted_probs
                )

                probs = filtered / filtered.sum(
                    dim=-1, keepdim=True
                )

            next_id = torch.multinomial(
                probs, 1, generator=rng
            )

        value = int(next_id.item())

        generated.append(value)

        idx = torch.cat([idx, next_id], dim=1)

    model.train(was_training)

    return {
        "text": decode_ids(prompt_ids + generated),
        "ids": generated
    }


def find_loop_start(ids):

    seen = set()

    for i in range(len(ids) - 3):

        quad = tuple(ids[i:i+4])

        if quad in seen:
            return i

        seen.add(quad)

    return None


# ==========================================
# 8. EVALUATION
# ==========================================

@torch.no_grad()
def evaluate_tiny(model, train_data, eval_data):

    prefix = np.asarray(
        train_data[-CONTEXT:], dtype=np.int64
    )

    combined = np.concatenate([
        prefix,
        np.asarray(eval_data, dtype=np.int64)
    ])

    windows = np.lib.stride_tricks.sliding_window_view(
        combined, CONTEXT
    )[:len(eval_data)]

    total_nats = 0.0
    total_tokens = 0

    was_training = model.training
    model.eval()

    for i in range(0, len(eval_data), 32):

        x = torch.tensor(
            np.array(windows[i:i+32]),
            dtype=torch.long,
            device=DEVICE
        )

        y = torch.tensor(
            eval_data[i:i+32],
            dtype=torch.long,
            device=DEVICE
        )

        logits, _ = model(x)

        log_probs = F.log_softmax(
            logits[:, -1, :], dim=-1
        )

        nll = -log_probs.gather(
            1, y.unsqueeze(1)
        ).squeeze(1)

        total_nats += nll.sum().item()
        total_tokens += y.numel()

    model.train(was_training)

    return total_nats, total_tokens


def evaluate_bigram(train, evaluation, alpha=0.01):

    unigrams = Counter(train)

    bigrams = Counter(
        zip(train[:-1], train[1:])
    )

    V = len(unigrams)

    total_nats = 0.0
    previous = train[-1]

    for word in evaluation:

        probability = (
            bigrams[(previous, word)] + alpha
        ) / (
            unigrams[previous] + alpha * V
        )

        total_nats -= math.log(probability)

        previous = word

    return total_nats


# ==========================================
# 9. MAIN TRAINING
# ==========================================

print("\n========== СОЗДАНИЕ МОДЕЛИ ==========")

model = TinyTransformer(VOCAB_SIZE).to(DEVICE)

n_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Device:", DEVICE)
print("Vocabulary:", VOCAB_SIZE)
print("Parameters:", f"{n_params:,}")

train_x, train_y = make_windows(
    train_ids, 20, SEED + 1
)

val_x, val_y = make_windows(
    val_ids, 20, SEED + 2
)

initial_train = evaluate(
    model, train_x, train_y
)

initial_val = evaluate(
    model, val_x, val_y
)

train_curve = [{
    "step": 0,
    "train_loss": initial_train,
    "val_loss": initial_val
}]

print("Initial train loss:", round(initial_train, 4))
print("Initial val loss:", round(initial_val, 4))


# Initial generation
samples = []

first_sample = generate(
    model,
    PROMPT,
    SAMPLE_LENGTH,
    temperature=0.8,
    seed=SEED
)

samples.append({
    "step": 0,
    "text": first_sample["text"]
})


# Optimizer
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=0.01
)

print("\n========== ОБУЧЕНИЕ ==========")

print("Steps:", STEPS)
print("Batch:", BATCH)
print("Evaluation interval:", EVAL_INTERVAL)

start_time = time.time()

interval_losses = []

model.train()

for step in range(1, STEPS + 1):

    xb, yb = get_batch(train_ids)

    _, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    torch.nn.utils.clip_grad_norm_(
        model.parameters(), 1.0
    )

    optimizer.step()

    interval_losses.append(loss.item())

    if step % EVAL_INTERVAL == 0:

        train_loss = float(np.mean(interval_losses))
        interval_losses.clear()

        val_loss = evaluate(
            model, val_x, val_y
        )

        train_curve.append({
            "step": step,
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        print(
            f"Step {step}/{STEPS} | "
            f"Train: {train_loss:.4f} | "
            f"Val: {val_loss:.4f}"
        )

        model.train()

    if step in SAMPLE_STEPS and step != 0:

        result = generate(
            model,
            PROMPT,
            SAMPLE_LENGTH,
            temperature=0.8,
            seed=SEED + step
        )

        samples.append({
            "step": step,
            "text": result["text"]
        })

        print("Образец:", result["text"][:150])


train_minutes = (
    time.time() - start_time
) / 60


# ==========================================
# 10. SAVE tiny_config.json
# ==========================================

config = {
    "vocab_size": VOCAB_SIZE,
    "d_model": D_MODEL,
    "n_layers": N_LAYERS,
    "n_heads": N_HEADS,
    "d_ff": D_FF,
    "context": CONTEXT,
    "n_params": n_params,
    "steps": STEPS,
    "batch": BATCH,
    "lr": LR,
    "seed": SEED,
    "train_tokens": int(len(train_ids)),
    "val_tokens": int(len(val_ids)),
    "bpe_merges": len(merges),
    "train_minutes": train_minutes,
    "device": str(DEVICE)
}

with open(
    ARTIFACTS / "tiny_config.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(config, f, ensure_ascii=False, indent=2)


# ==========================================
# 11. SAVE train_curve.csv
# ==========================================

with open(
    ARTIFACTS / "train_curve.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    writer = csv.DictWriter(
        f,
        fieldnames=[
            "step",
            "train_loss",
            "val_loss"
        ]
    )

    writer.writeheader()
    writer.writerows(train_curve)


# ==========================================
# 12. SAVE samples.json
# ==========================================

with open(
    ARTIFACTS / "samples.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "prompt": PROMPT,
        "temperature": 0.8,
        "samples": samples
    }, f, ensure_ascii=False, indent=2)


# ==========================================
# 13. GENERATION MODES
# ==========================================

print("\n========== ГЕНЕРАЦИЯ ==========")

specs = [
    ("greedy", 0.0, None),
    ("t0.7", 0.7, None),
    ("t1.5", 1.5, None),
    ("top_p0.9", 1.0, 0.9)
]

runs = []

for i, (name, temperature, top_p) in enumerate(specs):

    result = generate(
        model,
        PROMPT,
        GEN_TOKENS,
        temperature=temperature,
        top_p=top_p,
        seed=SEED + 10000 + i
    )

    item = {
        "name": name,
        "temperature": temperature,
        "top_p": top_p,
        "text": result["text"],
        "ids": result["ids"],
        "n_tokens": len(result["ids"])
    }

    if name == "greedy":
        item["loop_start"] = find_loop_start(
            result["ids"]
        )

    runs.append(item)

    print(
        name,
        "| tokens:",
        len(result["ids"]),
        "| loop:",
        item.get("loop_start")
    )


with open(
    ARTIFACTS / "generation.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump({
        "model": "tiny",
        "prompt": PROMPT,
        "max_new_tokens": GEN_TOKENS,
        "runs": runs
    }, f, ensure_ascii=False, indent=2)


# ==========================================
# 14. BIGRAM VS TRANSFORMER
# ==========================================

print("\n========== ОЦЕНКА МОДЕЛЕЙ ==========")

eval_words = val_words[:EVAL_WORDS]

bigram_nats = evaluate_bigram(
    train_words,
    eval_words,
    alpha=0.01
)

eval_ids = flatten(eval_words)

tiny_nats, tiny_tokens = evaluate_tiny(
    model,
    train_ids,
    eval_ids
)

bigram_nats_per_word = (
    bigram_nats / len(eval_words)
)

tiny_nats_per_word = (
    tiny_nats / len(eval_words)
)

eval_result = {
    "words": len(eval_words),

    "bigram": {
        "tokens": len(eval_words),
        "nats_total": bigram_nats,
        "nats_per_word": bigram_nats_per_word,
        "ppl_per_word": math.exp(bigram_nats_per_word),
        "alpha": 0.01
    },

    "tiny": {
        "tokens": tiny_tokens,
        "nats_total": tiny_nats,
        "nats_per_word": tiny_nats_per_word,
        "ppl_per_word": math.exp(tiny_nats_per_word)
    }
}

with open(
    ARTIFACTS / "eval.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        eval_result,
        f,
        ensure_ascii=False,
        indent=2
    )


print("Words:", len(eval_words))

print(
    "Bigram nats/word:",
    round(bigram_nats_per_word, 4)
)

print(
    "Transformer nats/word:",
    round(tiny_nats_per_word, 4)
)


# ==========================================
# 15. FINAL CHECK
# ==========================================

print("\n========== ФИНАЛЬНЫЕ АРТЕФАКТЫ ==========")

for filename in [
    "tiny_config.json",
    "train_curve.csv",
    "samples.json",
    "generation.json",
    "eval.json"
]:

    path = ARTIFACTS / filename

    print(
        filename,
        "|",
        round(path.stat().st_size / 1024, 2),
        "KB"
    )

print("\n========== PT02 ЗАВЕРШЕНА ==========")

print("Режим:", "FAST" if args.fast else "FULL")
print("Параметров:", n_params)
print("Шагов:", STEPS)
print("Время обучения:", round(train_minutes, 2), "мин.")
print("Все пять основных артефактов сохранены!")
