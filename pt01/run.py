
import argparse
import json
import math
import random
import re
import time
import urllib.request

from collections import Counter, defaultdict
from pathlib import Path


# ==========================================
# 1. НАСТРОЙКИ
# ==========================================

URL = (
    "https://raw.githubusercontent.com/"
    "nevmenandr/word2vec-russian-novels/master/"
    "books_before/WarAndPeace.txt"
)

SCRIPT_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = SCRIPT_DIR / "artifacts"
CORPUS_PATH = SCRIPT_DIR / "corpus.txt"

SEED = 42
ALPHA = 0.01
MIN_WORD_FREQ = 2


# ==========================================
# 2. ЗАГРУЗКА И ПОДГОТОВКА КОРПУСА
# ==========================================

def load_corpus():

    print("\n========== ЗАГРУЗКА КОРПУСА ==========")

    if CORPUS_PATH.exists() and CORPUS_PATH.stat().st_size > 1000:

        print("Используем сохранённый корпус.")

        raw_text = CORPUS_PATH.read_text(
            encoding="utf-8"
        )

    else:

        print("Скачиваем «Войну и мир»...")

        request = urllib.request.Request(
            URL,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        with urllib.request.urlopen(
            request,
            timeout=120
        ) as response:

            raw_bytes = response.read()

        raw_text = raw_bytes.decode("utf-8-sig")

        CORPUS_PATH.write_text(
            raw_text,
            encoding="utf-8"
        )

    text = raw_text.lower().replace("ё", "е")

    words = re.findall(
        r"[а-я]+(?:-[а-я]+)*",
        text
    )

    split_index = int(len(words) * 0.9)

    train_words = words[:split_index]
    val_words = words[split_index:]

    word_counts = Counter(words)

    print("Всего слов:", len(words))
    print("Обучающих слов:", len(train_words))
    print("Проверочных слов:", len(val_words))
    print("Размер словаря:", len(word_counts))

    return words, train_words, val_words, word_counts


# ==========================================
# 3. БИГРАММНАЯ ЯЗЫКОВАЯ МОДЕЛЬ
# ==========================================

class BigramLanguageModel:

    def __init__(self, alpha=0.01, seed=42):

        self.alpha = alpha
        self.rng = random.Random(seed)

    def fit(self, words):

        self.word_counts = Counter(words)

        self.bigram_counts = Counter(
            zip(words[:-1], words[1:])
        )

        self.context_counts = Counter(words[:-1])

        self.vocab = sorted(set(words))
        self.vocab_size = len(self.vocab)

        return self

    def prob(self, v, w, alpha=None):

        if alpha is None:
            alpha = self.alpha

        count_pair = self.bigram_counts[(v, w)]
        count_context = self.context_counts[v]

        return (
            (count_pair + alpha) /
            (count_context + alpha * self.vocab_size)
        )

    def logprob(self, words, alpha=None):

        total = 0.0

        for v, w in zip(words[:-1], words[1:]):

            total += math.log(
                self.prob(v, w, alpha)
            )

        return total

    def generate(self, start, length=30, temperature=1.0):

        if temperature <= 0:
            raise ValueError("Temperature должна быть больше нуля")

        if start not in self.vocab:
            raise ValueError(f"Нет стартового слова: {start}")

        current = start
        result = [current]

        for _ in range(length - 1):

            weights = [
                self.prob(current, word)
                ** (1.0 / temperature)
                for word in self.vocab
            ]

            current = self.rng.choices(
                self.vocab,
                weights=weights,
                k=1
            )[0]

            result.append(current)

        return result


# ==========================================
# 4. ОЦЕНКА БИГРАММНОЙ МОДЕЛИ
# ==========================================

def evaluate_bigram(model, words, train_words, val_words):

    print("\n========== ОЦЕНКА BIGRAM ==========")

    perplexity_results = {}

    N = len(val_words) - 1

    for alpha in [1.0, 0.1, 0.01]:

        log_probability = model.logprob(
            val_words,
            alpha=alpha
        )

        perplexity = math.exp(
            -log_probability / N
        )

        alpha_key = "1" if alpha == 1.0 else str(alpha)
        perplexity_results[alpha_key] = perplexity

        print(
            f"Alpha={alpha}, "
            f"Perplexity={perplexity:.4f}"
        )

    sentence = val_words[:12]

    shuffled = sentence.copy()

    random.Random(SEED).shuffle(shuffled)

    logprob_sentence = model.logprob(
        sentence,
        alpha=0.01
    )

    logprob_shuffled = model.logprob(
        shuffled,
        alpha=0.01
    )

    unseen_pairs = sum(
        1
        for v, w in zip(sentence[:-1], sentence[1:])
        if model.bigram_counts[(v, w)] == 0
    )

    generation = []

    for temperature in [0.5, 1.0, 2.0]:

        for start in ["князь", "она"]:

            generated = model.generate(
                start=start,
                length=30,
                temperature=temperature
            )

            generation.append({
                "temperature": temperature,
                "start": start,
                "text": " ".join(generated)
            })

    result = {

        "corpus": URL,

        "words": len(words),

        "train_words": len(train_words),

        "val_words": len(val_words),

        "vocab_size": model.vocab_size,

        "top20": [
            [word, count]
            for word, count in Counter(words).most_common(20)
        ],

        "perplexity": perplexity_results,

        "likelihood": {

            "sentence": " ".join(sentence),

            "shuffled": " ".join(shuffled),

            "alpha": 0.01,

            "logprob_sentence": logprob_sentence,

            "logprob_shuffled": logprob_shuffled,

            "unseen_pairs_in_sentence": unseen_pairs
        },

        "generation": generation
    }

    return result


# ==========================================
# 5. BPE: ОБЪЕДИНЕНИЕ ПАР
# ==========================================

def merge_pair(symbols, pair):

    a, b = pair

    result = []
    i = 0

    while i < len(symbols):

        if (
            i + 1 < len(symbols)
            and symbols[i] == a
            and symbols[i + 1] == b
        ):

            result.append(a + b)
            i += 2

        else:

            result.append(symbols[i])
            i += 1

    return tuple(result)


# ==========================================
# 6. ОБУЧЕНИЕ BPE
# ==========================================

def train_bpe(word_freq, num_merges):

    print("\n========== ОБУЧЕНИЕ BPE ==========")

    train_word_freq = {
        word: freq
        for word, freq in word_freq.items()
        if freq >= MIN_WORD_FREQ
    }

    word_symbols = {
        word: tuple(list(word) + ["</w>"])
        for word in train_word_freq
    }

    pair_counts = Counter()
    pair_word_counts = defaultdict(dict)

    # Начальные частоты пар
    for word, symbols in word_symbols.items():

        local_counts = Counter(
            zip(symbols[:-1], symbols[1:])
        )

        freq = train_word_freq[word]

        for pair, count in local_counts.items():

            pair_counts[pair] += count * freq
            pair_word_counts[pair][word] = count

    merges = []

    # Выполняем слияния
    for step in range(num_merges):

        if not pair_counts:
            break

        best_pair = max(
            pair_counts,
            key=lambda pair: (pair_counts[pair], pair)
        )

        merges.append(best_pair)

        affected_words = list(
            pair_word_counts[best_pair].keys()
        )

        for word in affected_words:

            old_symbols = word_symbols[word]
            freq = train_word_freq[word]

            old_pairs = Counter(
                zip(old_symbols[:-1], old_symbols[1:])
            )

            # Удаляем старые частоты
            for pair, count in old_pairs.items():

                pair_counts[pair] -= count * freq

                pair_word_counts[pair].pop(word, None)

                if not pair_word_counts[pair]:
                    del pair_word_counts[pair]

                if pair_counts[pair] <= 0:
                    del pair_counts[pair]

            # Применяем выбранное слияние
            new_symbols = merge_pair(
                old_symbols,
                best_pair
            )

            word_symbols[word] = new_symbols

            new_pairs = Counter(
                zip(new_symbols[:-1], new_symbols[1:])
            )

            # Добавляем новые частоты
            for pair, count in new_pairs.items():

                pair_counts[pair] += count * freq

                pair_word_counts[pair][word] = count

        if (step + 1) % 100 == 0:

            print(
                f"Слияний: {step + 1}/{num_merges}"
            )

    return merges


# ==========================================
# 7. ПРИМЕНЕНИЕ BPE ПО РАНГАМ
# ==========================================

def encode_bpe(word, merge_ranks):

    symbols = list(word) + ["</w>"]

    while len(symbols) > 1:

        best_rank = None
        best_pair = None

        for i in range(len(symbols) - 1):

            pair = (symbols[i], symbols[i + 1])

            rank = merge_ranks.get(pair)

            if rank is not None:

                if best_rank is None or rank < best_rank:

                    best_rank = rank
                    best_pair = pair

        if best_pair is None:
            break

        symbols = list(
            merge_pair(tuple(symbols), best_pair)
        )

    return symbols


# ==========================================
# 8. СТАТИСТИКА И АРТЕФАКТЫ BPE
# ==========================================

def build_bpe_artifact(words, word_freq, num_merges):

    merges = train_bpe(
        word_freq,
        num_merges
    )

    merge_ranks = {
        pair: rank
        for rank, pair in enumerate(merges)
    }

    print("\nТокенизация всего корпуса...")

    encoded_cache = {}

    tokens_bpe = 0

    for index, (word, freq) in enumerate(word_freq.items()):

        tokens = encode_bpe(word, merge_ranks)

        encoded_cache[word] = tokens

        tokens_bpe += len(tokens) * freq

        if (index + 1) % 10000 == 0:

            print(
                f"Обработано слов: {index + 1}/"
                f"{len(word_freq)}"
            )

    total_chars = sum(
        len(word) * freq
        for word, freq in word_freq.items()
    )

    total_words = len(words)

    tokens_per_word = tokens_bpe / total_words

    compression = total_chars / tokens_bpe

    base_vocab = {
        char
        for word in word_freq
        for char in word
    }

    base_vocab.add("</w>")

    bpe_vocab = set(base_vocab)

    for a, b in merges:
        bpe_vocab.add(a + b)

    examples = {}

    for word in [
        "наполеон",
        "сказала",
        "неудовольствие"
    ]:

        examples[word] = encoded_cache.get(
            word,
            encode_bpe(word, merge_ranks)
        )

    result = {

        "num_merges": len(merges),

        "vocab_size": len(bpe_vocab),

        "merges": [
            [a, b]
            for a, b in merges
        ],

        "examples": examples,

        "stats": {

            "chars": total_chars,

            "words": total_words,

            "tokens_bpe": tokens_bpe,

            "tokens_per_word": tokens_per_word,

            "compression_vs_chars": compression,

            "examples": examples
        }
    }

    return result


# ==========================================
# 9. СОХРАНЕНИЕ JSON
# ==========================================

def save_json(data, filename):

    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    path = ARTIFACTS_DIR / filename

    with open(path, "w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("Сохранён файл:", path)



# ==========================================
# БОНУС 1. ТРИГРАММНАЯ МОДЕЛЬ С BACKOFF
# ==========================================

class TrigramLanguageModel:

    def __init__(self, alpha=0.01, seed=42):
        self.alpha = alpha
        self.rng = random.Random(seed)

    def fit(self, words, bigram_model):

        self.bigram_model = bigram_model

        self.trigram_counts = Counter(
            zip(words[:-2], words[1:-1], words[2:])
        )

        self.context_counts = Counter(
            zip(words[:-2], words[1:-1])
        )

        self.vocab = bigram_model.vocab
        self.vocab_size = len(self.vocab)

        return self

    def prob(self, w1, w2, w3, alpha=None):

        if alpha is None:
            alpha = self.alpha

        context = (w1, w2)

        count = self.trigram_counts[
            (w1, w2, w3)
        ]

        # Если конкретная тройка не встречалась,
        # откатываемся на биграммную модель.
        if count == 0:
            return self.bigram_model.prob(
                w2, w3, alpha
            )

        context_count = self.context_counts[context]

        return (
            (count + alpha) /
            (context_count + alpha * self.vocab_size)
        )

    def logprob(self, words, alpha=None):

        if len(words) < 3:
            return 0.0

        total = 0.0

        for i in range(2, len(words)):

            p = self.prob(
                words[i-2],
                words[i-1],
                words[i],
                alpha
            )

            total += math.log(p)

        return total

    def generate(
        self,
        start_pair,
        length=30,
        temperature=1.0
    ):

        if temperature <= 0:
            raise ValueError(
                "Temperature должна быть больше нуля"
            )

        if len(start_pair) != 2:
            raise ValueError(
                "Нужно передать два стартовых слова"
            )

        result = list(start_pair)

        for _ in range(length - 2):

            w1, w2 = result[-2], result[-1]

            weights = [
                self.prob(w1, w2, word)
                ** (1.0 / temperature)
                for word in self.vocab
            ]

            next_word = self.rng.choices(
                self.vocab,
                weights=weights,
                k=1
            )[0]

            result.append(next_word)

        return result


# ==========================================
# ЭКСПЕРИМЕНТ С ТРИГРАММАМИ
# ==========================================

def run_trigram_bonus(train_words, val_words):

    print("\\n========== БОНУС 1: TRIGRAM ==========")

    # Отдельная биграммная модель
    bigram = BigramLanguageModel(
        alpha=0.01,
        seed=42
    )

    bigram.fit(train_words)

    # Обучаем триграммы
    trigram = TrigramLanguageModel(
        alpha=0.01,
        seed=42
    )

    trigram.fit(train_words, bigram)

    # Perplexity биграмм
    bigram_lp = bigram.logprob(
        val_words[1:],
        alpha=0.01
    )

    bigram_pp = math.exp(
        -bigram_lp / (len(val_words) - 2)
    )

    # Perplexity триграмм
    trigram_lp = trigram.logprob(
        val_words,
        alpha=0.01
    )

    trigram_pp = math.exp(
        -trigram_lp / (len(val_words) - 2)
    )

    print("\\nСравнение Perplexity:")

    print(f"Bigram: {bigram_pp:.4f}")
    print(f"Trigram + backoff: {trigram_pp:.4f}")

    # Генерация на одинаковых стартовых парах
    candidates = [
        ("князь", "андрей"),
        ("она", "была")
    ]

    start_pairs = [
        pair for pair in candidates
        if pair[0] in bigram.vocab
        and pair[1] in bigram.vocab
    ]

    # Если какая-то пара недоступна,
    # берём наиболее частые контексты
    if len(start_pairs) < 2:

        for pair, count in trigram.context_counts.most_common():

            if pair not in start_pairs:
                start_pairs.append(pair)

            if len(start_pairs) >= 2:
                break

    generation = []

    for start_pair in start_pairs[:2]:

        for temperature in [0.5, 1.0, 2.0]:

            # Триграммная генерация
            tri_text = trigram.generate(
                start_pair,
                length=30,
                temperature=temperature
            )

            # Биграммная генерация
            bi_text = [start_pair[0]] + bigram.generate(
                start_pair[1],
                length=29,
                temperature=temperature
            )

            generation.append({
                "model": "bigram",
                "start": " ".join(start_pair),
                "temperature": temperature,
                "text": " ".join(bi_text)
            })

            generation.append({
                "model": "trigram",
                "start": " ".join(start_pair),
                "temperature": temperature,
                "text": " ".join(tri_text)
            })

    result = {

        "perplexity": {
            "bigram": bigram_pp,
            "trigram_with_backoff": trigram_pp
        },

        "logprob": {
            "bigram": bigram_lp,
            "trigram": trigram_lp
        },

        "generation": generation
    }

    save_json(result, "trigram.json")

    print("\\nТриграммный эксперимент завершён!")



# ==========================================
# БОНУС 2. СРАВНЕНИЕ BPE: 300, 1500, 5000
# ==========================================

def run_bpe_comparison(words, word_freq):

    print("\n========== БОНУС 2: BPE COMPARISON ==========")

    # Один раз обучаем BPE до 5000 слияний
    all_merges = train_bpe(word_freq, 5000)

    merge_sizes = [300, 1500, 5000]

    total_words = len(words)

    total_chars = sum(
        len(word) * freq
        for word, freq in word_freq.items()
    )

    # Начальный алфавит
    base_vocab = {
        char
        for word in word_freq
        for char in word
    }

    base_vocab.add("</w>")

    # Выбираем редкие длинные слова
    rare_candidates = sorted(
        [
            word for word, freq in word_freq.items()
            if freq <= 2 and len(word) >= 8
        ],
        key=lambda word: (
            word_freq[word],
            -len(word),
            word
        )
    )[:5]

    example_words = [
        "наполеон",
        "сказала",
        "неудовольствие"
    ] + rare_candidates

    results = {}

    for num_merges in merge_sizes:

        if len(all_merges) < num_merges:
            raise RuntimeError(
                f"Недостаточно BPE-слияний: {len(all_merges)}"
            )

        print(
            f"\n========== {num_merges} СЛИЯНИЙ =========="
        )

        selected_merges = all_merges[:num_merges]

        merge_ranks = {
            pair: rank
            for rank, pair in enumerate(selected_merges)
        }

        tokens_bpe = 0

        # Токенизируем весь корпус
        for index, (word, freq) in enumerate(word_freq.items()):

            tokens = encode_bpe(
                word,
                merge_ranks
            )

            tokens_bpe += len(tokens) * freq

            if (index + 1) % 20000 == 0:

                print(
                    f"Обработано: {index + 1}/"
                    f"{len(word_freq)}"
                )

        tokens_per_word = tokens_bpe / total_words

        compression = total_chars / tokens_bpe

        # Размер словаря
        bpe_vocab = set(base_vocab)

        for a, b in selected_merges:
            bpe_vocab.add(a + b)

        # Примеры токенизации
        examples = {}

        for word in example_words:

            examples[word] = encode_bpe(
                word,
                merge_ranks
            )

        results[str(num_merges)] = {

            "num_merges": num_merges,

            "vocab_size": len(bpe_vocab),

            "stats": {

                "chars": total_chars,

                "words": total_words,

                "tokens_bpe": tokens_bpe,

                "tokens_per_word": tokens_per_word,

                "compression_vs_chars": compression,

                "examples": examples
            }
        }

        print("Размер словаря:", len(bpe_vocab))

        print(
            f"Токенов на слово: {tokens_per_word:.4f}"
        )

        print(
            f"Сжатие: {compression:.4f}"
        )

        print("\nПримеры:")

        for word, tokens in examples.items():

            print(
                word,
                "->",
                " | ".join(tokens)
            )

    # Сохраняем результаты сравнения
    comparison_result = {

        "corpus": URL,

        "merge_sizes": merge_sizes,

        "results": results
    }

    save_json(
        comparison_result,
        "bpe_comparison.json"
    )

    print("\n========== ИТОГОВОЕ СРАВНЕНИЕ ==========")

    print(
        f"{'Слияния':<12}"
        f"{'Токенов/слово':<20}"
        f"{'Сжатие':<12}"
    )

    for size in merge_sizes:

        stats = results[str(size)]["stats"]

        print(
            f"{size:<12}"
            f"{stats['tokens_per_word']:<20.4f}"
            f"{stats['compression_vs_chars']:<12.4f}"
        )

    print("\nBPE comparison завершён!")



# ==========================================
# БОНУС 3. КЛАССИФИКАЦИЯ АВТОРА ТЕКСТА
# NAIVE BAYES С НУЛЯ
# ==========================================

def run_naive_bayes_bonus():

    import tempfile

    print("\n========== БОНУС 3: NAIVE BAYES ==========")

    dostoevsky_url = (
        "https://raw.githubusercontent.com/"
        "simonwiles/Digital-Dostoevsky-corpus/"
        "refs/heads/main/"
        "%D0%9F%D1%80%D0%B5%D1%81%D1%82%D1%83%D0%BF%D0%BB"
        "%D0%B5%D0%BD%D0%B8%D0%B5%20%D0%B8%20"
        "%D0%BD%D0%B0%D0%BA%D0%B0%D0%B7%D0%B0%D0%BD%D0%B8%D0%B5"
        "%20-%20Proofed.txt"
    )

    # --------------------------------------
    # 1. Загружаем тексты двух авторов
    # --------------------------------------

    print("\nЗагружаем тексты...")

    if not CORPUS_PATH.exists():
        raise FileNotFoundError(
            "Не найден корпус Толстого: " + str(CORPUS_PATH)
        )

    tolstoy_text = CORPUS_PATH.read_text(
        encoding="utf-8"
    )

    dostoevsky_path = (
        Path(tempfile.gettempdir())
        / "pt01_dostoevsky.txt"
    )

    if (
        dostoevsky_path.exists()
        and dostoevsky_path.stat().st_size > 10000
    ):

        print("Используем сохранённый текст Достоевского.")

        dostoevsky_text = dostoevsky_path.read_text(
            encoding="utf-8"
        )

    else:

        request = urllib.request.Request(
            dostoevsky_url,
            headers={"User-Agent": "Mozilla/5.0"}
        )

        with urllib.request.urlopen(
            request,
            timeout=120
        ) as response:

            dostoevsky_text = response.read().decode(
                "utf-8-sig"
            )

        dostoevsky_path.write_text(
            dostoevsky_text,
            encoding="utf-8"
        )

    # --------------------------------------
    # 2. Разбиваем текст на предложения
    # --------------------------------------

    def prepare_sentences(text):

        text = text.lower().replace("ё", "е")

        parts = re.split(
            r'(?<=[.!?…])["»”’)\]]*\s+',
            text
        )

        sentences = []

        for part in parts:

            tokens = re.findall(
                r"[а-я]+(?:-[а-я]+)*",
                part
            )

            # Убираем слишком короткие
            # и слишком длинные фрагменты
            if 5 <= len(tokens) <= 80:
                sentences.append(tokens)

        return sentences

    tolstoy_sentences = prepare_sentences(
        tolstoy_text
    )

    dostoevsky_sentences = prepare_sentences(
        dostoevsky_text
    )

    print(
        "Предложений Толстого:",
        len(tolstoy_sentences)
    )

    print(
        "Предложений Достоевского:",
        len(dostoevsky_sentences)
    )

    # --------------------------------------
    # 3. Разделяем данные на train и test
    # --------------------------------------

    rng = random.Random(SEED)

    def split_data(sentences):

        sentences = list(sentences)

        rng.shuffle(sentences)

        split_index = int(len(sentences) * 0.8)

        return (
            sentences[:split_index],
            sentences[split_index:]
        )

    tolstoy_train, tolstoy_test = split_data(
        tolstoy_sentences
    )

    dostoevsky_train, dostoevsky_test = split_data(
        dostoevsky_sentences
    )

    # Балансируем количество предложений
    # каждого автора в обучении и проверке

    train_size = min(
        len(tolstoy_train),
        len(dostoevsky_train)
    )

    test_size = min(
        len(tolstoy_test),
        len(dostoevsky_test)
    )

    train_data = {

        "Толстой": tolstoy_train[:train_size],

        "Достоевский": dostoevsky_train[:train_size]
    }

    test_data = {

        "Толстой": tolstoy_test[:test_size],

        "Достоевский": dostoevsky_test[:test_size]
    }

    print("\n========== РАЗДЕЛЕНИЕ ДАННЫХ ==========")

    print("Обучающих предложений на автора:", train_size)

    print("Проверочных предложений на автора:", test_size)

    # --------------------------------------
    # 4. Считаем частоты слов
    # --------------------------------------

    class_word_counts = {}

    class_total_words = {}

    for author, sentences in train_data.items():

        counts = Counter()

        for sentence in sentences:
            counts.update(sentence)

        class_word_counts[author] = counts

        class_total_words[author] = sum(
            counts.values()
        )

    # Словарь формируется только
    # на обучающей выборке

    vocab = set()

    for counts in class_word_counts.values():
        vocab.update(counts.keys())

    UNK = "<unk>"

    vocab.add(UNK)

    vocab_size = len(vocab)

    print("\nРазмер словаря:", vocab_size)

    # --------------------------------------
    # 5. Реализуем Naive Bayes
    # --------------------------------------

    class NaiveBayes:

        def __init__(self, alpha=1.0):

            self.alpha = alpha

        def fit(self, train_data):

            self.classes = list(train_data.keys())

            self.word_counts = {}

            self.total_words = {}

            self.doc_counts = {}

            self.vocab = set()

            for author, sentences in train_data.items():

                counts = Counter()

                for sentence in sentences:

                    counts.update(sentence)

                self.word_counts[author] = counts

                self.total_words[author] = sum(
                    counts.values()
                )

                self.doc_counts[author] = len(sentences)

                self.vocab.update(counts.keys())

            self.vocab.add(UNK)

            self.vocab_size = len(self.vocab)

            self.total_docs = sum(
                self.doc_counts.values()
            )

            return self

        def predict_one(self, sentence):

            scores = {}

            for author in self.classes:

                # Априорная вероятность класса
                prior = (
                    self.doc_counts[author]
                    / self.total_docs
                )

                score = math.log(prior)

                denominator = (
                    self.total_words[author]
                    + self.alpha * self.vocab_size
                )

                # Вероятности слов с Laplace smoothing
                counts = Counter(
                    word if word in self.vocab else UNK
                    for word in sentence
                )

                for word, frequency in counts.items():

                    word_probability = (
                        self.word_counts[author][word]
                        + self.alpha
                    ) / denominator

                    score += (
                        frequency
                        * math.log(word_probability)
                    )

                scores[author] = score

            return max(
                scores,
                key=scores.get
            )

    # --------------------------------------
    # 6. Обучаем классификатор
    # --------------------------------------

    print("\n========== ОБУЧЕНИЕ NAIVE BAYES ==========")

    classifier = NaiveBayes(
        alpha=1.0
    )

    classifier.fit(train_data)

    print("Классификатор обучен!")

    # --------------------------------------
    # 7. Проверяем на отложенных предложениях
    # --------------------------------------

    print("\n========== ПРОВЕРКА КЛАССИФИКАТОРА ==========")

    labels = [
        "Толстой",
        "Достоевский"
    ]

    confusion = {
        actual: {
            predicted: 0
            for predicted in labels
        }
        for actual in labels
    }

    correct = 0

    total = 0

    sample_predictions = []

    for actual_author, sentences in test_data.items():

        for sentence in sentences:

            predicted_author = classifier.predict_one(
                sentence
            )

            confusion[actual_author][predicted_author] += 1

            total += 1

            if predicted_author == actual_author:
                correct += 1

            # Сохраняем несколько примеров
            if len(sample_predictions) < 10:

                sample_predictions.append({

                    "actual": actual_author,

                    "predicted": predicted_author,

                    "correct": predicted_author == actual_author,

                    "sentence": " ".join(sentence[:30])
                })

    accuracy = correct / total

    # --------------------------------------
    # 8. Метрики по каждому автору
    # --------------------------------------

    metrics = {}

    recalls = []

    for author in labels:

        true_positive = confusion[author][author]

        support = sum(
            confusion[author].values()
        )

        predicted_total = sum(
            confusion[actual][author]
            for actual in labels
        )

        recall = (
            true_positive / support
            if support else 0
        )

        precision = (
            true_positive / predicted_total
            if predicted_total else 0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall else 0
        )

        metrics[author] = {

            "precision": precision,

            "recall": recall,

            "f1": f1,

            "correct": true_positive,

            "total": support
        }

        recalls.append(recall)

    balanced_accuracy = sum(recalls) / len(recalls)

    # --------------------------------------
    # 9. Формируем результат
    # --------------------------------------

    result = {

        "corpora": {

            "Tolstoy": URL,

            "Dostoevsky": dostoevsky_url
        },

        "method": "Multinomial Naive Bayes",

        "alpha": classifier.alpha,

        "vocab_size": classifier.vocab_size,

        "train_sentences_per_author": train_size,

        "test_sentences_per_author": test_size,

        "accuracy": accuracy,

        "balanced_accuracy": balanced_accuracy,

        "confusion_matrix": confusion,

        "metrics_by_author": metrics,

        "sample_predictions": sample_predictions
    }

    # --------------------------------------
    # 10. Сохраняем JSON
    # --------------------------------------

    save_json(
        result,
        "naive_bayes.json"
    )

    # --------------------------------------
    # 11. Выводим результаты
    # --------------------------------------

    print("\n========== РЕЗУЛЬТАТЫ NAIVE BAYES ==========")

    print(f"Accuracy: {accuracy:.4f}")

    print(f"Balanced accuracy: {balanced_accuracy:.4f}")

    print("\nМетрики по авторам:")

    for author, values in metrics.items():

        print(f"\n{author}:")

        print(
            f"Precision: {values['precision']:.4f}"
        )

        print(
            f"Recall: {values['recall']:.4f}"
        )

        print(
            f"F1: {values['f1']:.4f}"
        )

    print("\nМатрица ошибок:")

    for actual in labels:

        print(
            actual,
            confusion[actual]
        )

    print("\nПримеры классификации:")

    for item in sample_predictions:

        print(
            f"Факт: {item['actual']} | "
            f"Прогноз: {item['predicted']} | "
            f"Верно: {item['correct']}"
        )

    print("\nNaive Bayes успешно завершён!")


# ==========================================
# 10. ОСНОВНОЙ ЗАПУСК
# ==========================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--fast",
        action="store_true",
        help="Быстрый режим: минимум 200 BPE-слияний"
    )

    parser.add_argument(
        "--bonus-trigram",
        action="store_true",
        help="Запустить триграммный эксперимент"
    )

    parser.add_argument(
        "--bonus-bpe",
        action="store_true",
        help="Сравнить BPE с 300, 1500 и 5000 слияний"
    )

    parser.add_argument(
        "--bonus-naive-bayes",
        action="store_true",
        help="Запустить классификацию авторов"
    )

    args = parser.parse_args()

    start_time = time.time()

    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    words, train_words, val_words, word_counts = load_corpus()

    print("\n========== ОБУЧЕНИЕ BIGRAM ==========")

    model = BigramLanguageModel(
        alpha=ALPHA,
        seed=SEED
    )

    model.fit(train_words)

    print("Размер словаря:", model.vocab_size)
    print("Уникальных биграмм:", len(model.bigram_counts))

    bigram_result = evaluate_bigram(
        model,
        words,
        train_words,
        val_words
    )

    save_json(
        bigram_result,
        "bigram.json"
    )

    # BPE: 200 в fast, 1500 в полном режиме
    num_merges = 200 if args.fast else 1500

    print(
        f"\nРежим BPE: {num_merges} слияний"
    )

    bpe_result = build_bpe_artifact(
        words,
        word_counts,
        num_merges
    )

    save_json(
        bpe_result,
        "bpe.json"
    )

    if args.bonus_trigram:
        run_trigram_bonus(
            train_words,
            val_words
        )

    if args.bonus_bpe:
        run_bpe_comparison(
            words,
            word_counts
        )

    if args.bonus_naive_bayes:
        run_naive_bayes_bonus()

    print("\n========== ИТОГ ==========")

    print("Всего слов:", len(words))

    print(
        "Perplexity alpha=0.01:",
        bigram_result["perplexity"]["0.01"]
    )

    print(
        "BPE слияний:",
        bpe_result["num_merges"]
    )

    print(
        "BPE токенов на слово:",
        round(
            bpe_result["stats"]["tokens_per_word"],
            4
        )
    )

    print(
        "Время выполнения:",
        round(time.time() - start_time, 2),
        "сек."
    )

    print("\nОБЯЗАТЕЛЬНАЯ ЧАСТЬ ЗАВЕРШЕНА!")


if __name__ == "__main__":
    main()
