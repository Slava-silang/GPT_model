from pathlib import Path

from model.constants import SPECIAL_TOKENS
from model.tokenizer import Tokenizer


class VocabularyBuilder:
    def __init__(self, vocab_size: int, max_token_len: int = 5, min_frequency: int = 3):
        self.vocab_size = vocab_size
        self.max_token_len = max_token_len
        self.min_frequency = min_frequency

    def build_vocabulary(self, files: list[str | Path]):
        elements, count = self.solo_elements(files)
        special_len = len(SPECIAL_TOKENS)
        vocabulary = {value: key for key, value in SPECIAL_TOKENS.items()} | {
            value + special_len: key for key, value in elements.items()
        }
        count += special_len
        tokenizer = Tokenizer.load(vocabulary)
        while count < self.vocab_size:
            new_tokens = {}
            texts = []
            for file in files:
                with open(file, "r", encoding="utf-8") as f:
                    text = f.read()
                    texts.append(tokenizer.encode(text))
                    pairs = self.count_pairs(vocabulary, texts[-1])
                    for pair, frequency in pairs.items():
                        new_tokens[pair] = new_tokens.get(pair, 0) + frequency
            best_candidate: str | None = None
            best_score = 0
            for pair, frequency in sorted(
                list(new_tokens.items()), key=lambda x: x[1], reverse=True
            ):
                if frequency < self.min_frequency:
                    break
                score = 0
                name = tokenizer.decode([*pair])
                for text in texts:
                    score += self.candidate_score(text, pair)

                if score > best_score and name not in SPECIAL_TOKENS:
                    best_score = score
                    best_candidate = name

            if best_candidate is not None:
                vocabulary[count] = best_candidate
                tokenizer.new_token(best_candidate, count)
                count += 1
            else:
                break

        return vocabulary

    def count_pairs(
        self, vocabulary: dict[int, str], tokens: list[int]
    ) -> dict[tuple[int, int], int]:
        pairs = {}

        for i in range(len(tokens) - 1):
            if (
                len(vocabulary[tokens[i]]) + len(vocabulary[tokens[i + 1]])
                > self.max_token_len
            ):
                continue
            pairs[(tokens[i], tokens[i + 1])] = (
                pairs.get((tokens[i], tokens[i + 1]), 0) + 1
            )

        return pairs

    @staticmethod
    def solo_elements(files: list[str | Path]) -> tuple[dict[str, int], int]:
        vocabulary = {}
        count = 0
        for file in files:
            with open(file, mode="r", encoding="utf-8") as f:
                for line in f:
                    for char in line:
                        if char not in vocabulary:
                            vocabulary[char] = count
                            count += 1
        return vocabulary, count

    @staticmethod
    def candidate_score(tokens: list[int], pair: tuple[int, int]) -> int:
        first, second = 0, 1
        length = len(tokens)
        new_length = length
        while second < length:
            if (tokens[first], tokens[second]) == pair:
                new_length -= 1
                first += 2
                second += 2
            else:
                first += 1
                second += 1
        return length - new_length
