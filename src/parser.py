from pathlib import Path
from .constants import SPECIAL_TOKENS
from .tokenizer import Tokenizer

class VocabularyBuilder:
    def __init__(self, vocab_size: int, max_token_len: int = 5, min_frequency: int = 3):
        self.vocab_size = vocab_size
        self.max_token_len = max_token_len
        self.min_frequency = min_frequency

    def count_frequencies(self, line: str) -> dict[str, int]:
        frequencies = {}
        length: int = len(line)

        for i in range(length):
            string = ""
            for j in range(i, min(length, i + self.max_token_len)):
                string += line[j]
                if string in SPECIAL_TOKENS:
                    break
                frequencies[string] = frequencies.get(string, 0) + 1

        return frequencies

    def build_vocab(self, files: list[Path | str]) -> dict[str, str]:
        vocabulary = {}
        count = 0

        tokens = {}

        for file in files:
            with open(file, "r", encoding="utf-8") as f:
                for line in f:
                    frequencies = self.count_frequencies(line)
                    for name, frequency in frequencies.items():
                        tokens[name] = tokens.get(name, 0) + frequency

        for name, frequency in tokens.items():
            if frequency >= self.min_frequency or len(name) == 1:
                vocabulary[str(count)] = name
                count += 1

        return vocabulary

    @staticmethod
    def candidate_score(text: str, vocabulary: dict[int, str], candidate: str) -> int:
        tokenizer = Tokenizer.load(vocabulary)
        tokens = tokenizer.encode(text)
        tokenizer.new_token(candidate, len(tokenizer.tokens))
        new_tokens = tokenizer.encode(text)
        return len(tokens) - len(new_tokens)

