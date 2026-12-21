from .constants import SPECIAL_TOKENS
from .gpt import GPT
from .tokenizer import Tokenizer
from random import random
from .attention import AttentionHead
from .matrix import Matrix
from dataclasses import dataclass

@dataclass
class GenerationConfig:
    max_new_tokens: int = 50
    max_context_length: int = 256
    temperature: float = 1.0
    top_k: int | None = None
    top_p: float = 1.0

class Generator:
    def __init__(self, model: GPT, tokenizer: Tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    def generate(self, prompt: str, config: GenerationConfig) -> str:
        tokens = self.tokenizer.encode(prompt)
        if not tokens:
            raise ValueError("Empty prompt")
        for i in range(config.max_new_tokens):
            logits = self.model.forward(tokens[-config.max_context_length:])
            if config.temperature == 0:
                next_token = self.greedy(logits.matrix[-1])

            else:
                probabilities = self.temperature(logits.matrix[-1], config.temperature)

                if config.top_k is not None:
                    probabilities = self.top_k(probabilities, config.top_k)

                if config.top_p != 1.0:
                    probabilities = self.top_p(probabilities, config.top_p)

                next_token = self.sample(probabilities)
            if next_token == SPECIAL_TOKENS["<EOS>"]:
                break
            tokens.append(next_token)

        answer = self.tokenizer.decode(tokens)

        if len(answer) < len(prompt):
            raise ValueError("Error in decoding")
        if len(answer) == len(prompt):
            return ""

        answer = answer[len(prompt):]

        return answer


    @staticmethod
    def sample(probabilities: list[float]) -> int:
        seed = random()
        summa = 0
        for i in range(len(probabilities)):
            summa += probabilities[i]
            if summa > seed:
                return i

        raise ValueError("Incorrect probability")

    @staticmethod
    def greedy(logits: list[float]) -> int:
        token_id = 0
        max_logit = logits[0]
        for i in range(len(logits)):
            if logits[i] > max_logit:
                max_logit = logits[i]
                token_id = i

        return token_id

    @staticmethod
    def temperature(logits: list[float], temperature: float = 1.0) -> list[float]:
        if not isinstance(temperature, (int, float)) or temperature <= 0.0:
            raise ValueError("Invalid temperature value")

        vector = Matrix.from_list([logits])
        vector = vector/temperature
        probabilities = AttentionHead.softmax(vector)
        return probabilities.matrix[0]

    @staticmethod
    def top_k(probabilities: list[float], k: int) -> list[float]:
        if not isinstance(k, int) or not 0 < k <= len(probabilities):
            raise ValueError("Invalid k value")

        saved = sorted(enumerate(probabilities), reverse=True, key=lambda x: x[1])[:k]
        top_k = [0 for _ in range(len(probabilities))]
        summa = 0
        for i in saved:
            top_k[i[0]] = i[1]
            summa += i[1]
        for i in range(len(top_k)):
            top_k[i] /= summa
        return top_k

    @staticmethod
    def top_p(probabilities: list[float], p: float) -> list[float]:
        if not isinstance(p, (int, float)) or not 0 < p <= 1:
            raise ValueError("Invalid p value")

        top_p = [0 for _ in range(len(probabilities))]
        summa = 0
        for i in sorted(enumerate(probabilities), key=lambda x: x[1], reverse=True):
            summa += i[1]
            top_p[i[0]] = i[1]
            if summa >= p:
                break

        for i in range(len(top_p)):
            top_p[i] /= summa

        return top_p