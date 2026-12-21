from .trie import Trie


class Tokenizer:
    def __init__(self):
        self.root: Trie = Trie()
        self.tokens = {}

    def encode(self, text: str) -> list[int] | None:
        if not text:
            return None

        if not isinstance(text, str):
            raise TypeError("Incorrect type of input data")

        length = len(text)
        index = 0
        tokens = []

        while index < length:
            try:
                token, index = self.root.get_token_id(text, index)
                tokens.append(token)
            except KeyError:
                raise NameError("Unknown symbol")

        return tokens

    def decode(self, tokens: list[int]) -> str | None:
        if not tokens:
            return None

        if not isinstance(tokens, list):
            raise TypeError("Incorrect type of input data")

        sentence: str = ""

        for token in tokens:
            if token not in self.tokens:
                raise NameError("Unknown token")

            sentence += self.tokens[token]

        return sentence

    def new_token(self, name: str, token_id: int) -> None:
        if not name or not isinstance(name, str) or not isinstance(token_id, int):
            raise TypeError("Incorrect type of input data")

        if name in self.tokens.values() or self.tokens.get(token_id) is not None:
            raise NameError("Token already exists")

        self.root.insert(name, token_id)
        self.tokens[token_id] = name

    @classmethod
    def load(cls, tokens: dict):
        if not isinstance(tokens, dict):
            raise TypeError("Incorrect type of input data")

        tokenizer = cls()
        for token_id, token in tokens.items():
            tokenizer.new_token(token, int(token_id))

        return tokenizer


    def save(self):
        return self.tokens
