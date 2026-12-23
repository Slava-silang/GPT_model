class Dataset:
    def __init__(self, tokens: list[int], context_length: int):
        if not isinstance(tokens, list):
            raise TypeError

        if context_length <= 0:
            raise ValueError("Context length must be positive")

        self.tokens = tokens
        self.context_length = context_length
        self.samples_count = len(self.tokens) - self.context_length

    def __len__(self) -> int:
        return self.samples_count if self.samples_count > 0 else 0

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        if idx < 0 or idx >= len(self):
            raise IndexError

        prompt = self.tokens[idx:idx+self.context_length]
        answer = self.tokens[idx+1:idx+1+self.context_length]

        return prompt, answer
