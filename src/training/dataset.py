import random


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

        prompt = self.tokens[idx : idx + self.context_length]
        answer = self.tokens[idx + 1 : idx + 1 + self.context_length]

        return prompt, answer

    @classmethod
    def split(
        cls, tokens: list[int], context_length: int, train_ratio: float
    ) -> tuple["Dataset", "Dataset"]:
        if not isinstance(tokens, list):
            raise TypeError
        if context_length <= 0:
            raise ValueError("Context length must be positive")
        if not 0 < train_ratio <= 1:
            raise ValueError("Train ratio must be positive probability")

        split_index = int(len(tokens) * train_ratio)
        train = cls(tokens[:split_index], context_length)
        validation = cls(tokens[split_index:], context_length)

        return train, validation


class DataLoader:
    def __init__(self, dataset: Dataset, batch_size: int, shuffle: bool = False):
        if not isinstance(dataset, Dataset):
            raise TypeError

        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("Batch size must be positive")

        if not isinstance(shuffle, bool):
            raise TypeError

        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self) -> int:
        return len(self.dataset) // self.batch_size + (1 if len(self.dataset) % self.batch_size != 0 else 0)

    def __iter__(self):
        x = []
        y = []
        index = list(range(len(self.dataset)))

        if self.shuffle:
            random.shuffle(index)

        for idx in index:
            prompt, answer = self.dataset[idx]
            x.append(prompt)
            y.append(answer)

            if len(x) == self.batch_size:
                yield x, y
                y = []
                x = []

        if x and y:
            yield x, y
