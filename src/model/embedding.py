from random import uniform

from model.matrix import Matrix


class Embedding:
    def __init__(self, embedding_dim):
        self.embedding_dim = embedding_dim
        self.vectors = {}
        self.tokens_cache: list[int] | None = None

    def forward(self, token_ids: list[int], *, training: bool = False) -> list[list[float | int]]:
        if not isinstance(token_ids, list):
            raise TypeError("Incorrect data")

        vectors = []

        for token_id in token_ids:
            if self.vectors.get(token_id) is not None:
                vectors.append(list(self.vectors[token_id]))

            else:
                raise KeyError(f"Token Id {token_id} does not exist")

        if training:
            self.tokens_cache = token_ids

        return vectors

    def backward(self, G: Matrix) -> Matrix:
        if not isinstance(G, Matrix):
            raise TypeError("Incorrect data")
        if not self.tokens_cache:
            raise ValueError("Embedding backward is not initialized")

        X_diff = Matrix(len(self.vectors), self.embedding_dim, [])
        for i in range(G.rows):
            for j in range(G.columns):
                X_diff[self.tokens_cache[i]][j] += G[i][j]

        return X_diff

    def random(self, token_ids: list[int], *, rewrite: bool = False) -> None:
        if not isinstance(token_ids, list):
            raise TypeError("Incorrect data")

        for token_id in token_ids:
            if token_id < 0:
                raise ValueError("Token Id cannot be negative")

            if self.vectors.get(token_id) is not None and not rewrite:
                raise ValueError(f"Token Id {token_id} already exists")

            d = (3 / self.embedding_dim) ** 0.5
            self.vectors[token_id] = [uniform(-d, d) for _ in range(self.embedding_dim)]

    @classmethod
    def load(cls, embedding_dim: int, vectors: dict) -> "Embedding":
        if isinstance(vectors, dict):
            embedding = cls(embedding_dim)
            embedding.vectors = {int(key): value for key, value in vectors.items()}
            return embedding
        else:
            raise TypeError("Incorrect data")

    def save(self) -> dict:
        return self.vectors
