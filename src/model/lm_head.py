from .matrix import Matrix


class LMHead:
    def __init__(self, embedding_dim: int, vocab_size: int):
        if (
            not isinstance(embedding_dim, int)
            or not isinstance(vocab_size, int)
            or embedding_dim < 1
            or vocab_size < 1
        ):
            raise ValueError("Incorrect arguments")
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
        self.W_out: Matrix | None = None
        self.cache_X: Matrix | None = None

    def forward(self, matrix: Matrix, *, training: bool = False) -> Matrix:
        if self.W_out is None:
            raise ValueError("LM Head are not initialized")

        if not isinstance(matrix, Matrix):
            raise ValueError("Incorrect arguments")

        if training:
            self.cache_X = matrix

        return matrix @ self.W_out

    def backward(self, G: Matrix) -> tuple[Matrix, Matrix]:
        if self.W_out is None or self.cache_X is None:
            raise ValueError("LM Head are not initialized")

        X_diff = G @ Matrix.transpose(self.W_out)
        W_diff = Matrix.transpose(self.cache_X) @ G

        return X_diff, W_diff

    @classmethod
    def random(cls, embedding_dim: int, vocab_size: int) -> "LMHead":
        lm_head = cls(embedding_dim, vocab_size)
        lm_head.W_out = Matrix.lecun_uniform(embedding_dim, vocab_size)
        return lm_head

    @classmethod
    def load(cls, embedding_dim: int, vocab_size: int, data: dict) -> "LMHead":
        lm_head = cls(embedding_dim, vocab_size)
        lm_head.W_out = Matrix.from_list(data["W_out"])
        return lm_head

    def save(self) -> dict:
        if not self.W_out:
            raise ValueError("LM Head are not initialized")
        return {
            "W_out": self.W_out.matrix,
        }
