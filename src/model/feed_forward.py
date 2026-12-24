from .activations import SiLU
from .matrix import Matrix


class FeedForward:
    def __init__(self, embedding_dim: int, hidden_dim: int):
        if (
            not isinstance(embedding_dim, int)
            or not isinstance(hidden_dim, int)
            or embedding_dim < 0
            or hidden_dim < 0
        ):
            raise TypeError("Invalid arguments")
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.W_gate: Matrix | None = None
        self.W_up: Matrix | None = None
        self.W_down: Matrix | None = None
        self.silu = SiLU()

    def forward(self, matrix: Matrix, *, training: bool = False) -> Matrix:
        if not isinstance(matrix, Matrix):
            raise TypeError("Invalid arguments")

        if not self.W_up or not self.W_down or not self.W_gate:
            raise ValueError("Feed forward is not initialized")

        gate = self.silu.forward(matrix @ self.W_gate, training=training)
        up = matrix @ self.W_up

        return (gate * up) @ self.W_down

    @classmethod
    def random(cls, embedding_dim: int, hidden_dim: int) -> "FeedForward":
        feed_forward = cls(embedding_dim, hidden_dim)

        feed_forward.W_up = Matrix.lecun_uniform(embedding_dim, hidden_dim)
        feed_forward.W_gate = Matrix.lecun_uniform(embedding_dim, hidden_dim)
        feed_forward.W_down = Matrix.lecun_uniform(hidden_dim, embedding_dim)

        return feed_forward

    @classmethod
    def load(cls, embedding_dem: int, hidden_dim: int, data: dict):
        feed_forward = cls(embedding_dem, hidden_dim)
        feed_forward.W_up = Matrix.from_list(data["W_up"])
        feed_forward.W_gate = Matrix.from_list(data["W_gate"])
        feed_forward.W_down = Matrix.from_list(data["W_down"])
        return feed_forward

    def save(self):
        if not self.W_up or not self.W_down or not self.W_gate:
            raise ValueError("Feed forward is not initialized")

        return {
            "W_up": self.W_up.matrix,
            "W_gate": self.W_gate.matrix,
            "W_down": self.W_down.matrix,
        }
