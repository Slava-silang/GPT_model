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
        self.X_cache: Matrix | None = None
        self.gate_cache: Matrix | None = None
        self.up_cache: Matrix | None = None

    def forward(self, matrix: Matrix, *, training: bool = False) -> Matrix:
        if not isinstance(matrix, Matrix):
            raise TypeError("Invalid arguments")

        if not self.W_up or not self.W_down or not self.W_gate:
            raise ValueError("Feed forward is not initialized")

        if training:
            self.X_cache = matrix

        gate = self.silu.forward(matrix @ self.W_gate, training=training)
        if training:
            self.gate_cache = gate
        up = matrix @ self.W_up
        if training:
            self.up_cache = up

        return (gate * up) @ self.W_down

    def backward(self, G: Matrix) -> tuple[Matrix, dict[str, Matrix]]:
        if not isinstance(G, Matrix):
            raise TypeError("Invalid arguments")

        if not self.X_cache or not self.up_cache or not self.gate_cache:
            raise ValueError("Feed forward backward is not initialized")

        if not self.W_up or not self.W_down or not self.W_gate:
            raise ValueError("Feed forward is not initialized")

        B = self.gate_cache
        C = self.up_cache
        D = B * C
        D_diff, W_down_diff = Matrix.derivative_of_matrix_multiplication(
            D, self.W_down, G
        )
        B_diff = D_diff * C
        C_diff = D_diff * B
        X_up_diff, W_up_diff = Matrix.derivative_of_matrix_multiplication(
            self.X_cache, self.W_up, C_diff
        )
        A_diff = self.silu.backward(B_diff)
        X_gate_diff, W_gate_diff = Matrix.derivative_of_matrix_multiplication(
            self.X_cache, self.W_gate, A_diff
        )
        return X_gate_diff + X_up_diff, {"W_gate": W_gate_diff, "W_up": W_up_diff, "W_down": W_down_diff}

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
