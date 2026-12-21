from .attention import MultiHeadAttention
from .feed_forward import FeedForward
from .matrix import Matrix
from .normalization import RMSNorm


class TransformerBlock:
    def __init__(self, embedding_dim: int, hidden_dim: int, num_heads: int):
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.attention = MultiHeadAttention(embedding_dim, num_heads)
        self.normalization1 = RMSNorm(embedding_dim)
        self.normalization2 = RMSNorm(embedding_dim)
        self.feedforward = FeedForward(embedding_dim, hidden_dim)

    def forward(self, matrix: Matrix) -> Matrix:
        H = matrix + self.attention.forward(self.normalization1.forward(matrix))
        return H + self.feedforward.forward(self.normalization2.forward(H))

    @classmethod
    def random(cls, embedding_dim: int, hidden_dim: int, num_heads: int):
        block = cls(embedding_dim, hidden_dim, num_heads)
        block.attention = MultiHeadAttention.random(embedding_dim, num_heads)
        block.feedforward = FeedForward.random(embedding_dim, hidden_dim)

        return block

    @classmethod
    def load(cls, embedding_dem: int, hidden_dim: int, num_heads: int, data: dict):
        block = cls(embedding_dem, hidden_dim, num_heads)
        block.normalization1 = RMSNorm.load(embedding_dem, data["norm1"])
        block.normalization2 = RMSNorm.load(embedding_dem, data["norm2"])
        block.feedforward = FeedForward.load(
            embedding_dem, hidden_dim, data["feedforward"]
        )
        block.attention = MultiHeadAttention.load(
            embedding_dem, num_heads, data["attention"]
        )
        return block

    def save(self):
        return {
            "norm1": self.normalization1.save(),
            "norm2": self.normalization2.save(),
            "feedforward": self.feedforward.save(),
            "attention": self.attention.save(),
        }
