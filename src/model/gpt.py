from dataclasses import dataclass

from .embedding import Embedding
from .lm_head import LMHead
from .matrix import Matrix
from .normalization import RMSNorm
from .transformer_block import TransformerBlock


@dataclass
class GPTConfig:
    vocab_size: int
    embedding_dim: int
    hidden_dim: int
    num_layers: int
    num_heads: int


class GPT:
    def __init__(self, config: GPTConfig):
        self.config = config
        self.embedding: Embedding | None = None
        self.blocks: list[TransformerBlock] = []
        self.normalization: RMSNorm | None = None
        self.lm_head: LMHead | None = None

    def forward(self, token_ids: list[int], *, training: bool = False) -> Matrix:
        if (
            not self.embedding
            or not self.blocks
            or not self.normalization
            or not self.lm_head
        ):
            raise ValueError("Model are not initialized")

        vectors = Matrix.from_list(self.embedding.forward(token_ids, training=training))
        for i in range(self.config.num_layers):
            vectors = self.blocks[i].forward(vectors, training=training)

        vectors = self.normalization.forward(vectors, training=training)
        vectors = self.lm_head.forward(vectors, training=training)

        return vectors

    def backward(self, G: Matrix) -> dict:
        if (
            not self.embedding
            or not self.blocks
            or not self.normalization
            or not self.lm_head
        ):
            raise ValueError("Model are not initialized")

        X_diff, W_out = self.lm_head.backward(G)
        X_diff, gamma = self.normalization.backward(X_diff)
        blocks = [{} for _ in range(len(self.blocks))]
        for i in range(len(self.blocks)-1, -1, -1):
            X_diff, block = self.blocks[i].backward(X_diff)
            blocks[i] = block
        emb = self.embedding.backward(X_diff)
        return {
            "W_out": W_out,
            "blocks": blocks,
            "gamma": gamma,
            "emb": emb,
        }

    @classmethod
    def random(cls, config: GPTConfig) -> "GPT":
        model = cls(config)
        model.embedding = Embedding(config.embedding_dim)
        model.embedding.random([i for i in range(config.vocab_size)])
        model.blocks.extend(
            [
                TransformerBlock.random(
                    config.embedding_dim, config.hidden_dim, config.num_heads
                )
                for _ in range(config.num_layers)
            ]
        )
        model.normalization = RMSNorm(config.embedding_dim)
        model.lm_head = LMHead.random(config.embedding_dim, config.vocab_size)
        return model

    @classmethod
    def load(cls, config: GPTConfig, data: dict) -> "GPT":
        model = cls(config)
        model.embedding = Embedding.load(model.config.embedding_dim, data["embedding"])
        for i in range(model.config.num_layers):
            model.blocks.append(
                TransformerBlock.load(
                    model.config.embedding_dim,
                    model.config.hidden_dim,
                    model.config.num_heads,
                    data["blocks"][i],
                )
            )
        model.normalization = RMSNorm.load(
            model.config.embedding_dim, data["final_norm"]
        )
        model.lm_head = LMHead.load(
            model.config.embedding_dim, model.config.vocab_size, data["lm_head"]
        )
        return model

    def save(self) -> dict:
        if (
            not self.embedding
            or not self.blocks
            or not self.normalization
            or not self.lm_head
        ):
            raise ValueError("Model are not initialized")

        return {
            "embedding": self.embedding.save(),
            "blocks": [block.save() for block in self.blocks],
            "final_norm": self.normalization.save(),
            "lm_head": self.lm_head.save(),
        }
