from math import sqrt

from .matrix import Matrix


class RMSNorm:
    def __init__(self, embedding_dim: int, eps: float = 1e-6) -> None:
        if (
            not isinstance(eps, float)
            or eps < 0
            or not isinstance(embedding_dim, int)
            or embedding_dim < 0
        ):
            raise TypeError("Incorrect input")

        self.embedding_dim = embedding_dim
        self.eps = eps
        self.gamma = [1 for _ in range(embedding_dim)]

    def forward(self, matrix: Matrix) -> Matrix:
        if not isinstance(matrix, Matrix):
            raise TypeError("Incorrect type")

        if matrix.shape()[1] != self.embedding_dim:
            raise ValueError("Incorrect shape")

        new_matrix = Matrix(*matrix.shape(), [])

        for i in range(matrix.rows):
            summation = 0
            for j in range(matrix.columns):
                summation += matrix.matrix[i][j] ** 2
            denominator = sqrt(summation / self.embedding_dim + self.eps)
            for j in range(matrix.columns):
                new_matrix.matrix[i][j] = (
                    matrix.matrix[i][j] * self.gamma[j] / denominator
                )

        return new_matrix

    @classmethod
    def load(cls, embedding_dim: int, data: dict):
        norm = cls(embedding_dim, data.get("eps", 1e-6))
        norm.gamma = data["gamma"]
        return norm

    def save(self):
        return {
            "gamma": self.gamma,
            "eps": self.eps,
        }
