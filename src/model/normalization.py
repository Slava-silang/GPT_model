from math import sqrt

from .matrix import Matrix


class RMSNorm:
    def __init__(self, embedding_dim: int, eps: float = 1e-6) -> None:
        if (
            not isinstance(eps, (float, int))
            or eps < 0
            or not isinstance(embedding_dim, int)
            or embedding_dim < 0
        ):
            raise TypeError("Incorrect input")

        self.embedding_dim = embedding_dim
        self.eps = eps
        self.gamma = [1 for _ in range(embedding_dim)]
        self.X_cache: Matrix | None = None

    def forward(self, matrix: Matrix, *, training: bool = False) -> Matrix:
        if not isinstance(matrix, Matrix):
            raise TypeError("Incorrect type")

        if matrix.shape()[1] != self.embedding_dim:
            raise ValueError("Incorrect shape")

        if training:
            self.X_cache = matrix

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

    def backward(self, G: Matrix) -> tuple[Matrix, list[float]]:
        if not isinstance(G, Matrix):
            raise TypeError("Incorrect type")

        if self.X_cache is None:
            raise ValueError("Normalization is not initialized")

        diff_X = []
        diff_gamma = [0 for _ in range(len(self.gamma))]

        for i in range(self.X_cache.rows):
            summa = 0
            for j in range(self.X_cache.columns):
                summa += self.X_cache.matrix[i][j] ** 2

            summa = summa / self.X_cache.columns + self.eps
            g_line = []
            root_summa = sqrt(summa)

            for j in range(self.X_cache.columns):
                diff_X.append(
                    G.matrix[i][j]
                    * (
                        (self.gamma[j] / root_summa)
                        * (
                            1
                            - self.X_cache.matrix[i][j] ** 2
                            / (self.X_cache.columns * summa)
                        )
                    )
                )
                g_line.append(
                    G.matrix[i][j]
                    * self.X_cache.matrix[i][j]
                    * self.gamma[j]
                    / (self.embedding_dim * summa * root_summa)
                )
                diff_gamma[j] += G.matrix[i][j] * (
                    self.X_cache.matrix[i][j] / root_summa
                )

            g_sum = sum(g_line)
            for j in range(self.X_cache.columns):
                diff_X[i * self.X_cache.columns + j] -= self.X_cache.matrix[i][j] * (
                    g_sum - g_line[j]
                )

        return Matrix(*self.X_cache.shape(), diff_X), diff_gamma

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
