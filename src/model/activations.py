from math import exp

from .matrix import Matrix


class SiLU:
    def __init__(self):
        self.diff_f: Matrix | None = None

    def forward(self, X: Matrix, *, training: bool = False) -> Matrix:
        if not isinstance(X, Matrix):
            raise TypeError("SiLU expects a matrix")
        new_matrix = []
        diff_f = []
        for i in range(X.rows):
            new_matrix.append([])
            if training:
                diff_f.append([])
            for j in range(X.columns):
                sigma = self.sigmoid(X[i][j])
                new_matrix[i].append(sigma * X[i][j])
                if training:
                    diff_f[i].append(sigma + new_matrix[i][j] * (1.0 - sigma))

        if training:
            self.diff_f = Matrix.from_list(diff_f)

        return Matrix.from_list(new_matrix)

    def backward(self, G: Matrix) -> Matrix:
        if not isinstance(G, Matrix):
            raise TypeError("SiLU expects a matrix")

        if not self.diff_f:
            raise ValueError("SiLU does not have before matrix")

        return G * self.diff_f

    @staticmethod
    def sigmoid(x: float) -> float:
        if not isinstance(x, (float, int)):
            raise TypeError("Sigmoid expects float or int")

        if x >= 0:
            return 1 / (1 + exp(-x))
        e = exp(x)
        return e / (1 + e)
