from math import exp

from .matrix import Matrix


def silu(matrix: Matrix) -> Matrix:
    new_matrix = Matrix.from_list(matrix.matrix)
    for i in range(matrix.rows):
        for j in range(matrix.columns):
            element = new_matrix.matrix[i][j]
            if element >= 0:
                new_matrix.matrix[i][j] = element / (1 + exp(-element))
            else:
                e = exp(element)
                new_matrix.matrix[i][j] = element * e / (1 + e)

    return new_matrix
