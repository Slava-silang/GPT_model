from __future__ import annotations

from random import uniform
from typing import Literal


class Matrix:
    def __init__(self, rows, columns, items: list[float]) -> None:
        self.rows = rows
        self.columns = columns
        self.matrix = [[0 for _ in range(columns)] for _ in range(rows)]
        index = 0
        for i in range(rows):
            for j in range(columns):
                if index > len(items) - 1:
                    break
                self.matrix[i][j] = items[index]
                index += 1

    @classmethod
    def from_list(cls, items: list[list[float]]) -> Matrix:
        return cls(
            rows=len(items),
            columns=len(items[0]),
            items=[i for item in items for i in item],
        )

    @classmethod
    def random(cls, rows: int, columns: int) -> Matrix:
        return cls(rows, columns, [uniform(-1, 1) for _ in range(rows * columns)])

    @classmethod
    def lecun_uniform(cls, rows: int, columns: int) -> Matrix:
        d = (3 / rows) ** 0.5
        return cls(rows, columns, [uniform(-d, d) for _ in range(rows * columns)])

    def shape(self) -> tuple[int, int]:
        return self.rows, self.columns

    def to_vector(self) -> list[float]:
        return [i for item in self.matrix for i in item]

    def __matmul__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented

        return Matrix.matrix_multiply(self, other)

    def __add__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented

        return Matrix.add_matrix(self, other)

    def __truediv__(self, other):
        if not isinstance(other, (float, int)):
            return NotImplemented

        new_matrix = Matrix.from_list(self.matrix)

        for i in range(new_matrix.rows):
            for j in range(new_matrix.columns):
                new_matrix.matrix[i][j] /= other

        return new_matrix

    def __sub__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented

        return self @ other / (-1.0)

    def __repr__(self):
        matrix = ""
        for row in self.matrix:
            matrix += "".join(str(i) + " " for i in row) + "\n"
        return matrix

    def __mul__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented

        if self.shape() != other.shape():
            raise ValueError("Matrices can not be multiplied")

        return Matrix.from_list(
            [
                [self.matrix[i][j] * other.matrix[i][j] for j in range(other.columns)]
                for i in range(other.rows)
            ]
        )

    def __getitem__(self, item) -> list[float]:
        if not isinstance(item, int):
            return NotImplemented

        if item >= self.rows:
            raise IndexError

        return self.matrix[item]

    def __radd__(self, other: int | Literal[0]) -> Matrix:
        if other == 0:
            return self
        return NotImplemented

    @staticmethod
    def transpose(matrix: Matrix) -> Matrix:
        new_matrix = Matrix(matrix.columns, matrix.rows, [])
        for i in range(matrix.rows):
            for j in range(matrix.columns):
                new_matrix.matrix[j][i] = matrix.matrix[i][j]
        return new_matrix

    @staticmethod
    def matrix_multiply(matrix1: Matrix, matrix2: Matrix) -> Matrix:
        rows = matrix1.rows
        columns = matrix2.columns

        if matrix1.columns != matrix2.rows:
            raise ValueError("This matrices can not be multiplied")

        new_matrix = [
            sum(
                matrix1.matrix[k][i] * matrix2.matrix[i][j] for i in range(matrix2.rows)
            )
            for k in range(matrix1.rows)
            for j in range(matrix2.columns)
        ]

        return Matrix(rows, columns, new_matrix)

    @staticmethod
    def add_matrix(matrix1: Matrix, matrix2: Matrix) -> Matrix:
        if matrix1.rows != matrix2.rows or matrix1.columns != matrix2.columns:
            raise ValueError("This matrices can not be added")

        new_matrix = [
            matrix1.matrix[i][j] + matrix2.matrix[i][j]
            for i in range(matrix1.rows)
            for j in range(matrix1.columns)
        ]

        return Matrix(matrix1.rows, matrix1.columns, new_matrix)

    @staticmethod
    def concatenation(matrices: list[Matrix]) -> Matrix:
        if not isinstance(matrices, list) or not matrices:
            raise TypeError("Incorrect type for concatenation")
        new_matrix = []

        for matrix in matrices:
            if matrix.rows != matrices[0].rows:
                raise ValueError("This matrices can not be concatenated")

        for i in range(matrices[0].rows):
            new_matrix.append([])
            for j in range(len(matrices)):
                new_matrix[i].extend(matrices[j].matrix[i])

        return Matrix.from_list(new_matrix)

    @staticmethod
    def deconcatenation(matrix: Matrix, num: int) -> list[Matrix]:
        if not isinstance(matrix, Matrix):
            raise TypeError("Incorrect type for deconcatenation")
        if not isinstance(num, int) or num <= 0:
            raise ValueError("Incorrect num for deconcatenation")
        if matrix.columns % num != 0:
            raise ValueError(f"Can not deconcatenate matrix in {num} parts")

        matrices: list[Matrix] = []
        columns = matrix.columns // num
        for i in range(num):
            X = []
            for j in range(matrix.rows):
                for k in range(columns):
                    X.append(matrix[j][k + i*columns])
            matrices.append(Matrix(matrix.rows, columns, X))

        return matrices

    @staticmethod
    def derivative_of_matrix_multiplication(
        X: Matrix, Y: Matrix, result: Matrix
    ) -> tuple[Matrix, Matrix]:
        """Return the partial derivatives of the result with respect to X and Y"""
        if (
            not isinstance(X, Matrix)
            or not isinstance(Y, Matrix)
            or not isinstance(result, Matrix)
        ):
            raise TypeError("Incorrect type for derivative_of_matrix_multiplication")

        X_diff = result @ Matrix.transpose(Y)
        Y_diff = Matrix.transpose(X) @ result

        return X_diff, Y_diff
