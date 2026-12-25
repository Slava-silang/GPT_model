import pytest

from model.matrix import Matrix


def test_creating_matrix():
    assert Matrix(2, 3, [1, 2, 3, 4, 5, 6]).matrix == [[1, 2, 3], [4, 5, 6]]
    assert Matrix(2, 3, [1, 2, 3, 4]).matrix == [[1, 2, 3], [4, 0, 0]]
    assert Matrix(2, 3, [1, 2, 3, 4, 5, 6, 7, 8]).matrix == [[1, 2, 3], [4, 5, 6]]


def test_transpose():
    assert Matrix.transpose(Matrix(2, 3, [1, 2, 3, 4, 5, 6])).matrix == [
        [1, 4],
        [2, 5],
        [3, 6],
    ]
    assert Matrix.transpose(Matrix(3, 2, [1, 3, 4, 2, 2, 1])).matrix == [
        [1, 4, 2],
        [3, 2, 1],
    ]


def test_matrix_multiply():
    matrix1 = Matrix(2, 3, [5, 4, 3, 2, 1, 0])
    matrix2 = Matrix(3, 2, [1, 3, 4, 2, 2, 1])
    new = Matrix.matrix_multiply(matrix1, matrix2)
    assert new.matrix == [[27, 26], [6, 8]]
    with pytest.raises(ValueError):
        matrix1.columns = 4
        Matrix.matrix_multiply(matrix1, matrix2)


def test_concatenation():
    matrix1 = Matrix.from_list([[1, 2], [3, 4]])
    matrix2 = Matrix.from_list([[5, 6], [7, 8]])

    result = Matrix.concatenation([matrix1, matrix2])

    assert result.matrix == [[1, 2, 5, 6], [3, 4, 7, 8]]


def test_matrix_adamard():
    matrix1 = Matrix.from_list([[1, 2], [3, 4]])
    matrix2 = Matrix.from_list([[5, 6], [7, 8]])

    assert (matrix1 * matrix2).shape() == matrix1.shape() == matrix2.shape()
    assert (matrix1 * matrix2).matrix == [[5, 12], [21, 32]]

def test_deconcatenation():
    matrix = Matrix.from_list([[1, 2, 3, 4], [5, 6, 7, 8]])
    matrices = Matrix.deconcatenation(matrix, 2)
    assert matrices[0].shape() == (2, 2)
    assert matrices[1].shape() == (2, 2)
    assert matrices[0].matrix == [[1, 2], [5, 6]]
    assert matrices[1].matrix == [[3, 4], [7, 8]]