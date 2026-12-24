from math import isclose

from model.activations import SiLU
from model.matrix import Matrix


def test_silu():
    X = Matrix.from_list([[-1000, -1], [0, 1000]])
    silu = SiLU()
    result = silu.forward(X=X)
    expected = Matrix.from_list([[0, -0.268941], [0, 1000]])

    assert result.shape() == expected.shape()

    for i in range(result.rows):
        for j in range(result.columns):
            assert isclose(result.matrix[i][j], expected.matrix[i][j], abs_tol=1e-3)
