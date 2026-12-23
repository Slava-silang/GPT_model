from math import isclose

from model.matrix import Matrix
from model.normalization import RMSNorm


def test_normalization():
    norm = RMSNorm(2)

    X = Matrix.from_list([[3, 4], [6, 8], [0, 0], [-3, -4]])

    result = norm.forward(X)
    assert result.shape() == (4, 2)
    expected = Matrix.from_list(
        [[0.8485, 1.1314], [0.8485, 1.1314], [0, 0], [-0.8485, -1.1314]]
    )
    for i in range(result.rows):
        for j in range(result.columns):
            assert isclose(result.matrix[i][j], expected.matrix[i][j], abs_tol=1e-4)
