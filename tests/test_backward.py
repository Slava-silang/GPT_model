from math import isclose

from model.activations import SiLU
from model.embedding import Embedding
from model.lm_head import LMHead
from model.matrix import Matrix
from model.normalization import RMSNorm


def test_lm_head_backward() -> None:
    X = Matrix.from_list([[1, 2], [3, 4]])
    W = [[5, 6], [7, 8]]
    G = Matrix.from_list([[1, 2], [3, 4]])
    lm_head = LMHead.load(
        2,
        2,
        {
            "W_out": W,
        },
    )
    lm_head.forward(X, training=True)

    X_diff, W_diff = lm_head.backward(G)

    assert X_diff.shape() == (2, 2)
    assert W_diff.shape() == (2, 2)

    assert X_diff.matrix == [[17, 23], [39, 53]]
    assert W_diff.matrix == [[10, 14], [14, 20]]


def test_norm_backward() -> None:
    X = Matrix.from_list([[1, 2, 2], [2, -2, 1]])
    norm = RMSNorm(3, 1)
    norm.gamma = [2, 1, 3]
    G = Matrix.from_list([[1, 2, 1], [-1, 1, -2]])
    Y = norm.forward(X, training=True)
    diff_X, diff_gamma = norm.backward(G)
    Y_expected = [[1, 1, 3], [2, -1, 1.5]]
    diff_X_expected = [[0.5, 0, 0.5], [0, -0.5, -2.5]]
    diff_gamma_expected = [-0.5, 1, 0]

    assert Y.shape() == (2, 3)
    assert diff_X.shape() == (2, 3)
    assert len(diff_gamma) == len(diff_gamma_expected)

    for i in range(diff_X.rows):
        for j in range(diff_X.columns):
            assert isclose(Y[i][j], Y_expected[i][j], abs_tol=1e-3)
            assert isclose(diff_X[i][j], diff_X_expected[i][j], abs_tol=1e-3)
            assert isclose(diff_gamma[j], diff_gamma_expected[j], abs_tol=1e-3)


def test_activations_backward():
    X = Matrix.from_list([[-2, 0, 2]])
    G = Matrix.from_list([[1, 1, 1]])
    silu = SiLU()
    silu.forward(X, training=True)
    result = silu.backward(G)
    assert result.shape() == (1, 3)
    expected = [-0.090784, 0.5, 1.090784]
    for i in range(X.columns):
        assert isclose(expected[i], result[0][i], abs_tol=1e-3)

def test_embedding_backward():
    G = Matrix.from_list([[1, 2], [3, 4], [5, 6], [7, 8]])
    tokens = [3, 7, 3, 1]
    emb = Embedding(2)
    emb.tokens_cache = tokens
    emb.vectors = {
        1: [1, 2],
        2: [3, 4],
        3: [5, 6],
        4: [7, 8],
        5: [8, 9],
        6: [10, 11],
        7: [12, 13],
        8: [14, 15],
        9: [16, 17],
        10: [18, 19],
    }
    result = emb.backward(G)
    expected = Matrix.from_list([
        [0, 0],
        [7, 8],
        [0, 0],
        [6, 8],
        [0, 0],
        [0, 0],
        [0, 0],
        [3, 4],
        [0, 0],
        [0, 0]
    ])
    assert result.shape() == expected.shape()
    assert result.matrix == expected.matrix