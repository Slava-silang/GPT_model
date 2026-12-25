from math import isclose

from model.matrix import Matrix
from training.cross_entropy import CrossEntropyLoss


def test_cross_entropy_forward():
    logits = Matrix.from_list(
        [
            [1, 2, 3],
            [3, 2, 1],
        ]
    )
    loss = CrossEntropyLoss.forward(logits, [2, 0])
    assert isclose(loss, 0.4076059644)
    loss = CrossEntropyLoss.forward(logits, [0, 2])
    assert isclose(loss, 2.4076059644)
    new_logits = Matrix.from_list(
        [
            [1001, 1002, 1003],
            [1003, 1002, 1001],
        ]
    )
    assert isclose(
        CrossEntropyLoss.forward(new_logits, [0, 2]),
        CrossEntropyLoss.forward(logits, [0, 2]),
    )


def test_cross_entropy_backward():
    logits = Matrix.from_list(
        [
            [1, 2, 3],
            [3, 2, 1],
        ]
    )
    targets = [2, 0]
    result = CrossEntropyLoss.backward(logits, targets)
    expected = [[0.045015, 0.122364, -0.16738], [-0.16738, 0.122364, 0.045015]]
    for i in range(result.rows):
        for j in range(result.columns):
            assert isclose(result.matrix[i][j], expected[i][j], abs_tol=1e-5)
