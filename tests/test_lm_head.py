from model.lm_head import LMHead
from model.matrix import Matrix


def test_lm_head() -> None:
    head = LMHead.random(64, 1000)
    X = Matrix.random(10, 64)

    logits = head.forward(X)

    assert logits.shape() == (10, 1000)

    x = Matrix.from_list([[1, 2]])
    w = Matrix.from_list([[0, 1, 1, 2, 1], [0, 0, 2, 1, 1]])

    logits = x @ w

    assert logits.shape() == (1, 5)
    assert logits.matrix[0] == [0, 1, 5, 4, 3]
