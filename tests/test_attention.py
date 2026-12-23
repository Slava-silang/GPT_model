from model.attention import AttentionHead
from model.matrix import Matrix


def test_attention_head():
    head = AttentionHead.random(64, 16)

    X = Matrix.random(10, 64)

    Q, K, V = head.get_qkv(X)

    assert Q.shape() == (10, 16)
    assert K.shape() == (10, 16)
    assert V.shape() == (10, 16)
