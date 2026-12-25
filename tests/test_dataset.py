import pytest

from training.dataset import DataLoader, Dataset


def test_dataset():
    tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    dataset = Dataset(tokens, 4)

    assert len(dataset) == 6
    assert dataset[0] == ([1, 2, 3, 4], [2, 3, 4, 5])
    assert dataset[5] == ([6, 7, 8, 9], [7, 8, 9, 10])
    with pytest.raises(IndexError):
        dataset[6]


def test_split():
    tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    train, test = Dataset.split(tokens, 4, 0.6)
    assert len(train) == 2
    assert len(test) == 1
    assert train.tokens == [1, 2, 3, 4, 5, 6]
    assert test.tokens == [7, 8, 9, 10, 11]

    train, test = Dataset.split(tokens, 4, 0.8)

    assert len(train) == 4
    assert len(test) == 0
    assert train.tokens == [1, 2, 3, 4, 5, 6, 7, 8]
    assert test.tokens == [9, 10, 11]


def test_batch():
    tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    dataset = Dataset(tokens, 4)
    loader = DataLoader(dataset, 3)

    assert len(loader) == 4

    shift = 0
    for x, y in loader:
        for i in range(len(x)):
            assert x[i] == [1 + shift, 2 + shift, 3 + shift, 4 + shift]
            assert y[i] == [2 + shift, 3 + shift, 4 + shift, 5 + shift]
            shift += 1
        assert len(y) == len(x)
    assert shift == len(dataset)
