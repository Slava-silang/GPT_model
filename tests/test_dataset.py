import pytest

from training.dataset import Dataset


def test_dataset():
    tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    dataset = Dataset(tokens, 4)

    assert len(dataset) == 6
    assert dataset[0] == ([1, 2, 3, 4], [2, 3, 4, 5])
    assert dataset[5] == ([6, 7, 8, 9], [7, 8, 9, 10])
    with pytest.raises(IndexError):
        dataset[6]
