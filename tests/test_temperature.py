from math import isclose

from generation.generator import Generator


def test_temperature():
    vector = [1, 2, 3]

    temp = Generator.temperature
    expected = [
        [0.0159, 0.1173, 0.8668],
        [0.09, 0.2447, 0.6652],
        [0.1863, 0.3072, 0.5056],
    ]
    for t in [0.5, 1, 2.0]:
        probabilities = temp(vector, t)
        for i in range(len(probabilities)):
            assert isclose(probabilities[i], expected[int(t // 1)][i], abs_tol=1e-3)
        assert isclose(sum(probabilities), 1, abs_tol=1e-3)


def test_top_p():
    probabilities = [0.1, 0.4, 0.15, 0.3, 0.05]
    top_p = Generator.top_p
    expected = [
        [0, 1, 0, 0, 0],
        [0, 0.5714, 0, 0.4286, 0],
        [0, 0.4706, 0.1765, 0.3529, 0],
        [0.1, 0.4, 0.15, 0.3, 0.05],
    ]
    for i, p in enumerate([0.3, 0.5, 0.8, 1.0]):
        result = top_p(probabilities, p)
        assert isclose(sum(result), 1.0, abs_tol=1e-3)
        for j in range(len(result)):
            assert isclose(result[j], expected[i][j], abs_tol=1e-3)
