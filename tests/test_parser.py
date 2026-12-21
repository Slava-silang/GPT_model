from src.parser import VocabularyBuilder

def test_parser():
    vocabulary = VocabularyBuilder(min_frequency=1)

    assert vocabulary.count_frequencies('ababa') == {
        'a': 3,
        'b': 2,
        'ab': 2,
        "ba": 2,
        "aba": 2,
        "bab": 1,
        "abab": 1,
        "baba": 1,
        "ababa": 1
    }