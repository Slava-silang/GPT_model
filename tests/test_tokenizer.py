from model.tokenizer import Tokenizer


def test_tokenize():
    tokenizer = Tokenizer()
    tokenizer.root.insert("a", 1)
    tokenizer.root.insert("b", 2)
    tokenizer.root.insert("c", 3)
    tokenizer.root.insert("ab", 4)
    tokenizer.root.insert("abc", 5)
    tokenizer.root.insert("abcd", 6)

    assert tokenizer.encode("ababcaabcd") == [4, 5, 1, 6]
