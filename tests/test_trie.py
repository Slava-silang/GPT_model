from model.constants import SPECIAL_TOKENS
from model.trie import Trie


def test_trie():
    trie = Trie()
    trie.insert("a", 1)
    trie.insert("b", 2)
    trie.insert("ab", 3)
    trie.insert("abcd", 4)

    assert trie.get_token_id("a") == (1, 1)
    assert trie.get_token_id("b") == (2, 1)
    assert trie.get_token_id("ab") == (3, 2)
    assert trie.get_token_id("abc") == (3, 2)
    assert trie.get_token_id("abcd") == (4, 4)

    assert trie.get_token_id("c") == (SPECIAL_TOKENS["<UNK>"], 1)
