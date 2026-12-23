from .constants import SPECIAL_TOKENS


class Trie:
    def __init__(self, token_id: int | None = None):
        self.children = {}
        self.token_id = token_id

    def get_token_id(self, name: str, start: int = 0) -> tuple[int | None, int]:
        if not isinstance(name, str) or not name or not isinstance(start, int):
            raise TypeError("Incorrect name for token")

        index: int = start
        length: int = len(name)

        current_node: Trie = self
        last_match: Trie | None = None

        for i in range(start, length):
            char = name[i]
            if char in current_node.children:
                current_node = current_node.children[char]
                if current_node.token_id is not None:
                    last_match = current_node
                    index = i + 1
            else:
                break

        if last_match:
            return last_match.token_id, index

        return SPECIAL_TOKENS["<UNK>"], index + 1

    def insert(self, name: str, token_id: int) -> None:
        if not isinstance(name, str) or not name:
            raise TypeError("Incorrect name for token")

        if not isinstance(token_id, int) or token_id < 0:
            raise TypeError("Incorrect value for token_id")

        current_node: Trie = self

        for char in name:
            if char not in current_node.children:
                current_node.children[char] = Trie()
            current_node = current_node.children[char]

        current_node.token_id = token_id
