from math import cos, exp, inf, sin, sqrt

from .matrix import Matrix


class AttentionHead:
    def __init__(self, embedding_dim: int, head_dim: int):
        if not isinstance(head_dim, int) or not isinstance(embedding_dim, int):
            raise TypeError("Incorrect type")
        self.head_dim = head_dim
        self.embedding_dim = embedding_dim
        self.W_Q: Matrix | None = None
        self.W_K: Matrix | None = None
        self.W_V: Matrix | None = None
        self.soft_cache: Matrix | None = None
        self.X_cache: Matrix | None = None
        self.Q_rope_cache: Matrix | None = None
        self.K_rope_cache: Matrix | None = None

    def forward(self, matrix: Matrix, *, training: bool = False) -> Matrix:
        if not isinstance(matrix, Matrix):
            raise TypeError("Incorrect type")

        Q, K, V = self.get_qkv(matrix)
        Q_rope: Matrix = self.matrix_rope(Q)
        K_rope: Matrix = self.matrix_rope(K)
        S: Matrix = self.attention_scores(Q_rope, K_rope)
        mask: Matrix = self.causal_mask(S)
        soft: Matrix = self.softmax(mask)

        if training:
            self.X_cache = matrix
            self.Q_rope_cache = Q_rope
            self.K_rope_cache = K_rope
            self.soft_cache = soft

        A: Matrix = soft @ V

        return A

    def backward(self, G: Matrix) -> tuple[Matrix, dict[str, Matrix]]:
        if not isinstance(G, Matrix):
            raise TypeError("Incorrect type")
        if not self.W_K or not self.W_V or not self.W_Q:
            raise ValueError("Head are not initialized")
        if not (
            self.X_cache and self.Q_rope_cache and self.K_rope_cache and self.soft_cache
        ):
            raise ValueError("Head backward are not initialized")

        soft_diff, V_diff = Matrix.derivative_of_matrix_multiplication(
            self.soft_cache, self.X_cache @ self.W_V, G
        )
        mask_diff = self.softmax_backward(soft_diff, self.soft_cache)
        S_diff = mask_diff / sqrt(self.head_dim)
        Q_rope_diff, K_rope_diff_t = Matrix.derivative_of_matrix_multiplication(
            self.Q_rope_cache, Matrix.transpose(self.K_rope_cache), S_diff
        )
        K_rope_diff = Matrix.transpose(K_rope_diff_t)
        Q_diff = self.matrix_rope_backward(Q_rope_diff)
        K_diff = self.matrix_rope_backward(K_rope_diff)
        X_V_diff, W_V_diff = Matrix.derivative_of_matrix_multiplication(
            self.X_cache, self.W_V, V_diff
        )
        X_K_diff, W_K_diff = Matrix.derivative_of_matrix_multiplication(
            self.X_cache, self.W_K, K_diff
        )
        X_Q_diff, W_Q_diff = Matrix.derivative_of_matrix_multiplication(
            self.X_cache, self.W_Q, Q_diff
        )

        return X_K_diff + X_Q_diff + X_V_diff, {
            "W_Q": W_Q_diff,
            "W_K": W_K_diff,
            "W_V": W_V_diff
        }

    @classmethod
    def random(cls, embedding_dim: int, head_dim: int) -> "AttentionHead":
        head = cls(embedding_dim, head_dim)

        head.W_Q = Matrix.lecun_uniform(embedding_dim, head_dim)
        head.W_K = Matrix.lecun_uniform(embedding_dim, head_dim)
        head.W_V = Matrix.lecun_uniform(embedding_dim, head_dim)

        return head

    @staticmethod
    def rotate_vector(x: float, y: float, angle: float) -> tuple[float, float]:
        return x * cos(angle) - y * sin(angle), x * sin(angle) + y * cos(angle)

    @staticmethod
    def apply_rope(
        vector: list[float], position: int, base: float = 10000.0
    ) -> list[float]:
        head_dim = len(vector)
        if head_dim % 2 == 1:
            raise ValueError("Incorrect size")
        rotated_vector = []
        for number in range(head_dim // 2):
            rotated_vector.extend(
                AttentionHead.rotate_vector(
                    vector[number * 2],
                    vector[number * 2 + 1],
                    position / (base ** (2 * number / head_dim)),
                )
            )
        return rotated_vector

    @staticmethod
    def matrix_rope_backward(G: Matrix) -> Matrix:
        if not isinstance(G, Matrix):
            raise TypeError("Incorrect type")

        new_matrix = []
        for i, vector in enumerate(G.matrix):
            new_matrix.append(AttentionHead.apply_rope(vector, -i))

        return Matrix.from_list(new_matrix)

    @staticmethod
    def matrix_rope(matrix: Matrix) -> Matrix:
        if not isinstance(matrix, Matrix):
            raise TypeError("Incorrect type")

        new_matrix = []
        for i, vector in enumerate(matrix.matrix):
            new_matrix.append(AttentionHead.apply_rope(vector, i))

        return Matrix.from_list(new_matrix)

    @staticmethod
    def causal_mask(scores: Matrix) -> Matrix:
        if not isinstance(scores, Matrix):
            raise TypeError("Incorrect type")

        if scores.shape()[0] != scores.shape()[1]:
            raise ValueError("Incorrect shape")

        new_scores = []
        for i in range(scores.shape()[0]):
            for j in range(scores.shape()[1]):
                if i < j:
                    new_scores.append(-inf)
                else:
                    new_scores.append(scores.matrix[i][j])

        return Matrix(*scores.shape(), new_scores)

    @staticmethod
    def softmax(matrix: Matrix) -> Matrix:
        if not isinstance(matrix, Matrix):
            raise TypeError("Incorrect type")

        new_matrix = []
        for i in range(matrix.shape()[0]):
            new_matrix.append([])
            max_x = max(matrix.matrix[i])
            denominator = 0

            for j in range(matrix.shape()[1]):
                new_matrix[i].append(exp(matrix.matrix[i][j] - max_x))
                denominator += new_matrix[i][j]

            for j in range(matrix.shape()[1]):
                new_matrix[i][j] /= denominator

        return Matrix.from_list(new_matrix)

    @staticmethod
    def softmax_backward(G: Matrix, soft: Matrix) -> Matrix:
        if not isinstance(G, Matrix) or not isinstance(soft, Matrix):
            raise TypeError("Incorrect type")

        soft_diff = []
        for i in range(G.rows):
            soft_diff.append([])
            soft_sum = 0
            for j in range(G.columns):
                soft_sum += G[i][j] * soft[i][j]
            for j in range(G.columns):
                soft_diff[i].append(soft[i][j] * (G[i][j] - soft_sum))
        return Matrix.from_list(soft_diff)

    def apply_rope_matrix(self, matrix: Matrix) -> Matrix:
        rotated_matrix = []
        for i, vector in enumerate(matrix.matrix):
            rotated_matrix.append(self.apply_rope(vector, i))

        return Matrix.from_list(rotated_matrix)

    def attention_scores(self, Q: Matrix, K: Matrix) -> Matrix:
        S = Q @ Matrix.transpose(K)
        return S / sqrt(self.head_dim)

    def get_qkv(self, matrix: Matrix) -> tuple[Matrix, Matrix, Matrix]:
        if not isinstance(matrix, Matrix):
            raise TypeError("Incorrect type")

        if not self.W_Q or not self.W_K or not self.W_V:
            raise ValueError("Head are not initialized")

        return matrix @ self.W_Q, matrix @ self.W_K, matrix @ self.W_V

    @classmethod
    def load(cls, embedding_dim: int, head_dim: int, data: dict) -> "AttentionHead":
        head = cls(embedding_dim, head_dim)
        head.W_Q = Matrix.from_list(data["W_Q"])
        head.W_K = Matrix.from_list(data["W_K"])
        head.W_V = Matrix.from_list(data["W_V"])
        return head

    def save(self):
        if not self.W_Q or not self.W_K or not self.W_V:
            raise ValueError("Head are not initialized")

        return {
            "W_Q": self.W_Q.matrix,
            "W_K": self.W_K.matrix,
            "W_V": self.W_V.matrix,
        }


class MultiHeadAttention:
    def __init__(self, embedding_dim: int, num_heads: int):
        if not isinstance(embedding_dim, int) or not isinstance(num_heads, int):
            raise TypeError("Incorrect type")

        if embedding_dim % num_heads != 0 or (embedding_dim // num_heads) % 2 != 0:
            raise ValueError("Incorrect data")

        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.head_dim = self.embedding_dim // num_heads
        self.heads: list[AttentionHead] = []
        self.W_O: Matrix | None = None
        self.concatenated_cache: Matrix | None = None

    def forward(self, matrix: Matrix, *, training: bool = False) -> Matrix:
        if not isinstance(matrix, Matrix):
            raise TypeError("Incorrect type")

        concatenated = Matrix.concatenation(
            [head.forward(matrix, training=training) for head in self.heads]
        )

        if training:
            self.concatenated_cache = concatenated

        return concatenated @ self.W_O

    def backward(self, G: Matrix) -> tuple[Matrix, dict[str, Matrix | list[dict[str, Matrix]]]]:
        if not isinstance(G, Matrix):
            raise TypeError("Incorrect type")
        if not self.W_O or not self.concatenated_cache:
            raise ValueError("Head backward are not initialized")

        concatenated_diff, W_O_diff = Matrix.derivative_of_matrix_multiplication(self.concatenated_cache, self.W_O, G)
        deconcatenated = Matrix.deconcatenation(concatenated_diff, self.num_heads)
        X_diff = []
        head_q_k_v = []
        for i in range(self.num_heads):
            back = self.heads[i].backward(deconcatenated[i])
            X_diff.append(back[0])
            head_q_k_v.append(back[1])


        X_diff = sum(X_diff[1:], X_diff[0])

        return X_diff, {"W_O": W_O_diff, "heads": head_q_k_v}

    @classmethod
    def random(cls, embedding_dim: int, num_heads: int) -> "MultiHeadAttention":
        attention = cls(embedding_dim, num_heads)
        attention.W_O = Matrix.lecun_uniform(embedding_dim, embedding_dim)
        for i in range(num_heads):
            attention.heads.append(
                AttentionHead.random(embedding_dim, attention.head_dim)
            )
        return attention

    @classmethod
    def load(cls, embedding_dim: int, num_heads: int, data: dict):
        attention = cls(embedding_dim, num_heads)
        attention.W_O = Matrix.from_list(data["W_O"])
        attention.heads.extend(
            [
                AttentionHead.load(
                    attention.embedding_dim, attention.head_dim, data["heads"][i]
                )
                for i in range(num_heads)
            ]
        )
        return attention

    def save(self):
        if not self.W_O or not self.heads:
            raise ValueError("Attention are not initialized")

        return {"W_O": self.W_O.matrix, "heads": [head.save() for head in self.heads]}
