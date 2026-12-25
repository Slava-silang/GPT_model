from math import exp, log

from model.matrix import Matrix


class CrossEntropyLoss:
    @staticmethod
    def forward(logits: Matrix, targets: list[int]) -> float:
        if not isinstance(logits, Matrix):
            raise TypeError
        if not isinstance(targets, list):
            raise TypeError
        if logits.rows != len(targets):
            raise ValueError

        L = 0
        for i in range(logits.rows):
            x_max = max(logits.matrix[i])
            summa = 0
            for j in range(logits.columns):
                summa += exp(logits.matrix[i][j] - x_max)
            L += x_max - logits.matrix[i][targets[i]] + log(summa)

        return L / logits.rows

    @staticmethod
    def backward(logits: Matrix, targets: list[int]) -> Matrix:
        if not isinstance(logits, Matrix):
            raise TypeError
        if not isinstance(targets, list):
            raise TypeError
        if logits.rows != len(targets):
            raise ValueError

        diff_elements = []
        for i in range(logits.rows):
            summa = 0
            diff_elements.append([])
            max_x = max(logits.matrix[i])
            for j in range(logits.columns):
                summa += exp(logits.matrix[i][j] - max_x)
            for j in range(logits.columns):
                if j == targets[i]:
                    diff_elements[i].append(
                        ((exp(logits.matrix[i][j] - max_x) / summa) - 1) / logits.rows
                    )
                else:
                    diff_elements[i].append(
                        exp(logits.matrix[i][j] - max_x) / (summa * logits.rows)
                    )
        return Matrix.from_list(diff_elements)
