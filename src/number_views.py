"""Переписывает запись числа для модели и возвращает точную исходную подстроку."""


from dataclasses import dataclass


@dataclass
class MessageView:
    original: str
    transformed: str
    boundaries: list

    def project(self, word):
        found = set()
        start = self.transformed.find(word)
        while start >= 0:
            a, b = self.boundaries[start], self.boundaries[start + len(word)]
            if a is not None and b is not None and a < b:
                found.add(self.original[a:b])
            start = self.transformed.find(word, start + 1)
        return found
