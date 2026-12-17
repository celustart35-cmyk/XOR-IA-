import math
import random

DATOS = [([0, 0], 0), ([0, 1], 1), ([1, 0], 1), ([1, 1], 0)]


def sigmoide(z):
    z = max(-60.0, min(60.0, z))
    return 1.0 / (1.0 + math.exp(-z))


class RedXOR:
    def __init__(self, ocultas=4, semilla=None):
        rnd = random.Random(semilla)
        self.n = ocultas
        self.w1 = [[rnd.gauss(0, 1) for _ in range(ocultas)] for _ in range(2)]
        self.b1 = [0.0] * ocultas
        self.w2 = [rnd.gauss(0, 1) for _ in range(ocultas)]
        self.b2 = 0.0

    def predecir(self, x):
        oculta = [
            sigmoide(x[0] * self.w1[0][j] + x[1] * self.w1[1][j] + self.b1[j])
            for j in range(self.n)
        ]
        salida = sigmoide(sum(oculta[j] * self.w2[j] for j in range(self.n)) + self.b2)
        return oculta, salida

    def entrenar_epoca(self, tasa=0.5):
        total = 0.0
        for x, esperado in DATOS:
            oculta, salida = self.predecir(x)
            error = salida - esperado
            total += abs(error)
            d_sal = error * salida * (1 - salida)
            for j in range(self.n):
                d_ocu = d_sal * self.w2[j] * oculta[j] * (1 - oculta[j])
                self.w2[j] -= tasa * d_sal * oculta[j]
                self.w1[0][j] -= tasa * d_ocu * x[0]
                self.w1[1][j] -= tasa * d_ocu * x[1]
                self.b1[j] -= tasa * d_ocu
            self.b2 -= tasa * d_sal
        return total / len(DATOS)
