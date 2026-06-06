import numpy as np
from qiskit.circuit.library import UnitaryGate

from src.algorithms.shor.shor_base import ShorsQuantumAlgorithmBase


class ShorUnitaryAlgorithm(ShorsQuantumAlgorithmBase):

    def _apply_controlled_mod_mult(self, qc, i):
        size = 2 ** self.n_target
        power = 2 ** i
        U = np.zeros((size, size))
        a_power_mod_N = pow(self.a, power, self.N)

        for y in range(size):
            if y < self.N:
                target = (y * a_power_mod_N) % self.N
                U[target, y] = 1
            else:
                U[y, y] = 1

        unitary_gate = UnitaryGate(U, label=f"({self.a}^{power})mod{self.N}").control(1)
        qc.append(unitary_gate, [self.count_reg[i]] + self.x_reg[:])