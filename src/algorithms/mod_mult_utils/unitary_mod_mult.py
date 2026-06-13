import numpy as np
from qiskit.circuit.library import UnitaryGate
from src.algorithms.mod_mult_utils.mod_mult_builder import ModMultBuilder


class UnitaryModMultBuilder(ModMultBuilder):

    def build_controlled_gate(self, base: int, modulus: int, power: int, num_target_qubits: int):
        size = 2 ** num_target_qubits
        U = np.zeros((size, size))
        base_power_mod_N = pow(base, power, modulus)

        for y in range(size):
            if y < modulus:
                target = (y * base_power_mod_N) % modulus
                U[target, y] = 1
            else:
                U[y, y] = 1

        return UnitaryGate(U, label=f"({base}^{power})mod{modulus}").control(1)