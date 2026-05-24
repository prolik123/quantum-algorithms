import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import QFTGate

from src.algorithms.shor.shor_base import ShorsQuantumAlgorithmBase


class ShorN4Algorithm(ShorsQuantumAlgorithmBase):

    def __init__(self, a, N):
        super().__init__(a, N)
        self.accum_reg = QuantumRegister(self.n_target, 'accum')
        self.aux_reg = QuantumRegister(1, 'aux')

    def _get_extra_registers(self):
        return [self.accum_reg, self.aux_reg]

    @staticmethod
    def _qft_add(num_qubits, constant):
        qc = QuantumCircuit(num_qubits, name=f"+{constant}")
        for i in range(num_qubits):
            angle = (2 * np.pi * constant) / (2 ** (num_qubits - i))
            if angle % (2 * np.pi) != 0:
                qc.p(angle, i)
        return qc.to_gate()

    @classmethod
    def _qft_mod_add(cls, num_qubits, a, N):
        ctrl = QuantumRegister(1, 'ctrl')
        target = QuantumRegister(num_qubits, 'target')
        aux = QuantumRegister(1, 'aux')
        qc = QuantumCircuit(ctrl, target, aux, name=f"+{a} mod {N}")

        add_a = cls._qft_add(num_qubits, a).control(1)
        sub_N = cls._qft_add(num_qubits, -N)
        add_N = cls._qft_add(num_qubits, N).control(1)

        qc.append(QFTGate(num_qubits), target)
        qc.append(add_a, [ctrl[0]] + target[:])
        qc.append(sub_N, target[:])
        qc.append(QFTGate(num_qubits).inverse(), target)
        qc.cx(target[-1], aux[0])
        qc.append(QFTGate(num_qubits), target)
        qc.append(add_N, [aux[0]] + target[:])
        qc.append(cls._qft_add(num_qubits, -a).control(1), [ctrl[0]] + target[:])
        qc.append(QFTGate(num_qubits).inverse(), target)
        qc.x(target[-1])
        qc.cx(target[-1], aux[0])
        qc.x(target[-1])
        qc.append(QFTGate(num_qubits), target)
        qc.append(add_a, [ctrl[0]] + target[:])
        qc.append(QFTGate(num_qubits).inverse(), target)
        return qc.to_gate()

    @classmethod
    def _c_mod_mult(cls, num_qubits, a, N):
        ctrl = QuantumRegister(1, 'ctrl')
        x_reg = QuantumRegister(num_qubits, 'x')
        accum = QuantumRegister(num_qubits, 'accum')
        aux = QuantumRegister(1, 'aux')
        qc = QuantumCircuit(ctrl, x_reg, accum, aux, name=f"*{a} mod {N}")

        for i in range(num_qubits):
            shifted_a = (a * (2 ** i)) % N
            mod_adder = cls._qft_mod_add(num_qubits, shifted_a, N).control(1)
            qc.append(mod_adder, [ctrl[0], x_reg[i]] + accum[:] + [aux[0]])
        return qc.to_gate()

    def _apply_controlled_mod_mult(self, qc, i):
        a_pow_mod = pow(self.a, 2 ** i, self.N)

        multiplier = self._c_mod_mult(self.n_target, a_pow_mod, self.N)
        qc.append(multiplier, [self.count_reg[i]] + self.x_reg[:] + self.accum_reg[:] + [self.aux_reg[0]])

        for j in range(self.n_target):
            qc.swap(self.x_reg[j], self.accum_reg[j])

        a_inv = pow(a_pow_mod, -1, self.N)
        inv_multiplier = self._c_mod_mult(self.n_target, a_inv, self.N).inverse()
        qc.append(inv_multiplier, [self.count_reg[i]] + self.x_reg[:] + self.accum_reg[:] + [self.aux_reg[0]])