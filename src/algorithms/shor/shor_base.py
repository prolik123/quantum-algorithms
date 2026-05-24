import math
from abc import abstractmethod, ABC

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library import QFTGate

class ShorsQuantumAlgorithmBase(ABC):

    def __init__(self, a, N):
        self.a = a
        self.N = N
        self.n_target = math.ceil(math.log2(N))
        self.n_count = 2 * self.n_target

        self.count_reg = QuantumRegister(self.n_count, 'count')
        self.x_reg = QuantumRegister(self.n_target, 'x')
        self.c_reg = ClassicalRegister(self.n_count, 'c')

    def _get_extra_registers(self):
        return []

    @abstractmethod
    def _apply_controlled_mod_mult(self, qc, i):
        pass

    def build_circuit(self):
        extra_regs = self._get_extra_registers()

        qc = QuantumCircuit(self.count_reg, self.x_reg, *extra_regs, self.c_reg)

        qc.h(self.count_reg)
        qc.x(self.x_reg[0])  # Set target base to |1>

        for i in range(self.n_count):
            self._apply_controlled_mod_mult(qc, i)

        qc.append(QFTGate(self.n_count).inverse(), self.count_reg)
        qc.measure(self.count_reg, self.c_reg)

        return qc
