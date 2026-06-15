from abc import ABC, abstractmethod
from qiskit import QuantumRegister


class ModMultBuilder(ABC):

    @abstractmethod
    def build_controlled_gate(self, base: int, modulus: int, power: int, num_target_qubits: int):
        pass

    def get_extra_registers(self, num_target_qubits: int) -> list[QuantumRegister]:
        return []