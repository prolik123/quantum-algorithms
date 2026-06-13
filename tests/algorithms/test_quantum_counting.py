import unittest
from qiskit.circuit.library import PhaseOracleGate

from src.algorithms.grover_based.quantum_counting import quantum_counting
from src.utils.comparsion_oracle import create_comparison_oracle


class TestQuantumCounting(unittest.TestCase):

    def test_end_to_end_quantum_counting(self):
        arr = [5, 2, 8, 1, 9, 3, 6, 4]

        # Elements strictly less than 6: {5, 2, 1, 3, 4} -> Total 5
        exact_count = 5
        num_qubits = 3
        shots = 1024

        oracle = create_comparison_oracle(arr, 6, num_qubits)
        self.assertIsInstance(oracle, PhaseOracleGate)

        counted = quantum_counting(oracle, num_qubits, shots)

        self.assertTrue(
            abs(counted - exact_count) <= 1,
            f"Expected approx {exact_count}, but got {counted}"
        )


if __name__ == '__main__':
    unittest.main(verbosity=2)