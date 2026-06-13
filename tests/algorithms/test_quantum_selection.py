import unittest
from unittest.mock import patch

from src.algorithms.grover_based.quantum_selection import (
    quantum_find_kth_element,
    quantum_approximate_kth_element
)


class TestQuantumSelectionAlgorithms(unittest.TestCase):

    def setUp(self):
        # Min=1, Max=9. Sorted array length is 7: [1, 2, 4, 5, 7, 8, 9]
        self.test_array = [8, 2, 9, 4, 5, 1, 7]
        self.shots = 1024

    def test_out_of_bounds_k(self):
        with self.assertRaises(ValueError):
            quantum_find_kth_element(self.test_array, min(self.test_array), max(self.test_array), k=-1, shots=self.shots)

        with self.assertRaises(ValueError):
            quantum_find_kth_element(self.test_array, min(self.test_array), max(self.test_array), k=10, shots=self.shots)

    @patch('src.algorithms.grover_based.quantum_selection.quantum_counting')
    def test_quantum_find_kth_element_median(self, mock_counting):
        mock_counting.side_effect = [4, 2, 2, 3]

        result = quantum_find_kth_element(self.test_array, min(self.test_array), max(self.test_array), k=3, shots=self.shots)
        self.assertEqual(result, 5)

    @patch('src.algorithms.grover_based.quantum_selection.quantum_counting')
    def test_quantum_approximate_kth_element(self, mock_counting):
        mock_counting.return_value = 4

        result = quantum_approximate_kth_element(
            self.test_array, min(self.test_array), max(self.test_array), k=3, epsilon=0.2, shots=self.shots
        )
        self.assertEqual(result, 5)
        mock_counting.assert_called_once()


if __name__ == '__main__':
    unittest.main(verbosity=2)