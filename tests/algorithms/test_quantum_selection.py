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
        """Ensure algorithms throw an error for invalid k values."""
        with self.assertRaises(ValueError):
            quantum_find_kth_element(self.test_array, min(self.test_array), max(self.test_array), k=-1, shots=self.shots)

        with self.assertRaises(ValueError):
            quantum_find_kth_element(self.test_array, min(self.test_array), max(self.test_array), k=10, shots=self.shots)

    # IMPORTANT: The patch target must exactly match where the function is imported in the target file
    @patch('src.algorithms.grover_based.quantum_selection.quantum_counting')
    def test_quantum_find_kth_element_median(self, mock_counting):
        """Test finding the median element (k=3), which should yield 5."""

        # Binary Search Trace (low=1, high=9):
        # 1. mid=5. Mock count(<=5) is 4. Ans becomes 5, high becomes 4.
        # 2. mid=2. Mock count(<=2) is 2. low becomes 3.
        # 3. mid=3. Mock count(<=3) is 2. low becomes 4.
        # 4. mid=4. Mock count(<=4) is 3. low becomes 5.
        # Loop terminates. Returns ans=5.
        mock_counting.side_effect = [4, 2, 2, 3]

        result = quantum_find_kth_element(self.test_array, min(self.test_array), max(self.test_array), k=3, shots=self.shots)
        self.assertEqual(result, 5)

    @patch('src.algorithms.grover_based.quantum_selection.quantum_counting')
    def test_quantum_approximate_kth_element(self, mock_counting):
        """Test finding an approximate element based on epsilon tolerance."""
        # N=7, k=3. Epsilon=0.2. Tolerance = int(0.2 * 7) = 1.
        # Acceptable bounds for count: [2, 4].

        # 1. mid=5. Mock count is 4. abs(4-3) = 1 <= 1.
        # The function should return immediately.
        mock_counting.return_value = 4

        result = quantum_approximate_kth_element(
            self.test_array, min(self.test_array), max(self.test_array), k=3, epsilon=0.2, shots=self.shots
        )
        self.assertEqual(result, 5)
        mock_counting.assert_called_once()


if __name__ == '__main__':
    unittest.main(verbosity=2)