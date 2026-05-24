import unittest
from unittest.mock import patch, MagicMock

from qiskit_aer import AerSimulator

from src.algorithms.quantum_selection import (
    quantum_find_minimum,
    quantum_find_kth_element,
    quantum_approximate_kth_element,
    _create_comparison_oracle_string,
    _run_quantum_counting
)

#Not working for now
class TestOracleGeneration(unittest.TestCase):
    def test_create_comparison_oracle_string(self):
        arr = [10, 4, 30, 15]
        num_qubits = 2

        # Test '<' operator
        # Elements < 12 are 10 (idx 0) and 4 (idx 1)
        # idx 0 -> '00' -> (~x1 & ~x0)
        # idx 1 -> '01' -> (~x1 & x0)
        logic, count = _create_comparison_oracle_string(arr, 12, num_qubits, '<')
        self.assertEqual(count, 2)
        self.assertIn('(~x1 & ~x0)', logic)
        self.assertIn('(~x1 & x0)', logic)

        # Test '==' operator
        # Element == 15 is at index 3
        # idx 3 -> '11' -> (x1 & x0)
        logic, count = _create_comparison_oracle_string(arr, 15, num_qubits, '==')
        self.assertEqual(count, 1)
        self.assertEqual(logic, '(x1 & x0)')


class TestQuantumSelectionAlgorithmsMocked(unittest.TestCase):

    def setUp(self):
        self.mock_simulator = MagicMock()
        self.test_array = [8, 2, 9, 4, 5, 1, 7]  # min=1, sorted=[1,2,4,5,7,8,9]

    @patch('src.algorithms.quantum_selection._run_grover_search')
    def test_quantum_find_minimum(self, mock_run_grover):
        # Start with a non-minimum element, e.g., 8 (at index 0)
        # 1. Oracle for '< 8' finds {2,4,5,1,7}. Grover returns one, e.g., 4 (idx 3).
        # 2. Oracle for '< 4' finds {2,1}. Grover returns one, e.g., 1 (idx 5).
        # 3. Oracle for '< 1' finds {}. Search terminates.
        mock_run_grover.side_effect = [
            {3: 1000},  # Mock finding index 3 (value 4)
            {5: 1000},  # Mock finding index 5 (value 1)
        ]
        
        # We need to patch random.randint to ensure predictable starting point
        with patch('random.randint', return_value=0):
            result = quantum_find_minimum(self.test_array, self.mock_simulator)
            self.assertEqual(result, 1)

    @patch('src.algorithms.quantum_selection._run_quantum_counting')
    def test_quantum_find_kth_element(self, mock_run_counting):
        # Find the median element, k=3. The answer should be 5.
        # The binary search will converge on 5.
        # Let's trace: low=1, high=9.
        # 1. mid=5. count(<=5) is 4. {1,2,4,5}. 4 >= k+1 (4). ans=5, high=4.
        # 2. low=1, high=4. mid=2. count(<=2) is 2. {1,2}. 2 < 4. low=3.
        # 3. low=3, high=4. mid=3. count(<=3) is 2. {1,2}. 2 < 4. low=4.
        # 4. low=4, high=4. mid=4. count(<=4) is 3. {1,2,4}. 3 < 4. low=5.
        # Loop terminates. low=5, high=4. Returns previous ans=5.
        mock_run_counting.side_effect = [
            4,  # count <= 5
            2,  # count <= 2
            2,  # count <= 3
            3,  # count <= 4
        ]
        result = quantum_find_kth_element(self.test_array, k=3, simulator=self.mock_simulator)
        self.assertEqual(result, 5)

    @patch('src.algorithms.quantum_selection._run_quantum_counting')
    def test_quantum_approximate_kth_element(self, mock_run_counting):
        # Find k=3, with epsilon=0.2. n=7. tolerance = int(0.2*7)=1.
        # We need count to be in [k-1, k+1] -> [2, 4].
        # 1. mid=5. count(<=5) is 4. abs(4-3)=1 <= tolerance. Return 5.
        mock_run_counting.return_value = 4

        result = quantum_approximate_kth_element(self.test_array, k=3, epsilon=0.2, simulator=self.mock_simulator)
        self.assertEqual(result, 5)


class TestQuantumIntegrationSelection(unittest.TestCase):
    """
    End-to-End tests that actually run the Qiskit simulator.
    We use small arrays to keep the test suite execution time low.
    """

    def setUp(self):
        self.simulator = AerSimulator()

    def test_end_to_end_find_minimum(self):
        # Array of 4 elements -> 2 qubits
        arr = [7, 3, 9, 2]
        
        # Test finding minimum
        # The algorithm is probabilistic, but for small arrays it's highly likely to succeed.
        min_val = quantum_find_minimum(arr, self.simulator, shots=1024)
        self.assertEqual(min_val, 2)

    def test_end_to_end_quantum_counting_direct(self):
        # Directly test the counting subroutine
        arr = [5, 2, 8, 1, 9, 3, 6, 4]  # 8 elements -> 3 qubits
        
        # Elements < 6 are: 5, 2, 1, 3, 4 (5 elements)
        logic_string, exact_count = _create_comparison_oracle_string(arr, 6, 3, '<')
        
        # Run quantum counting
        counted = _run_quantum_counting(logic_string, 3, self.simulator)
        
        # Phase estimation might not be exact depending on num_eval_qubits and shots,
        # but for small cases with sufficient precision it should be very close.
        # We allow a small tolerance.
        self.assertTrue(abs(counted - exact_count) <= 1, 
                        f"Expected {exact_count}, got {counted}")

    def test_end_to_end_find_kth_element(self):
        arr = [7, 3, 9, 2]
        # Sorted: [2, 3, 7, 9]
        # k=1 (second smallest) should be 3
        kth_val = quantum_find_kth_element(arr, 1, self.simulator)
        
        # Phase estimation for counting is used here. 
        # With 4 elements, exact answers are often found.
        self.assertEqual(kth_val, 3)


if __name__ == '__main__':
    unittest.main(verbosity=2)