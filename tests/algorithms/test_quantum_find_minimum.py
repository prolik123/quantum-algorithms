import random
import unittest
from collections import Counter
from unittest.mock import patch, MagicMock

from src.algorithms.grover_based.quantum_find_minimum import quantum_find_minimum


class TestMinimumPreChecks(unittest.TestCase):

    def test_empty_array_raises_error(self):
        with self.assertRaises(ValueError) as context:
            quantum_find_minimum([], 4096)
        self.assertEqual(str(context.exception), "Input array cannot be empty.")

    def test_single_element(self):
        arr = [42]
        result = quantum_find_minimum(arr, 4096)
        self.assertEqual(result, 42)

    def test_identical_elements(self):
        arr = [7, 7, 7, 7]
        result = quantum_find_minimum(arr, 4096)
        self.assertEqual(result, 7)


class TestMinimumLogicAndBBHT(unittest.TestCase):

    @patch('qiskit_aer.AerSimulator.run')
    @patch('random.randint')
    def test_geometric_growth_on_failure(self, mock_randint, mock_run):
        arr = [10, 5, 2, 8]
        mock_randint.side_effect = lambda a, b: 0 if b == len(arr) - 1 else 1

        mock_job = MagicMock()
        mock_job.result().get_counts.side_effect = [
            {'0011': 1024},
            {'0000': 1024},
            {'0010': 1024},
            {'0010': 1024},
            {'0010': 1024},
            {'0010': 1024},
            {'0010': 1024},
            {'0010': 1024}
        ]
        mock_run.return_value = mock_job

        result = quantum_find_minimum(arr)

        self.assertEqual(result, 2)
        self.assertGreater(mock_run.call_count, 2)


class BaseQuantumIntegrationTest(unittest.TestCase):

    def setUp(self):
        self.patcher = patch('random.randint')
        self.mock_randint = self.patcher.start()

        self.shots = 2 ** 12
        self.num_votes = 11

    def tearDown(self):
        self.patcher.stop()

    def custom_randint(self, a, b, arr, worst_idx):
        if b == len(arr) - 1:
            return worst_idx
        return random.Random().randint(a, b)

    def run_with_majority_vote(self, arr, worst_idx):
        self.mock_randint.side_effect = lambda a, b: self.custom_randint(a, b, arr, worst_idx)

        results = []
        for _ in range(self.num_votes):
            result = quantum_find_minimum(arr, shots=self.shots)
            results.append(result)

        # Tally results and extract the most common one
        print(results)
        most_common_result, _count = Counter(results).most_common(1)[0]
        return most_common_result


class TestMinimumQuantumIntegration(BaseQuantumIntegrationTest):

    def test_sorted_array(self):
        arr = [1, 5, 10, 15]
        worst_idx = 3  # val = 15
        result = self.run_with_majority_vote(arr, worst_idx)
        self.assertEqual(result, 1)

    def test_reverse_sorted_array(self):
        arr = [20, 15, 8, 3]
        worst_idx = 0  # val = 20
        result = self.run_with_majority_vote(arr, worst_idx)
        self.assertEqual(result, 3)

    def test_randomly_shuffled_array(self):
        arr = [12, 4, 7, 2, 9, 14, 22, 6]
        worst_idx = 6  # val = 22
        result = self.run_with_majority_vote(arr, worst_idx)
        self.assertEqual(result, 2)

    def test_array_with_negative_numbers(self):
        arr = [5, -3, 8, -10, 2]
        worst_idx = 2  # val = 8
        result = self.run_with_majority_vote(arr, worst_idx)
        self.assertEqual(result, -10)

    def test_array_with_duplicates(self):
        arr = [4, 1, 9, 1, 4]
        worst_idx = 2  # val = 9
        result = self.run_with_majority_vote(arr, worst_idx)
        self.assertEqual(result, 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)