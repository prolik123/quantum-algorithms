import unittest
from unittest.mock import patch, MagicMock

from src.algorithms.shor.factorization import factorize


class TestShorClassicalPreChecks(unittest.TestCase):
    def test_even_number(self):
        f1, f2 = factorize(14)
        self.assertCountEqual([f1, f2], [2, 7])

    def test_prime_number(self):
        f1, f2 = factorize(13)
        self.assertCountEqual([f1, f2], [1, 13])

    def test_perfect_power(self):
        f1, f2 = factorize(9)
        self.assertCountEqual([f1, f2], [3, 3])

        f1, f2 = factorize(27)
        self.assertCountEqual([f1, f2], [3, 9])

        f1, f2 = factorize(25)
        self.assertCountEqual([f1, f2], [5, 5])

class TestShorFailureModes(unittest.TestCase):

    def test_invalid_mode_raises_error(self):
        with self.assertRaises(ValueError) as context:
            factorize(15, mode="invalid_mode", turn_off_lucky_guess=True)

    @patch('random.randint')
    @patch('src.algorithms.shor.factorization.transpile')
    def test_max_attempts_reached(self, mock_transpile, mock_randint):
        mock_randint.return_value = 2
        with patch('qiskit_aer.AerSimulator.run') as mock_run:
            mock_job = MagicMock()
            mock_job.result().get_counts.return_value = {'00000000': 1024}
            mock_run.return_value = mock_job
            with self.assertRaises(ValueError):
                factorize(15, mode="unitary", max_attempts=3)


class TestShorQuantumIntegration(unittest.TestCase):

    @patch('random.randint')
    def test_factorize_15_unitary(self, mock_randint):
        mock_randint.return_value = 7
        result = factorize(15, mode="unitary", max_attempts=3, turn_off_lucky_guess=True)
        self.assertIsNotNone(result)
        self.assertEqual(15, result[0] * result[1])

    @patch('random.randint')
    def test_factorize_15_n4(self, mock_randint):
        mock_randint.return_value = 7
        result = factorize(15, mode="n4", max_attempts=3, turn_off_lucky_guess=True)
        self.assertIsNotNone(result)
        self.assertEqual(15, result[0] * result[1])

    @patch('random.randint')
    def test_factorize_15_n3(self, mock_randint):
        mock_randint.return_value = 11
        result = factorize(15, mode="n3", max_attempts=3, turn_off_lucky_guess=True)
        self.assertIsNotNone(result)
        self.assertEqual(15, result[0] * result[1])


if __name__ == '__main__':
    unittest.main(verbosity=2)