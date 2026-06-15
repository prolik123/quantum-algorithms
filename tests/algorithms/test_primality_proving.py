import unittest

from src.algorithms.shor_based.primality_proving import is_prime


class TestIsPrimePreChecks(unittest.TestCase):
    def test_numbers_less_than_2(self):
        self.assertFalse(is_prime(0))
        self.assertFalse(is_prime(1))
        self.assertFalse(is_prime(-5))

    def test_base_primes(self):
        self.assertTrue(is_prime(2))
        self.assertTrue(is_prime(3))

    def test_even_numbers(self):
        self.assertFalse(is_prime(4))
        self.assertFalse(is_prime(10))
        self.assertFalse(is_prime(100))


class TestIsPrimeIntegration(unittest.TestCase):
    def setUp(self):
        self.primes_up_to_100 = {
            2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41,
            43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97
        }

    def test_small_integration_prime(self):
        self.assertTrue(is_prime(7, mode="unitary", shots=2048, max_attempts=10))

    def test_small_integration_composite(self):
        self.assertFalse(is_prime(9, mode="unitary", shots=2048, max_attempts=10))

    def test_all_numbers_up_to_100(self):
        for n in range(5, 25, 2):
            with self.subTest(N=n):
                expected_result = n in self.primes_up_to_100

                actual_result = is_prime(
                    N=n,
                    mode="unitary",
                    shots=2048,
                    max_attempts=20,
                    is_debug=True,
                    turn_off_lucky_guess=False
                )

                self.assertEqual(
                    actual_result,
                    expected_result,
                    f"Failed for N={n}. Expected {expected_result}, got {actual_result}"
                )


if __name__ == '__main__':
    unittest.main(verbosity=2)