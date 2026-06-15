import unittest
from src.algorithms.shor_based.discrete_log import solve_discrete_log


class TestDiscreteLogIntegration(unittest.TestCase):

    def test_small_integration_success(self):
        result = solve_discrete_log(g=2, y=11, p=13, mode="unitary", shots=1024)
        self.assertEqual(result, 7)

    def test_multiple_known_values(self):
        test_cases = [
            # (g, y, p, expected_x)
            (2, 3, 5, 3),    # 2^3 = 8 = 3 mod 5
            (3, 6, 7, 3),    # 3^3 = 27 = 6 mod 7
            (2, 5, 11, 4),   # 2^4 = 16 = 5 mod 11
            (2, 6, 13, 5),   # 2^5 = 32 = 6 mod 13
            (3, 13, 17, 4),  # 3^4 = 81 = 13 mod 17 (Larger prime test)
            (2, 14, 19, 7),  # 2^7 = 128 = 14 mod 19 (Larger prime test)
        ]

        for g, y, p, expected_x in test_cases:
            with self.subTest(g=g, y=y, p=p):
                result = solve_discrete_log(g=g, y=y, p=p, mode="unitary", shots=1024)
                self.assertEqual(result, expected_x)

    def test_boundary_order_values(self):
        test_cases = [
            (3, 3, 7, 1),
            (2, 6, 11, 9),
        ]

        for g, y, p, expected_x in test_cases:
            with self.subTest(g=g, y=y, p=p):
                result = solve_discrete_log(g=g, y=y, p=p, mode="unitary", shots=1024)
                self.assertEqual(result, expected_x)



if __name__ == '__main__':
    unittest.main(verbosity=2)