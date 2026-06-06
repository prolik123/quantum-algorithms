from typing import List
from src.algorithms.grover_based.quantum_counting import quantum_counting
from src.utils.comparsion_oracle import create_comparison_oracle


def quantum_find_kth_element(arr: List[int], min_elem: int, max_elem: int, k: int, shots: int) -> int:
    n = len(arr)
    if not 0 <= k < n:
        raise ValueError("k is out of bounds for the given array.")

    num_qubits = (n - 1).bit_length()

    low = min_elem
    high = max_elem
    ans = high

    while low <= high:
        mid = (low + high) // 2

        oracle = create_comparison_oracle(arr, mid + 1, num_qubits)
        count_le_mid = quantum_counting(oracle, num_qubits, shots)

        if count_le_mid >= k + 1:
            ans = mid
            high = mid - 1
        else:
            low = mid + 1

    return ans


def quantum_approximate_kth_element(arr: List[int],  min_elem: int, max_elem: int,
                                    k: int, epsilon: float, shots: int) -> int:
    n = len(arr)
    if not 0 <= k < n:
        raise ValueError("k is out of bounds.")

    num_qubits = (n - 1).bit_length()
    tolerance = int(epsilon * n)

    low = min_elem
    high = max_elem

    while low <= high:
        mid = (low + high) // 2

        oracle = create_comparison_oracle(arr, mid + 1, num_qubits)
        count = quantum_counting(oracle, num_qubits, shots)

        if abs(count - k) <= tolerance:
            return mid

        if count < k:
            low = mid + 1
        else:
            high = mid - 1

    return low