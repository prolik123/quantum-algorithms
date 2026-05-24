import math
import random
import time
from sympy import isprime
from fractions import Fraction

from qiskit import transpile
from qiskit_aer import AerSimulator

from src.algorithms.shor.shor_n3 import ShorN3Algorithm
from src.algorithms.shor.shor_n4 import ShorN4Algorithm
from src.algorithms.shor.shor_unitary import ShorUnitaryAlgorithm


def factorize(N, mode="unitary", max_attempts=5, is_debug=False, turn_off_lucky_guess=False) -> tuple[int, int]:
    def _is_perfect_power(n):
        for b in range(2, int(math.log2(n)) + 1):
            a = round(n ** (1 / b))
            if a ** b == n:
                return a, b
        return None

    def _debug(msg):
        if is_debug: print(msg)

    _debug(f"\n=== Starting Shor's Algorithm (Mode: {mode.upper()}) for N={N} ===")

    if N % 2 == 0:
        _debug("Number is even.")
        return 2, N // 2

    if isprime(N):
        _debug("Number is prime.")
        return 1, N

    perfect_power = _is_perfect_power(N)
    if perfect_power:
        _debug(f"Perfect power {perfect_power[0]}^{perfect_power[1]}.")
        return perfect_power[0], N // perfect_power[0]

    n_target = math.ceil(math.log2(N))
    n_count = 2 * n_target
    simulator = AerSimulator()

    attempt = 1
    while attempt <= max_attempts:
        a = random.randint(2, N - 1)
        _debug(f"\n--- Attempt {attempt} [a={a}] ---")

        gcd = math.gcd(a, N)
        if gcd > 1:
            if turn_off_lucky_guess:
                continue
            _debug(f"Lucky guess! GCD({a}, {N}) = {gcd}")
            return gcd, N // gcd

        _debug("Building Quantum Circuit...")
        start_time = time.time()

        if mode == "unitary":
            shor_builder = ShorUnitaryAlgorithm(a, N)
        elif mode == "n4":
            shor_builder = ShorN4Algorithm(a, N)
        elif mode == "n3":
            shor_builder = ShorN3Algorithm(a, N)
        else:
            raise ValueError("Mode must be 'unitary', 'n4' or 'n3'")

        qc = shor_builder.build_circuit()

        _debug(f"Circuit built in {time.time() - start_time:.2f}s (Depth: {qc.depth()})")
        _debug("Transpiling and Simulating...")

        compiled_qc = transpile(qc, simulator, optimization_level=1 if mode == "unitary" else 3)
        job = simulator.run(compiled_qc, shots=1024)
        counts = job.result().get_counts()

        sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        for bitstring, count in sorted_counts[:5]:
            measured_str = bitstring.split()[0] if ' ' in bitstring else bitstring
            decimal = int(measured_str, 2)

            if decimal == 0:
                continue

            phase = decimal / (2 ** n_count)
            r = Fraction(phase).limit_denominator(N).denominator

            _debug(f"  > Measured phase {phase:.4f} -> r={r} (Hits: {count})")

            if r > 0 and r % 2 == 0 and pow(a, r, N) == 1:
                f1 = math.gcd(pow(a, r // 2) - 1, N)
                f2 = math.gcd(pow(a, r // 2) + 1, N)

                if f1 not in [1, N] and f2 not in [1, N]:
                    _debug(f"\nSUCCESS: Valid Period r={r} found!")
                    return f1, f2
                else:
                    _debug("  > Found trivial factors. Continuing search...")

        attempt += 1

    _debug("Max attempts reached.")
    raise ValueError("Max attempts reached.")


if __name__ == "__main__":
    #print("Result Unitary:", factorize(15, mode="unitary", is_debug=False, turn_off_lucky_guess=True))
    #print("Result N^4:", factorize(15, mode="n4", is_debug=False, turn_off_lucky_guess=True))
    print("Result N^3:", factorize(35, mode="n3", is_debug=True, turn_off_lucky_guess=True, max_attempts=15))