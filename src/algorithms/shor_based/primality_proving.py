import math
import random
from fractions import Fraction

from qiskit import transpile
from qiskit_aer import AerSimulator

from src.algorithms.mod_mult_utils.n3_mod_mult_builder import N3ModMultBuilder
from src.algorithms.mod_mult_utils.n4_mod_mult_builder import N4ModMultBuilder
from src.algorithms.mod_mult_utils.unitary_mod_mult import UnitaryModMultBuilder
from src.algorithms.shor.factorization import ShorFactoringAlgorithm


def is_prime(N: int, mode: str = "n4", shots: int = 1024, max_attempts: int = 5,
             is_debug: bool = False, turn_off_lucky_guess: bool = False) -> bool:
    def _debug(msg):
        if is_debug: print(msg)

    _debug(f"\n=== Starting DVGE Primality Test for N={N} (Mode: {mode.upper()}) ===")

    if N < 2:
        return False
    if N in (2, 3, 5, 7, 11, 13):
        return True
    if N % 2 == 0:
        _debug("Number is even.")
        return False

    n_target = math.ceil(math.log2(N))
    n_count = 2 * n_target
    simulator = AerSimulator()

    attempt = 1
    while attempt <= max_attempts:
        a = random.randint(2, N - 1)
        _debug(f"\n--- Attempt {attempt}/{max_attempts} [a={a}] ---")

        gcd = math.gcd(a, N)
        if gcd > 1:
            if turn_off_lucky_guess:
                continue
            _debug(f"Found factor via GCD: gcd({a}, {N}) = {gcd}. N is composite.")
            return False

        euler_val = pow(a, (N - 1) // 2, N)

        if euler_val not in (1, N - 1):
            _debug(f"  > Euler criterion failed: a^((N-1)/2) = {euler_val} mod {N}. N is COMPOSITE.")
            return False

        elif euler_val == 1:
            _debug(f"  > Inconclusive: a^((N-1)/2) == 1 mod N. Retrying with new 'a'.")
            attempt += 1
            continue

        elif euler_val == N - 1:
            _debug(f"  > a^((N-1)/2) == -1 mod N. Proceeding to QUANTUM ORDER FINDING!")

            if mode == "unitary":
                mod_builder = UnitaryModMultBuilder()
            elif mode == "n4":
                mod_builder = N4ModMultBuilder()
            elif mode == "n3":
                mod_builder = N3ModMultBuilder()
            else:
                raise ValueError("Mode must be 'unitary', 'n4' or 'n3'")

            qc = ShorFactoringAlgorithm(a, N, mod_builder).build_circuit()
            compiled_qc = transpile(qc, simulator)
            job = simulator.run(compiled_qc, shots=shots)
            counts = job.result().get_counts()

            counts_sorted = sorted(counts.keys(), key=lambda k: counts[k], reverse=True)

            bitstring = counts_sorted[0]
            measured_str = bitstring.split()[0] if ' ' in bitstring else bitstring
            decimal = int(measured_str, 2)

            if decimal == 0:
                _debug("  > Measured trivial phase 0.")
                bitstring = counts_sorted[1]
                measured_str = bitstring.split()[0] if ' ' in bitstring else bitstring
                decimal = int(measured_str, 2)

            phase = decimal / (2 ** n_count)
            r = Fraction(phase).limit_denominator(N).denominator

            if r is not None and pow(a, r, N) == 1:
                _debug(f"  > Found valid true order r={r}")

                if r == N - 1:
                    _debug(f"  > EXACT MATCH: r = N-1. {N} is definitively PRIME.")
                    return True
                else:
                    _debug(f"  > r != N-1. Retrying.")
                    attempt += 1
                    continue
            else:
                _debug(f"  > Measured r={r} is not the period. Retrying.")
                continue

        attempt += 1

    _debug("\n=== Test Complete ===")
    _debug("The number was not proven to be prime")
    return False