import math
import random
import time
from sympy import isprime
from fractions import Fraction

from qiskit import transpile
from qiskit_aer import AerSimulator

from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library import QFTGate
from src.algorithms.mod_mult_utils.mod_mult_builder import ModMultBuilder
from src.algorithms.mod_mult_utils.n3_mod_mult_builder import N3ModMultBuilder
from src.algorithms.mod_mult_utils.n4_mod_mult_builder import N4ModMultBuilder
from src.algorithms.mod_mult_utils.unitary_mod_mult import UnitaryModMultBuilder


class ShorFactoringAlgorithm:

    def __init__(self, a: int, N: int, mult_builder: ModMultBuilder):
        self.a = a
        self.N = N
        self.mult_builder = mult_builder

        self.n_target = math.ceil(math.log2(N))
        self.n_count = 2 * self.n_target

        self.count_reg = QuantumRegister(self.n_count, 'count')
        self.x_reg = QuantumRegister(self.n_target, 'x')
        self.c_reg = ClassicalRegister(self.n_count, 'c')

    def build_circuit(self) -> QuantumCircuit:
        extra_regs = self.mult_builder.get_extra_registers(self.n_target)

        qc = QuantumCircuit(self.count_reg, self.x_reg, *extra_regs, self.c_reg)

        qc.h(self.count_reg)
        qc.x(self.x_reg[0])

        for i in range(self.n_count):
            power = 2 ** i
            mult_gate = self.mult_builder.build_controlled_gate(self.a, self.N, power, self.n_target)

            qubits_to_attach = [self.count_reg[i]] + self.x_reg[:]
            for reg in extra_regs:
                qubits_to_attach += reg[:]

            qc.append(mult_gate, qubits_to_attach)

        qc.append(QFTGate(self.n_count).inverse(), self.count_reg)
        qc.measure(self.count_reg, self.c_reg)

        return qc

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
    if mode == "unitary":
        mod_builder = UnitaryModMultBuilder()
    elif mode == "n4":
        mod_builder = N4ModMultBuilder()
    elif mode == "n3":
        mod_builder = N3ModMultBuilder()
    else:
        raise ValueError("Mode must be 'unitary', 'n4' or 'n3'")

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

        qc = ShorFactoringAlgorithm(a, N, mod_builder).build_circuit()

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
                f1 = math.gcd(pow(a, r // 2, N) - 1, N)
                f2 = math.gcd(pow(a, r // 2, N) + 1, N)

                if f1 not in [1, N] and f2 not in [1, N]:
                    _debug(f"\nSUCCESS: Valid Period r={r} found!")
                    return f1, f2
                else:
                    _debug("  > Found trivial factors. Continuing search...")

        attempt += 1

    _debug("Max attempts reached.")
    raise ValueError("Max attempts reached.")