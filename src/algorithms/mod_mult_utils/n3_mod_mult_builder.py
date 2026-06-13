from qiskit import QuantumCircuit, QuantumRegister
from src.algorithms.mod_mult_utils.mod_mult_builder import ModMultBuilder

class N3ModMultBuilder(ModMultBuilder):

    def get_extra_registers(self, num_target_qubits: int):
        return [
            QuantumRegister(num_target_qubits + 1, 'accum'),
            QuantumRegister(num_target_qubits + 1, 'carry'),
            QuantumRegister(1, 'aux')
        ]

    @classmethod
    def _rca_add_constant(cls, num_qubits, constant):
        if constant < 0:
            constant = (2 ** num_qubits) + constant

        target = QuantumRegister(num_qubits, 'target')
        carry = QuantumRegister(num_qubits, 'carry')
        qc = QuantumCircuit(target, carry, name=f"+{constant}_RCA")
        return qc.to_gate()

    @classmethod
    def _rca_mod_add(cls, num_qubits, a, N):
        ctrl = QuantumRegister(1, 'ctrl')
        target = QuantumRegister(num_qubits, 'target')
        carry = QuantumRegister(num_qubits, 'carry')
        aux = QuantumRegister(1, 'aux')

        qc = QuantumCircuit(ctrl, target, carry, aux, name=f"+{a} mod {N}")

        add_a = cls._rca_add_constant(num_qubits, a).control(1)
        sub_N = cls._rca_add_constant(num_qubits, -N)
        add_N = cls._rca_add_constant(num_qubits, N).control(1)
        sub_a = cls._rca_add_constant(num_qubits, -a).control(1)

        qc.append(add_a, [ctrl[0]] + target[:] + carry[:])
        qc.append(sub_N, target[:] + carry[:])
        qc.cx(target[-1], aux[0])
        qc.append(add_N, [aux[0]] + target[:] + carry[:])
        qc.append(sub_a, [ctrl[0]] + target[:] + carry[:])
        qc.x(target[-1])
        qc.cx(target[-1], aux[0])
        qc.x(target[-1])
        qc.append(add_a, [ctrl[0]] + target[:] + carry[:])

        return qc.to_gate()

    @classmethod
    def _c_mod_mult(cls, num_qubits, a, N):
        ctrl = QuantumRegister(1, 'ctrl')
        x_reg = QuantumRegister(num_qubits, 'x')
        accum = QuantumRegister(num_qubits + 1, 'accum')
        carry = QuantumRegister(num_qubits + 1, 'carry')
        aux = QuantumRegister(1, 'aux')

        qc = QuantumCircuit(ctrl, x_reg, accum, carry, aux, name=f"*{a} mod {N}")

        for i in range(num_qubits):
            shifted_a = (a * (2 ** i)) % N
            mod_adder = cls._rca_mod_add(num_qubits + 1, shifted_a, N).control(1)
            qc.append(mod_adder, [ctrl[0], x_reg[i]] + accum[:] + carry[:] + [aux[0]])

        return qc.to_gate()

    def build_controlled_gate(self, base: int, modulus: int, power: int, num_target_qubits: int):
        ctrl = QuantumRegister(1, 'ctrl')
        x_reg = QuantumRegister(num_target_qubits, 'x')
        accum_reg = QuantumRegister(num_target_qubits + 1, 'accum')
        carry_reg = QuantumRegister(num_target_qubits + 1, 'carry')
        aux_reg = QuantumRegister(1, 'aux')

        sub_qc = QuantumCircuit(ctrl, x_reg, accum_reg, carry_reg, aux_reg, name=f"({base}^{power})mod{modulus}")

        a_pow_mod = pow(base, power, modulus)
        multiplier = self._c_mod_mult(num_target_qubits, a_pow_mod, modulus)
        sub_qc.append(multiplier, [ctrl[0]] + x_reg[:] + accum_reg[:] + carry_reg[:] + [aux_reg[0]])

        for j in range(num_target_qubits):
            sub_qc.cswap(ctrl[0], x_reg[j], accum_reg[j])

        a_inv = pow(a_pow_mod, -1, modulus)
        inv_multiplier = self._c_mod_mult(num_target_qubits, a_inv, modulus).inverse()
        sub_qc.append(inv_multiplier, [ctrl[0]] + x_reg[:] + accum_reg[:] + carry_reg[:] + [aux_reg[0]])

        return sub_qc.to_gate()