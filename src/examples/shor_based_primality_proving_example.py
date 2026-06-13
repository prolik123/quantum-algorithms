from src.algorithms.shor_based.primality_proving import is_prime

if __name__ == "__main__":
    print("--- Testing DVGE Primality Proving Algorithm ---")

    # Test with a prime number
    prime_number = 7
    print(f"\nTesting prime number: {prime_number}")
    is_prime_first = is_prime(prime_number, mode="n4", max_attempts=5, is_debug=True)
    print(f"Result: {prime_number} is prime? {is_prime_first}")

    # Test with a composite number
    composite_number = 15
    print(f"\nTesting composite number: {composite_number}")
    is_composite_prime = is_prime(composite_number, mode="n4", max_attempts=5, is_debug=True)
    print(f"Result: {composite_number} is prime? {is_composite_prime}")