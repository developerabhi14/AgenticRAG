def solution(nums):
    """
    This function finds and returns the single unique element in a non-empty array of integers.
    Every element appears exactly twice except for one element, which appears exactly once.

    Args:
        nums (list): A list of integers.

    Returns:
        int: The single unique element in the array.
    """
    result = 0
    for num in nums:
        # Perform XOR operation between the current result and num
        result = result ^ num
    return result

# Example usage
nums = [2, 2, 1]
print(solution(nums))  # Output: 1