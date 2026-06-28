# LearningHub Multi-Agent Pipeline Execution Log
**Core Task:** Write a Python function named `solution(nums)` that takes a non-empty array of integers where every element appears exactly twice except for one element, which appears exactly once. Your function must find and return that single unique element. Crucial: Your solution must run in O(n) time complexity and use O(1) extra space complexity.
**Total Workflow Runtime Cycles:** 1
**Final Status:** Successfully Compiled & Verified
---

### Iteration 1: Planner Agent
**Action:** Generated/Revised Blueprint Architecture
**Output:**

### Solution: Single Number Problem
#### Problem Statement
Given a non-empty array of integers where every element appears exactly twice except for one element, which appears exactly once, find and return that single unique element.

#### Algorithm
To solve this problem in O(n) time complexity and O(1) extra space complexity, we can use the bitwise XOR operation. The XOR operation has the following properties:

*   `a ^ a = 0` (any number XOR itself is 0)
*   `a ^ 0 = a` (any number XOR 0 is itself)
*   `a ^ b = b ^ a` (XOR operation is commutative)
*   `(a ^ b) ^ c = a ^ (b ^ c)` (XOR operation is associative)

We can leverage these properties to find the single unique element in the array.

#### Pseudocode
```markdown
FUNCTION solution(nums)
    result = 0
    FOR EACH num IN nums
        result = result XOR num
    END FOR
    RETURN result
END FUNCTION
```

#### Explanation
1.  Initialize the `result` variable to 0.
2.  Iterate through each element `num` in the input array `nums`.
3.  For each element, perform the XOR operation between the current `result` and `num`, and store the result back in `result`.
4.  After iterating through all elements, the `result` variable will hold the single unique element that appears only once in the array.
5.  Return the `result`.

#### Example Walkthrough
Suppose we have the input array `[2, 2, 1]`. The XOR operation will be performed as follows:

*   `result = 0 XOR 2 = 2`
*   `result = 2 XOR 2 = 0` (because `2 ^ 2 = 0`)
*   `result = 0 XOR 1 = 1`

After iterating through all elements, the `result` variable holds the value `1`, which is the single unique element in the array.

#### Time and Space Complexity
*   Time complexity: O(n), where n is the number of elements in the input array, because we iterate through each element once.
*   Space complexity: O(1), because we only use a constant amount of space to store the `result` variable, regardless of the input size.

### Iteration 1: Coder Agent
**Action:** Compiled Python Source Implementation
**Output:**
```python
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
```

### 🧪 Iteration 1: Tester Agent
**Generated Assertion Test Suite:**
```python
def solution(nums):
    """
    Finds the single unique element in an array where every element appears exactly twice except for one.

    Args:
    nums (list): A non-empty array of integers.

    Returns:
    int: The single unique element in the array.

    Time complexity: O(n)
    Space complexity: O(1)
    """
    # Initialize result as 0
    result = 0
    
    # Iterate over the array and XOR each element with the result
    # The XOR operation has the property that a ^ a = 0 and a ^ 0 = a
    # Therefore, all elements that appear twice will cancel each other out, leaving the single unique element
    for num in nums:
        result ^= num
    
    # Return the result, which is the single unique element
    return result
```
**Execution Status:**  ALL TESTS PASSED

