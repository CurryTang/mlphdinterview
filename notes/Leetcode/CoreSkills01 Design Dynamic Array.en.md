# Array Related Problems

An array is the foundational contiguous-memory data structure: random index access runs in $O(1)$, while arbitrary insertion or deletion costs $O(n)$ due to element shifting.

Once problems driven primarily by another algorithmic paradigm are separated out, **the core array-native problem patterns fall into three families**:

1. **Prefix Sum & Difference Array**: Discrete integration and differentiation reduce repeated range queries or batch range updates from $O(n)$ to $O(1)$.
2. **Iterator & Array Design**: Layering state cursors, hash indices, or lookahead buffers on top of contiguous arrays to support lazy streaming, $O(1)$ randomized deletion, and low-level buffer management.
3. **Matrix & 2D Grid Simulation**: Mapping 2D coordinates $(r, c)$ onto contracting boundary invariants, algebraic involutions (transpose + row reverse), diagonal keys, or in-place state encoding.

Additional array-indexing techniques that exploit bounded domains or frequencies (such as frequency bucket sort `buckets[freq]`) are grouped into Section 4 ("Other Array Patterns: Frequency Bucket Indexing").

> **Boundary with Combined Paradigms**: Most other problems that take arrays as input are **array + another algorithmic paradigm**, covered in dedicated chapters: **Two Pointers** (in-place deduplication, 3Sum → [Core Skills 15 · Two Pointers](#CoreSkills15%20Two%20Pointers.md)), **Sliding Window** (monotonic contiguous subarrays → [Core Skills 16 · Sliding Window](#CoreSkills16%20Sliding%20Window.md)), **Monotonic Stack / Deque** (next greater element, histogram → [Core Skills 17 · Stack & Monotonic Stack](#CoreSkills17%20Stack%20MinStack%20Monotonic%20Stack.md)), **Binary Search** (sorted/rotated arrays and answer-space search → [Core Skills 18 · Binary Search](#CoreSkills18%20Binary%20Search.md)), and **Greedy / Intervals / DP** (Kadane, merge intervals → [Core Skills 10](#CoreSkills10%20Greedy%20Algorithms.md) / [Core Skills 11](#CoreSkills11%20Interval%20Problems.md)).

```array-patterns-demo
```

---

## 0. Array Fundamentals: Design Dynamic Array

> **Problem**: Implement a resizable array class `DynamicArray` supporting:
> - `DynamicArray(capacity: int)`: initialize an empty array with physical capacity `capacity > 0`.
> - `get(i: int) -> int`: return the element at valid index `i`.
> - `set(i: int, val: int) -> None`: overwrite the element at valid index `i` with `val`.
> - `pushback(val: int) -> None`: append `val` to the end; if `size == capacity`, double the capacity first.
> - `popback() -> int`: remove and return the last element.
> - `resize() -> None`: double the backing capacity and copy existing active elements.
> - `getSize() -> int` / `getCapacity() -> int`: return logical length and physical capacity.

### Core Design & Amortized $O(1)$ Analysis

A static array has a fixed length at allocation time. A dynamic array (C++ `std::vector`, Python `list`, Java `ArrayList`) wraps a contiguous buffer with two distinct fields:

- `size` (logical length): the number of active elements; valid indices lie strictly in $[0, \text{size} - 1]$.
- `capacity` (physical allocation): total allocated slots in the backing buffer, with $\text{capacity} \ge \text{size}$.

When `pushback(val)` sees `size == capacity`, it allocates a new contiguous buffer of size $\max(1, 2 \times \text{capacity})$, copies all active elements, and swaps the backing reference.

Starting from capacity $1$, executing $n = 2^k$ consecutive `pushback` operations triggers resizes at sizes $1, 2, 4, \dots, 2^{k-1}$. Total element copies equal a geometric sum:

$$
1 + 2 + 4 + \dots + 2^{k-1} = 2^k - 1 = n - 1
$$

Adding the $n$ direct writes for the inserted elements yields $2n - 1$ total writes, giving an amortized cost per `pushback` of:

$$
\frac{2n - 1}{n} < 2 = O(1)
$$

| Operation | Worst-Case Time | Amortized Time | Implementation Invariant & Pitfalls |
| :--- | :--- | :--- | :--- |
| `get(i)` / `set(i, val)` | $O(1)$ | $O(1)$ | Bounds-check `0 <= i < size`, never against `capacity` |
| `pushback(val)` | $O(n)$ (on resize) | $O(1)$ | Double capacity and copy old elements when full; never start at capacity `0` |
| `popback()` | $O(1)$ | $O(1)$ | Lazy deletion: only decrement `size`; next `pushback` overwrites the slot |
| Middle insert / delete | $O(n)$ | $O(n)$ | Requires shifting trailing elements to preserve contiguity |

<details class="solution" open>
<summary>DynamicArray Python Implementation</summary>

```python
class DynamicArray:
    def __init__(self, capacity: int = 1):
        self.capacity = max(1, capacity)
        self.data = [0] * self.capacity
        self.size = 0

    def get(self, i: int) -> int:
        if not (0 <= i < self.size):
            raise IndexError("index out of range")
        return self.data[i]

    def set(self, i: int, val: int) -> None:
        if not (0 <= i < self.size):
            raise IndexError("index out of range")
        self.data[i] = val

    def pushback(self, val: int) -> None:
        if self.size == self.capacity:
            self.resize()
        self.data[self.size] = val
        self.size += 1

    def popback(self) -> int:
        if self.size == 0:
            raise IndexError("pop from empty array")
        # Lazy deletion: decrement logical size without zeroing the backing slot
        self.size -= 1
        return self.data[self.size]

    def resize(self) -> None:
        self.capacity *= 2
        new_data = [0] * self.capacity
        for i in range(self.size):
            new_data[i] = self.data[i]
        self.data = new_data

    def getSize(self) -> int:
        return self.size

    def getCapacity(self) -> int:
        return self.capacity
```

In one line: `capacity` tracks physical storage, `size` tracks logical length; `popback` moves `size` without clearing memory.

</details>

---

## 1. Prefix Sum & Difference Array

### Problem Structure & Recognition Signals

Prefix sums and difference arrays are inverse discrete operators (integration $\leftrightarrow$ differentiation) designed for **contiguous range aggregation** and **batch range mutations**:

- **Prefix Sum**: The array is static (or append-only), and queries ask repeatedly for closed-range sums/XORs over $[l, r]$ or count subarrays matching a target sum.
- **Prefix / Suffix Decomposition**: The output at index $i$ requires combining all elements *except* $i$ (e.g., product without division, left/right boundary extrema).
- **Difference Array**: Many range increment operations `add(l, r, delta)` arrive offline before reading back the final array or peak capacity (flight bookings, car pooling, timeline overlaps).

For an array $A[0 \dots n-1]$:

1. **1D Prefix Sum** uses length $n + 1$ with sentinel $P[0] = 0$:

$$
P[i + 1] = P[i] + A[i], \qquad \sum_{k=l}^{r} A[k] = P[r + 1] - P[l]
$$

2. **2D Prefix Sum** uses an $(m + 1) \times (n + 1)$ table $S$, with inclusion-exclusion for submatrix $(r_1, c_1) \to (r_2, c_2)$:

$$
S[r + 1][c + 1] = S[r][c + 1] + S[r + 1][c] - S[r][c] + M[r][c]
$$

$$
\text{Sum}(r_1, c_1, r_2, c_2) = S[r_2 + 1][c_2 + 1] - S[r_1][c_2 + 1] - S[r_2 + 1][c_1] + S[r_1][c_1]
$$

3. **Difference Array** $D$ stores $D[0] = A[0],\, D[i] = A[i] - A[i - 1]$. Adding $\delta$ to closed range $[l, r]$ touches only two endpoints:

$$
D[l] \mathrel{+}= \delta, \qquad D[r + 1] \mathrel{-}= \delta \quad (r + 1 < n)
$$

A single $O(n)$ prefix sweep over $D$ reconstructs the updated array.

### Template 1A: Prefix Sum + HashMap — LC 560. Subarray Sum Equals K

> **Problem**: Given an integer array `nums` (which may contain positive, negative, and zero values) and an integer `k`, return the total number of **contiguous non-empty subarrays** whose elements sum to `k`.
> Example: `nums = [1, 1, 1], k = 2` → `2`; `nums = [1, -1, 0], k = 0` → `3`.

When negative numbers are present, sliding window monotonicity breaks. Rewrite $P[j] - P[i] = k$ as a hash lookup $P[i] = P[j] - k$ for a single $O(n)$ pass:

```python
from collections import defaultdict
from typing import List

def subarraySum(nums: List[int], k: int) -> int:
    # Seed empty prefix sum 0 with count 1 to capture subarrays starting at index 0
    prefix_freq = defaultdict(int)
    prefix_freq[0] = 1

    prefix = 0
    ans = 0
    for x in nums:
        prefix += x
        # Query before inserting current prefix to avoid self-matching when k == 0
        ans += prefix_freq[prefix - k]
        prefix_freq[prefix] += 1
    return ans
```

### Template 1B: Difference Array — LC 370 / LC 1109. Range Addition & Corporate Flight Bookings

> **Problem**: Given an initially all-zero array of length `n` and a list of range updates `(l, r, delta)` that add `delta` to every index in closed interval `[l, r]`, return the resulting array after applying all updates (LC 1109 uses 1-based flight indices; LC 1094 checks whether the reconstructed load ever exceeds `capacity`).
> Example: `n = 5, updates = [(1, 3, 2), (2, 4, 3), (0, 2, -2)]` → `[-2, 0, 3, 5, 3]`.

```python
from typing import List, Tuple

def apply_range_updates(n: int, updates: List[Tuple[int, int, int]]) -> List[int]:
    # Allocate n + 1 slots so r + 1 never needs a boundary check
    diff = [0] * (n + 1)
    for l, r, delta in updates:
        diff[l] += delta
        diff[r + 1] -= delta

    res = [0] * n
    acc = 0
    for i in range(n):
        acc += diff[i]
        res[i] = acc
    return res
```

### Template 1C: 2D Prefix Sum — LC 304. Range Sum Query 2D - Immutable

> **Problem**: Given a 2D integer matrix `matrix`, implement `NumMatrix`:
> - `NumMatrix(matrix)`: preprocess the matrix.
> - `sumRegion(r1, c1, r2, c2)`: return the sum of all elements inside the rectangle bounded by upper-left `(r1, c1)` and lower-right `(r2, c2)` in $O(1)$ time.

```python
from typing import List

class NumMatrix:
    def __init__(self, matrix: List[List[int]]):
        m, n = len(matrix), len(matrix[0])
        self.ps = [[0] * (n + 1) for _ in range(m + 1)]
        for r in range(m):
            for c in range(n):
                self.ps[r + 1][c + 1] = (
                    self.ps[r][c + 1]
                    + self.ps[r + 1][c]
                    - self.ps[r][c]
                    + matrix[r][c]
                )

    def sumRegion(self, r1: int, c1: int, r2: int, c2: int) -> int:
        return (
            self.ps[r2 + 1][c2 + 1]
            - self.ps[r1][c2 + 1]
            - self.ps[r2 + 1][c1]
            + self.ps[r1][c1]
        )
```

### Canonical Example: LC 238. Product of Array Except Self

> **Problem**: Given an integer array `nums`, return an array `output` where `output[i]` equals the product of all elements of `nums` except `nums[i]`. Must run in $O(n)$ time **without using division** (follow-up: $O(1)$ extra space excluding the output array).
> Example: `nums = [1, 2, 4, 6]` → `output = [48, 24, 12, 8]`.

Split the product strictly into left prefix and right suffix products:

$$
\text{output}[i] = \left(\prod_{k=0}^{i-1} \text{nums}[k]\right) \cdot \left(\prod_{k=i+1}^{n-1} \text{nums}[k]\right)
$$

**Key pitfall (write before multiplying)**: Upon arriving at index `i`, `prefix` holds `nums[0] * ... * nums[i - 1]`. Write `prefix` first, then update `prefix *= nums[i]`, which excludes `nums[i]` itself and naturally handles zeros.

<details class="solution">
<summary>Expand Solution 1: Explicit Prefix / Suffix Arrays (O(n) Extra Space)</summary>

```python
from typing import List

class Solution:
    def productExceptSelf(self, nums: List[int]) -> List[int]:
        prefix = []
        suffix = []
        pre_cum = 1
        suff_cum = 1

        for i in range(len(nums)):
            prefix.append(pre_cum)
            pre_cum *= nums[i]

            suffix.append(suff_cum)
            suff_cum *= nums[-1 - i]

        suffix = suffix[::-1]
        return [prefix[i] * suffix[i] for i in range(len(nums))]
```

</details>

<details class="solution" open>
<summary>Expand Solution 2: Space-Optimized Version (O(1) Extra Space)</summary>

```python
from typing import List

class Solution:
    def productExceptSelf(self, nums: List[int]) -> List[int]:
        n = len(nums)
        output = [1] * n

        # Pass 1: store strictly-left product into output[i]
        prefix = 1
        for i in range(n):
            output[i] = prefix
            prefix *= nums[i]

        # Pass 2: multiply by strictly-right product tracked in scalar suffix
        suffix = 1
        for i in range(n - 1, -1, -1):
            output[i] *= suffix
            suffix *= nums[i]

        return output
```

Complexity: $O(n)$ time, $O(1)$ extra space excluding the output array.

</details>

---

## 2. Iterator & Array Design

### Problem Structure & Recognition Signals

These problems ask for a stateful class with strict time or memory constraints, typically built around three core mechanisms:

1. **Lazy-Advancing Iterators**: For jagged 2D arrays, nested lists, or interleaved streams (LC 251, LC 341, LC 281), **do not eagerly flatten the input in `__init__`** (which wastes $O(N)$ memory and breaks streaming semantics). Maintain a private helper `_advance()` enforcing one invariant: **whenever `hasNext()` returns `True`, the cursor (or stack top) already points to a valid next element**.
2. **Hybrid Array + HashMap Indexing**: Combining $O(1)$ value lookup/deletion with $O(1)$ uniform random sampling (LC 380, LC 381). The array stores elements densely for random indexing; the map tracks `val -> index`; deletion swaps the target with the tail element (`Swap-with-Last`) before calling `pop()`.
3. **Lookahead Buffers & Contiguous Memory Simulation**: Wrapping an iterator with a single-slot cache for `peek()` (LC 284), or simulating fixed-size aligned memory buffers.

### Template 2A: Lazy 2D Vector Iterator — LC 251. Flatten 2D Vector

> **Problem**: Given a 2D integer array `vec` that may contain empty rows (e.g., `[[1, 2], [], [3], [], [4, 5]]`), design an iterator `Vector2D` using $O(1)$ extra space (no eager flattening):
> - `next() -> int`: return the next integer and advance the cursor.
> - `hasNext() -> bool`: return `True` if remaining elements exist, otherwise `False`.

```python
from typing import List

class Vector2D:
    def __init__(self, vec: List[List[int]]):
        self.vec = vec
        self.r = 0
        self.c = 0

    def _advance(self) -> None:
        # Invariant: on exit, either exhausted or (r, c) points to a valid element
        while self.r < len(self.vec) and self.c == len(self.vec[self.r]):
            self.r += 1
            self.c = 0

    def next(self) -> int:
        if not self.hasNext():
            raise StopIteration
        val = self.vec[self.r][self.c]
        self.c += 1
        return val

    def hasNext(self) -> bool:
        self._advance()
        return self.r < len(self.vec)
```

> **Generalizing to Arbitrary Nesting (LC 341 Flatten Nested List Iterator)**: Replace `(r, c)` with an explicit `stack` initialized with reversed top-level items. In `_advance()`, run `while stack and not stack[-1].isInteger(): stack.extend(reversed(stack.pop().getList()))`. Every element is pushed and popped at most once, preserving amortized $O(1)$ per step.

### Template 2B: Single-Slot Lookahead Iterator — LC 284. Peeking Iterator

> **Problem**: Given an underlying `iterator` supporting only `hasNext()` and `next()`, wrap it in `PeekingIterator` adding `peek() -> int` (returns the next element without advancing the underlying iterator), with all methods running in $O(1)$ time.

```python
class PeekingIterator:
    def __init__(self, iterator):
        self.it = iterator
        self._has_next = iterator.hasNext()
        self._buf = iterator.next() if self._has_next else None

    def peek(self) -> int:
        return self._buf

    def next(self) -> int:
        val = self._buf
        self._has_next = self.it.hasNext()
        self._buf = self.it.next() if self._has_next else None
        return val

    def hasNext(self) -> bool:
        return self._has_next
```

### Template 2C: Swap-with-Last `O(1)` Array + HashMap — LC 380. Insert Delete GetRandom O(1)

> **Problem**: Design a `RandomizedSet` supporting all three operations in average $O(1)$ time:
> - `insert(val: int) -> bool`: insert `val` if absent and return `True`; otherwise return `False`.
> - `remove(val: int) -> bool`: remove `val` if present and return `True`; otherwise return `False`.
> - `getRandom() -> int`: return a uniformly random element from the current non-empty set.

```python
import random

class RandomizedSet:
    def __init__(self):
        self.vals = []
        self.val_to_idx = {}

    def insert(self, val: int) -> bool:
        if val in self.val_to_idx:
            return False
        self.val_to_idx[val] = len(self.vals)
        self.vals.append(val)
        return True

    def remove(self, val: int) -> bool:
        if val not in self.val_to_idx:
            return False
        idx = self.val_to_idx[val]
        last_val = self.vals[-1]

        # Order matters: overwrite and update map BEFORE pop & del
        # so removing the tail element itself works with zero special cases
        self.vals[idx] = last_val
        self.val_to_idx[last_val] = idx
        self.vals.pop()
        del self.val_to_idx[val]
        return True

    def getRandom(self) -> int:
        return random.choice(self.vals)
```

### Systems Extension: 8-Byte Aligned Memory Allocator

> **Problem**: Simulate a fixed-capacity contiguous memory buffer of `capacity` bytes (`0` indicates free) supporting:
> - `alloc(alloc_id: int, size: int) -> int`: find the earliest contiguous free block of length `size` whose **starting index is a multiple of 8**; mark all bytes in that block with `alloc_id` and return the start index, or `-1` if unavailable.
> - `erase(alloc_id: int) -> int`: free all bytes marked with `alloc_id` (reset to `0`) and return the total number of freed bytes.

<details class="solution">
<summary>Expand MemoryAllocator Implementation</summary>

```python
class MemoryAllocator:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.memory = [0] * capacity  # 0: free, non-zero: alloc_id

    def alloc(self, alloc_id: int, size: int) -> int:
        for start in range(0, self.capacity - size + 1, 8):
            if all(self.memory[i] == 0 for i in range(start, start + size)):
                for i in range(start, start + size):
                    self.memory[i] = alloc_id
                return start
        return -1

    def erase(self, alloc_id: int) -> int:
        freed = 0
        for i in range(self.capacity):
            if self.memory[i] == alloc_id:
                self.memory[i] = 0
                freed += 1
        return freed
```

</details>

---

## 3. Matrix & 2D Grid Simulation

### Problem Structure & Recognition Signals

Outside graph search (BFS/DFS) and grid DP, native 2D matrix problems revolve around **coordinate mappings and in-place invariants**, falling into four sub-patterns:

| Sub-Pattern | Core Invariant / Coordinate Rule | Canonical Problems |
| :--- | :--- | :--- |
| **Four-Boundary Contraction** | Maintain closed bounds `top <= bottom` and `left <= right`; tighten each bound immediately after sweeping its edge; guard edges 3 & 4 against single-row/column double-visits | LC 54 Spiral Matrix, LC 59 Spiral Matrix II |
| **Algebraic Rotation** | Clockwise $90^\circ$: $(r, c) \to (c, n-1-r)$ factors into "transpose across main diagonal + reverse each row"; counter-clockwise $90^\circ$ is "transpose + reverse each column" | LC 48 Rotate Image |
| **Diagonal Grouping** | Anti-diagonals share constant $r + c$; main diagonals share constant $r - c$ | LC 498 Diagonal Traverse, LC 1329 Sort Matrix Diagonally |
| **In-Place Markers / Bit-Packing** | Reuse row 0 / col 0 as marker flags, or pack next-step state into higher bits `(next_state << 1) \| curr_state` for $O(1)$ extra space | LC 73 Set Matrix Zeroes, LC 289 Game of Life |

### Template 3A: Four-Boundary Spiral Traversal — LC 54. Spiral Matrix

> **Problem**: Given an $m \times n$ integer matrix `matrix`, return all elements of the matrix in **clockwise spiral order**.
> Example: `[[1,2,3],[4,5,6],[7,8,9]]` → `[1,2,3,6,9,8,7,4,5]`.

```python
from typing import List

def spiral_order(matrix: List[List[int]]) -> List[int]:
    if not matrix or not matrix[0]:
        return []
    top, bottom = 0, len(matrix) - 1
    left, right = 0, len(matrix[0]) - 1
    res = []

    while top <= bottom and left <= right:
        # 1. Top edge: left -> right
        for c in range(left, right + 1):
            res.append(matrix[top][c])
        top += 1

        # 2. Right edge: top -> bottom
        for r in range(top, bottom + 1):
            res.append(matrix[r][right])
        right -= 1

        # 3. Bottom edge: right -> left (guard single remaining row)
        if top <= bottom:
            for c in range(right, left - 1, -1):
                res.append(matrix[bottom][c])
            bottom -= 1

        # 4. Left edge: bottom -> top (guard single remaining column)
        if left <= right:
            for r in range(bottom, top - 1, -1):
                res.append(matrix[r][left])
            left += 1

    return res
```

### Template 3B: In-Place 90° Clockwise Rotation — LC 48. Rotate Image

> **Problem**: Given an $n \times n$ 2D matrix `matrix` representing an image, **rotate the image by $90^\circ$ clockwise in-place** using $O(1)$ extra space (do not allocate another 2D matrix).

```python
from typing import List

def rotate_clockwise_90(matrix: List[List[int]]) -> None:
    n = len(matrix)
    # 1. Transpose across main diagonal (inner loop starts at r + 1)
    for r in range(n):
        for c in range(r + 1, n):
            matrix[r][c], matrix[c][r] = matrix[c][r], matrix[r][c]

    # 2. Reverse each row horizontally
    for row in matrix:
        row.reverse()
```

### Template 3C: In-Place State Encoding — LC 73. Set Matrix Zeroes & LC 289. Game of Life

> **Problem (LC 73 Set Matrix Zeroes)**: Given an $m \times n$ integer matrix, if an element is `0`, set its entire row and column to `0` **in-place** using $O(1)$ extra space.
>
> **Problem (LC 289 Game of Life)**: Given an $m \times n$ grid of `0` (dead) and `1` (live) cells, update every cell **simultaneously and in-place** ($O(1)$ extra space) based on its 8 neighbors (a live cell survives iff it has 2 or 3 live neighbors; a dead cell becomes live iff it has exactly 3 live neighbors).

When a full matrix must be updated simultaneously in $O(1)$ extra space, newly written states must not corrupt unread old states:

- **LC 73**: Record whether row 0 and col 0 originally contain `0` in two booleans, reuse row 0 and col 0 to mark inner zeros, zero inner cells `[1..m-1][1..n-1]`, and finally apply the two booleans to row 0 and col 0.
- **LC 289**: Read only `bit 0` (`cell & 1`) as the current state, write the next state into `bit 1` (`cell |= next_state << 1`), and shift every cell right by 1 (`cell >>= 1`) in a final pass.

<details class="solution">
<summary>Expand LC 73 & LC 289 In-Place Templates</summary>

```python
from typing import List

def set_zeroes(matrix: List[List[int]]) -> None:
    m, n = len(matrix), len(matrix[0])
    row0_zero = any(matrix[0][c] == 0 for c in range(n))
    col0_zero = any(matrix[r][0] == 0 for r in range(m))

    for r in range(1, m):
        for c in range(1, n):
            if matrix[r][c] == 0:
                matrix[r][0] = 0
                matrix[0][c] = 0

    for r in range(1, m):
        for c in range(1, n):
            if matrix[r][0] == 0 or matrix[0][c] == 0:
                matrix[r][c] = 0

    if row0_zero:
        for c in range(n):
            matrix[0][c] = 0
    if col0_zero:
        for r in range(m):
            matrix[r][0] = 0


def game_of_life(board: List[List[int]]) -> None:
    m, n = len(board), len(board[0])
    for r in range(m):
        for c in range(n):
            live_neighbors = 0
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < m and 0 <= nc < n:
                        live_neighbors += board[nr][nc] & 1  # read old state (bit 0)

            alive = board[r][c] & 1
            if (alive and live_neighbors in (2, 3)) or (not alive and live_neighbors == 3):
                board[r][c] |= 2  # write next state into bit 1

    for r in range(m):
        for c in range(n):
            board[r][c] >>= 1  # commit next state
```

</details>

---

## 4. Other Array Patterns: Frequency Bucket Indexing

Beyond the three primary categories above, another important array technique **uses bounded values or frequencies directly as array indices**, eliminating the $O(n \log n)$ or $O(n \log k)$ comparison overhead of sorting or heaps.

### Canonical Example: LC 347. Top K Frequent Elements

> **Problem**: Given an integer array `nums` and an integer `k`, return the `k` most frequent elements in any order. Target time complexity better than $O(n \log n)$ (optimal: $O(n)$).
> Example: `nums = [1, 1, 1, 2, 2, 3], k = 2` → `[1, 2]`.

There are two standard approaches:

1. **Heap ($O(n \log k)$)**: Count frequencies with `Counter`, then extract top $k$ via `heapq.nlargest(k, count.keys(), key=count.get)`. Preferred for **streaming inputs** when $n$ is huge and only a live top $k$ is needed.
2. **Frequency Bucket Sort ($O(n)$)**: Given the full array, no element's frequency can exceed `len(nums)`, so frequencies lie strictly in `[1, n]`. Allocate `buckets` of length `n + 1`, place each number into `buckets[freq]`, and scan backward from `n` down to `1` until `k` elements are collected.

| Approach | Time Complexity | Space Complexity | Best Fit |
| :--- | :--- | :--- | :--- |
| Heap / `heapq.nlargest` | $O(n \log k)$ | $O(m + k)$ ($m$ distinct values) | Streaming data / online top-$k$ maintenance |
| Frequency Buckets (`buckets[freq]`) | $O(n)$ | $O(n)$ | Full static array; bounded frequency $\le n$ removes the $\log k$ factor |

<details class="solution" open>
<summary>Expand O(n) Bucket Sort & Heap Solutions</summary>

```python
from collections import Counter
import heapq
from typing import List

# Route 1: Heap O(n log k)
def topKFrequent_heap(nums: List[int], k: int) -> List[int]:
    count = Counter(nums)
    return heapq.nlargest(k, count.keys(), key=count.get)

# Route 2: Frequency Bucket Sort O(n)
def topKFrequent_bucket(nums: List[int], k: int) -> List[int]:
    count = Counter(nums)
    buckets = [[] for _ in range(len(nums) + 1)]

    for num, freq in count.items():
        buckets[freq].append(num)

    result = []
    for freq in range(len(buckets) - 1, 0, -1):
        for num in buckets[freq]:
            result.append(num)
            if len(result) == k:
                return result
    return result
```

</details>

---

## 5. Pattern Decision Matrix & Paradigm Boundaries

Use this quick lookup to distinguish the array-native templates from combined paradigms:

| Problem Signal | Category | Core Invariant / Go-To Template |
| :--- | :--- | :--- |
| Repeated range sums / submatrix sums / subarray count with negatives | **Core 1 · Prefix Sum** | `P[r+1] - P[l]` or `prefix_freq[prefix - k]` |
| Many batch range increments followed by final readout | **Core 1 · Difference Array** | `diff[l] += d; diff[r+1] -= d` + prefix sweep |
| Product / extrema excluding index `i` | **Core 1 · Prefix / Suffix** | Write output before multiplying; bidirectional $O(1)$ space |
| Nested/2D lazy stream, `peek()`, `O(1)` insert/delete/random, aligned pool | **Core 2 · Iterator & Design** | `_advance()` cursor invariant; array + map swap-with-last |
| Spiral traversal, in-place rotation, diagonals, simultaneous grid step | **Core 3 · Matrix Simulation** | 4-bound shrink, transpose + flip, `r ± c`, bit-packing `bit 1` |
| Bounded frequency or value range $O(n)$ Top K / missing positive | **Other · Bucket Indexing** | Map frequency or value directly to array index `buckets[freq]` |
| Non-negative contiguous subarray / frequency window | Combined · Sliding Window | Monotonic `[left, right]` window (Core Skills 16) |
| Next greater/smaller element, histogram area | Combined · Monotonic Stack | Strictly monotonic stack (Core Skills 17) |
| Sorted/rotated search or minimize-the-maximum | Combined · Binary Search | Monotonic feasibility predicate (Core Skills 18) |
| In-place deduplication, k-Sum, 3-way partition | Combined · Two Pointers | Fast/slow or converging pointers (Core Skills 15) |
