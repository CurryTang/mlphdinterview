# Array Related Problems

An array is the foundational contiguous-memory data structure: random index access runs in $O(1)$, while arbitrary insertion or deletion costs $O(n)$ due to element shifting.

Once problems driven primarily by another algorithmic paradigm are separated out, **the core array-native problem patterns fall into three families**:

1. **Prefix Sum & Difference Array**: Discrete integration and differentiation reduce repeated range queries or batch range updates from $O(n)$ to $O(1)$.
2. **Iterator & Array Design**: Layering state cursors, hash indices, or lookahead buffers on top of contiguous arrays to support lazy streaming, $O(1)$ randomized deletion, and low-level buffer management.
3. **Matrix & 2D Grid Simulation**: Mapping 2D coordinates $(r, c)$ onto contracting boundary invariants, algebraic involutions (transpose + row reverse), diagonal keys, or in-place state encoding.

> **Boundary with Combined Paradigms**: Most other problems that take arrays as input are **array + another algorithmic paradigm**, covered in dedicated chapters: **Two Pointers** (in-place deduplication, 3Sum → [Core Skills 15 · Two Pointers](#CoreSkills15%20Two%20Pointers.md)), **Sliding Window** (monotonic contiguous subarrays → [Core Skills 16 · Sliding Window](#CoreSkills16%20Sliding%20Window.md)), **Monotonic Stack / Deque** (next greater element, histogram → [Core Skills 17 · Stack & Monotonic Stack](#CoreSkills17%20Stack%20MinStack%20Monotonic%20Stack.md)), **Binary Search** (sorted/rotated arrays and answer-space search → [Core Skills 18 · Binary Search](#CoreSkills18%20Binary%20Search.md)), and **Greedy / Intervals / DP** (Kadane, merge intervals → [Core Skills 10](#CoreSkills10%20Greedy%20Algorithms.md) / [Core Skills 11](#CoreSkills11%20Interval%20Problems.md)). This chapter focuses on dynamic array fundamentals and the three array-native patterns above.

```array-patterns-demo
```

---

## 0. Array Fundamentals: Dynamic Array Implementation

A static array has a fixed length at allocation time. A dynamic array (C++ `std::vector`, Python `list`, Java `ArrayList`) wraps a contiguous buffer with two distinct fields:

- `size` (logical length): the number of active elements; valid indices lie strictly in $[0, \text{size} - 1]$.
- `capacity` (physical allocation): total allocated slots in the backing buffer, with $\text{capacity} \ge \text{size}$.

### Doubling Resize & Amortized $O(1)$ Analysis

When `pushback(val)` sees `size == capacity`, it allocates a new contiguous buffer of size $\max(1, 2 \times \text{capacity})$, copies all active elements, and swaps the backing reference.

Starting from capacity $1$, executing $n = 2^k$ consecutive `pushback` operations triggers resizes at sizes $1, 2, 4, \dots, 2^{k-1}$. Total element copies equal a geometric sum:

$$
1 + 2 + 4 + \dots + 2^{k-1} = 2^k - 1 = n - 1
$$

Adding the $n$ direct writes for the inserted elements yields $2n - 1$ total writes, giving an amortized cost per `pushback` of:

$$
\frac{2n - 1}{n} < 2 = O(1)
$$

| Operation | Worst-Case Time | Amortized Time | Implementation Invariant |
| :--- | :--- | :--- | :--- |
| `get(i)` / `set(i, val)` | $O(1)$ | $O(1)$ | Bounds-check `0 <= i < size`, never against `capacity` |
| `pushback(val)` | $O(n)$ (on resize) | $O(1)$ | Double capacity when full; guard initial `capacity == 0` with `max(1, ...)` |
| `popback()` | $O(1)$ | $O(1)$ | Lazy deletion: only decrement `size`; next `pushback` overwrites the slot |
| Middle insert / delete | $O(n)$ | $O(n)$ | Requires shifting trailing elements to preserve contiguity |

### Reference Implementation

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
            self._resize(self.capacity * 2)
        self.data[self.size] = val
        self.size += 1

    def popback(self) -> int:
        if self.size == 0:
            raise IndexError("pop from empty array")
        # Lazy deletion: decrement logical size without zeroing the backing slot
        self.size -= 1
        return self.data[self.size]

    def _resize(self, new_capacity: int) -> None:
        new_data = [0] * new_capacity
        for i in range(self.size):
            new_data[i] = self.data[i]
        self.data = new_data
        self.capacity = new_capacity

    def getSize(self) -> int:
        return self.size

    def getCapacity(self) -> int:
        return self.capacity
```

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

### Reusable Templates

#### Template 1A: Prefix Sum + HashMap (Subarray Sum with Negatives, LC 560 / LC 525 / LC 974)

When negative numbers are present, sliding window monotonicity breaks. Rewrite $P[j] - P[i] = k$ as a hash lookup $P[i] = P[j] - k$ for a single $O(n)$ pass:

```python
from collections import defaultdict
from typing import List

def count_subarrays_with_sum(nums: List[int], k: int) -> int:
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

#### Template 1B: Difference Array (Batch Range Updates, LC 370 / LC 1094 / LC 1109)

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

#### Template 1C: 2D Prefix Sum (Submatrix Range Query, LC 304)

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

### Canonical Example: Product of Array Except Self (LC 238)

Compute `output[i]` as the product of all elements except `nums[i]` in $O(n)$ time **without division**, splitting strictly into left prefix and right suffix products:

$$
\text{output}[i] = \left(\prod_{k=0}^{i-1} \text{nums}[k]\right) \cdot \left(\prod_{k=i+1}^{n-1} \text{nums}[k]\right)
$$

Write `output[i]` *before* multiplying by `nums[i]` so the product excludes `i` itself and handles zeros cleanly.

<details class="solution">
<summary>Expand O(1) Extra-Space Solution</summary>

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

### Reusable Templates

#### Template 2A: Lazy 2D Vector Iterator (`_advance()` Invariant, LC 251)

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

#### Template 2B: Single-Slot Lookahead Iterator (LC 284 Peeking Iterator)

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

#### Template 2C: Swap-with-Last `O(1)` Array + HashMap (LC 380 RandomizedSet)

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

Contiguous arrays also model fixed-capacity memory pools with alignment constraints (start address must be a multiple of 8):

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

### Reusable Templates

#### Template 3A: Four-Boundary Spiral Traversal (LC 54 Spiral Matrix)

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

#### Template 3B: In-Place 90° Clockwise Rotation (LC 48 Rotate Image)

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

#### Template 3C: In-Place State Encoding (Row/Col Markers LC 73 & Bit-Packing LC 289)

When a full matrix must be updated simultaneously in $O(1)$ extra space, newly written states must not corrupt unread old states:

- **Zero Propagation (LC 73 Set Matrix Zeroes)**: Record whether row 0 and col 0 originally contain `0` in two booleans, reuse row 0 and col 0 to mark inner zeros, zero inner cells `[1..m-1][1..n-1]`, and finally apply the two booleans to row 0 and col 0.
- **Simultaneous Cellular Automata (LC 289 Game of Life)**: Read only `bit 0` (`cell & 1`) as the current state, write the next state into `bit 1` (`cell |= next_state << 1`), and shift every cell right by 1 (`cell >>= 1`) in a final pass.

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

## 4. Pattern Decision Matrix & Paradigm Boundaries

Use this quick lookup to distinguish the three array-native templates from combined paradigms:

| Problem Signal | Category | Core Invariant / Go-To Template |
| :--- | :--- | :--- |
| Repeated range sums / submatrix sums / subarray count with negatives | **Core 1 · Prefix Sum** | `P[r+1] - P[l]` or `prefix_freq[prefix - k]` |
| Many batch range increments followed by final readout | **Core 1 · Difference Array** | `diff[l] += d; diff[r+1] -= d` + prefix sweep |
| Product / extrema excluding index `i` | **Core 1 · Prefix / Suffix** | Write output before multiplying; bidirectional $O(1)$ space |
| Nested/2D lazy stream, `peek()`, or `O(1)` insert/delete/random | **Core 2 · Iterator & Design** | `_advance()` cursor invariant; array + map swap-with-last |
| Spiral traversal, in-place rotation, diagonals, simultaneous grid step | **Core 3 · Matrix Simulation** | 4-bound shrink, transpose + flip, `r ± c`, bit-packing `bit 1` |
| Non-negative contiguous subarray / frequency window | Combined · Sliding Window | Monotonic `[left, right]` window (Core Skills 16) |
| Next greater/smaller element, histogram area | Combined · Monotonic Stack | Strictly monotonic stack (Core Skills 17) |
| Sorted/rotated search or minimize-the-maximum | Combined · Binary Search | Monotonic feasibility predicate (Core Skills 18) |
| In-place deduplication, k-Sum, 3-way partition | Combined · Two Pointers | Fast/slow or converging pointers (Core Skills 15) |
