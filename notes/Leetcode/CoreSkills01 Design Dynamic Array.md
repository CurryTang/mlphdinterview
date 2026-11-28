# Array Related Problems

数组（Array）是最基础的连续内存数据结构，支持 $O(1)$ 随机访问，但在任意位置插入与删除需要 $O(n)$ 元素搬移。

在算法问题中，剥离掉与其他范式结合的题目后，**围绕数组自身结构展开的核心题型主要归结为三类**：

1. **前缀和与差分数组 (Prefix Sum & Difference Array)**：利用离散积分与离散微分，将频繁的区间查询或批量区间修改压降至 $O(1)$。
2. **迭代器与数据流设计 (Iterator & Array Design)**：在连续内存之上叠加状态指针、哈希索引或懒加载游标，实现流式读取、$O(1)$ 随机删除与底层缓冲区管理。
3. **矩阵变换与网格模拟 (Matrix & 2D Grid Simulation)**：将二维下标 $(r, c)$ 映射到边界收缩不变量、代数对合变换（转置 + 翻转）或原地状态编码。

> **与其他算法范式的边界**：其余大量以数组为输入的题目，本质上是**数组 + 其他算法范式**的组合——例如**双指针**（原地去重、三数之和，见 [Core Skills 15 · Two Pointers](#CoreSkills15%20Two%20Pointers.md)）、**滑动窗口**（单调连续子数组，见 [Core Skills 16 · Sliding Window](#CoreSkills16%20Sliding%20Window.md)）、**单调栈**（下一个更大元素、柱状图最大矩形，见 [Core Skills 17 · Stack & Monotonic Stack](#CoreSkills17%20Stack%20MinStack%20Monotonic%20Stack.md)）、**二分查找**（有序/旋转数组与答案空间二分，见 [Core Skills 18 · Binary Search](#CoreSkills18%20Binary%20Search.md)）以及**区间与贪心 / DP**（Kadane、合并区间，见 [Core Skills 10](#CoreSkills10%20Greedy%20Algorithms.md) / [Core Skills 11](#CoreSkills11%20Interval%20Problems.md)）。本章聚焦数组底层实现与上述三大原生核心题型。

```array-patterns-demo
```

---

## 0. Array 的基本实现：动态数组 (Dynamic Array)

静态数组长度在分配时固定；动态数组（C++ `std::vector`、Python `list`、Java `ArrayList`）在底层连续缓冲区之上维护两个独立状态：

- `size`（逻辑长度）：当前有效元素个数，合法访问区间严格为 $[0, \text{size} - 1]$。
- `capacity`（物理容量）：底层已分配槽位总数，满足 $\text{capacity} \ge \text{size}$。

### 扩容机制与摊还 $O(1)$ 推导

当 `pushback(val)` 遇到 `size == capacity` 时，申请一块长度为 $\max(1, 2 \times \text{capacity})$ 的新连续内存，复制全部旧元素并释放旧缓冲区。

假设从容量 $1$ 开始连续执行 $n$ 次 `pushback`（取 $n = 2^k$），全部扩容产生的总复制次数为等比数列求和：

$$
1 + 2 + 4 + \dots + 2^{k-1} = 2^k - 1 = n - 1
$$

加上每次写入新元素本身的 $n$ 次写操作，总写操作数为 $2n - 1$，因此单次 `pushback` 的均摊代价为：

$$
\frac{2n - 1}{n} < 2 = O(1)
$$

| 操作 | 最坏时间复杂度 | 均摊时间复杂度 | 实现要点 |
| :--- | :--- | :--- | :--- |
| `get(i)` / `set(i, val)` | $O(1)$ | $O(1)$ | 必须检查 `0 <= i < size`，不能用 `capacity` 判定越界 |
| `pushback(val)` | $O(n)$（触发扩容时） | $O(1)$ | 满容时倍增扩容；初始容量为 `0` 时必须先提升至 `1` |
| `popback()` | $O(1)$ | $O(1)$ | Lazy 删除：仅 `size -= 1`，不清空旧槽位，下次写入直接覆盖 |
| 中间插入 / 删除 | $O(n)$ | $O(n)$ | 需要线性搬移右侧元素以维持内存连续性 |

### 标准实现模板

<details class="solution" open>
<summary>DynamicArray Python 实现</summary>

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

## 1. 前缀和与差分数组 (Prefix Sum & Difference Array)

### 题目结构与识别信号

前缀和与差分是互逆的一对离散算子（积分 $\leftrightarrow$ 微分），专门处理**连续子数组聚合查询**与**批量区间增减**：

- **前缀和 (Prefix Sum)**：数组静态不变（或单向流式追加），需要频繁求任意闭区间 $[l, r]$ 的和、异或值，或统计满足某区间和条件的子数组个数。
- **前后缀分解 (Prefix / Suffix Decomposition)**：需要计算“除了位置 $i$ 本身以外所有元素的聚合值”（如无除法乘积、左右最值约束）。
- **差分数组 (Difference Array)**：先对数组执行大量区间增量操作 `add(l, r, delta)`，全部修改完成后再还原最终数组或求区间最值（航班预订、拼车容量、日程冲突）。

设原数组为 $A[0 \dots n-1]$：

1. **一维前缀和**定义长度为 $n + 1$ 的数组 $P$（$P[0] = 0$）：

$$
P[i + 1] = P[i] + A[i], \qquad \sum_{k=l}^{r} A[k] = P[r + 1] - P[l]
$$

2. **二维前缀和**定义 $(m + 1) \times (n + 1)$ 矩阵 $S$，子矩阵 $(r_1, c_1) \to (r_2, c_2)$ 之和满足容斥原理：

$$
S[r + 1][c + 1] = S[r][c + 1] + S[r + 1][c] - S[r][c] + M[r][c]
$$

$$
\text{Sum}(r_1, c_1, r_2, c_2) = S[r_2 + 1][c_2 + 1] - S[r_1][c_2 + 1] - S[r_2 + 1][c_1] + S[r_1][c_1]
$$

3. **差分数组** $D$ 满足 $D[0] = A[0],\, D[i] = A[i] - A[i - 1]$。对闭区间 $[l, r]$ 整体加上 $\delta$，仅影响两个端点：

$$
D[l] \mathrel{+}= \delta, \qquad D[r + 1] \mathrel{-}= \delta \quad (r + 1 < n)
$$

对 $D$ 做一次前缀和扫描即可在 $O(n)$ 还原修改后的完整数组。

### 通用代码模板

#### 模板 1A：前缀和 + 哈希表（含负数的子数组和计数，LC 560 / LC 525 / LC 974）

当数组含负数时，滑动窗口失去单调性无法使用；此时将闭区间条件 $P[j] - P[i] = k$ 改写为查表条件 $P[i] = P[j] - k$，单趟 $O(n)$ 求解：

```python
from collections import defaultdict
from typing import List

def count_subarrays_with_sum(nums: List[int], k: int) -> int:
    # 关键初始化：空前缀和 0 已出现 1 次，用于覆盖从下标 0 开始的合法子数组
    prefix_freq = defaultdict(int)
    prefix_freq[0] = 1

    prefix = 0
    ans = 0
    for x in nums:
        prefix += x
        # 先查历史前缀 (prefix - k)，再写入当前 prefix，避免 k == 0 时自己匹配自己
        ans += prefix_freq[prefix - k]
        prefix_freq[prefix] += 1
    return ans
```

#### 模板 1B：差分数组（离线批量区间修改，LC 370 / LC 1094 / LC 1109）

```python
from typing import List, Tuple

def apply_range_updates(n: int, updates: List[Tuple[int, int, int]]) -> List[int]:
    # 多开 1 位哨兵，省去对 r + 1 < n 的分支判断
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

#### 模板 1C：二维前缀和（矩阵区域查询，LC 304）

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

### 代表题精讲：Product of Array Except Self (LC 238)

要求在 $O(n)$ 时间、**不使用除法**的前提下计算 `output[i]` 为除 `nums[i]` 外其余元素乘积。直接将目标拆成严格不包含 `i` 本身的左前缀积与右后缀积：

$$
\text{output}[i] = \left(\prod_{k=0}^{i-1} \text{nums}[k]\right) \cdot \left(\prod_{k=i+1}^{n-1} \text{nums}[k]\right)
$$

易错点在于**先写结果，再累乘当前值**：这样 `output[i]` 写入的才是严格位于 `i` 左侧的乘积，并且不依赖除法、天然兼容数组含 `0` 的情况。

<details class="solution">
<summary>展开 O(1) 额外空间解法</summary>

```python
from typing import List

class Solution:
    def productExceptSelf(self, nums: List[int]) -> List[int]:
        n = len(nums)
        output = [1] * n

        # 第一次扫描：output[i] 存入 i 左侧所有元素的乘积
        prefix = 1
        for i in range(n):
            output[i] = prefix
            prefix *= nums[i]

        # 第二次扫描：用标量 suffix 动态维护 i 右侧乘积并直接乘入 output[i]
        suffix = 1
        for i in range(n - 1, -1, -1):
            output[i] *= suffix
            suffix *= nums[i]

        return output
```

复杂度：时间 $O(n)$，除返回数组外额外空间 $O(1)$。

</details>

---

## 2. 迭代器与数据流设计 (Iterator & Array Design)

### 题目结构与识别信号

这类题目要求设计一个有状态的数据结构类（通常包含初始化与 2～4 个成员方法），在时间复杂度或内存占用上满足严格约束，常见三种子结构：

1. **惰性推进迭代器 (Lazy Iterator)**：面对嵌套数组、二维不规则数组或交错数组流（LC 251、LC 341、LC 281），**禁止在 `__init__` 中一次性拷贝展平整个输入**（否则空间退化为 $O(N)$ 且破坏流式语义）。核心在于维护私有辅助方法 `_advance()`，建立单一不变量：**每次调用 `hasNext()` 返回 `True` 时，内部游标（或栈顶）已经精确指向下一个合法元素**。
2. **数组 + 哈希表联合索引 (Hybrid Array + HashMap)**：需要在同一结构上同时支持 $O(1)$ 按值查找/删除与 $O(1)$ 均匀随机采样（LC 380、LC 381）。单靠哈希表无法按整数下标均匀抽样，单靠数组删除中间元素需 $O(n)$ 搬移；合并两者后通过**尾部交换删除（Swap-with-Last）**实现全操作 $O(1)$。
3. **预读缓冲与连续内存仿真 (Lookahead / Contiguous Buffer)**：支持 `peek()` 的流式包装器（LC 284），或基于定长数组的环形队列 / 字节对齐内存分配器。

### 通用代码模板

#### 模板 2A：惰性推进 2D 迭代器（核心 `_advance()` 不变量，LC 251）

```python
from typing import List

class Vector2D:
    def __init__(self, vec: List[List[int]]):
        self.vec = vec
        self.r = 0
        self.c = 0

    def _advance(self) -> None:
        # 唯一不变量：退出 while 后，要么耗尽，要么 (r, c) 严格指向有效元素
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

> **推广到任意深度嵌套列表（LC 341 Flatten Nested List Iterator）**：将 `(r, c)` 替换为显式栈 `stack`（逆序压入当前层元素），在 `_advance()` 中执行 `while stack and not stack[-1].isInteger(): stack.extend(reversed(stack.pop().getList()))`。同样的不变量完全成立，且每元素至多入栈、出栈各一次，均摊 $O(1)$。

#### 模板 2B：预读单槽缓冲迭代器（LC 284 Peeking Iterator）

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

#### 模板 2C：数组 + 哈希表尾部交换删除（LC 380 RandomizedSet）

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

        # 关键顺序：先用尾元素覆写并更新哈希表，再 pop 并删键
        # 当 val == last_val（删除的正是尾元素）时依然完全正确
        self.vals[idx] = last_val
        self.val_to_idx[last_val] = idx
        self.vals.pop()
        del self.val_to_idx[val]
        return True

    def getRandom(self) -> int:
        return random.choice(self.vals)
```

### 扩展实践：8 字节对齐连续内存分配器仿真

在底层系统设计中，定长数组常用于模拟带对齐约束的连续内存池（起始下标必须为 8 的倍数）：

<details class="solution">
<summary>展开 MemoryAllocator 实现</summary>

```python
class MemoryAllocator:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.memory = [0] * capacity  # 0 表示空闲，非 0 为 alloc_id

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

## 3. 矩阵变换与网格模拟 (Matrix & 2D Grid Simulation)

### 题目结构与识别信号

二维矩阵本质上是行主序排列的数组集合。不涉及图搜索（BFS/DFS）与网格 DP 的原生矩阵题，核心都围绕**坐标映射与边界不变量**展开，主要分为四种结构：

| 子结构 | 核心不变量 / 坐标规律 | 代表题 |
| :--- | :--- | :--- |
| **四边界收缩模拟** | 维护闭区间 `top <= bottom` 与 `left <= right`，每扫完一条边立即收缩对应边界；第 3、4 边加守卫防单行/单列重复 | LC 54 Spiral Matrix, LC 59 Spiral Matrix II |
| **代数对合旋转** | 顺时针 $90^\circ$：$(r, c) \to (c, n-1-r)$，等价于「主对角线转置 + 每行水平翻转」；逆时针 $90^\circ$ 等价于「转置 + 每列上下翻转」 | LC 48 Rotate Image |
| **对角线分组** | 同一副对角线（左下 $\leftrightarrow$ 右上）满足 $r + c = \text{const}$；同一主对角线（左上 $\leftrightarrow$ 右下）满足 $r - c = \text{const}$ | LC 498 Diagonal Traverse, LC 1329 Sort Matrix Diagonally |
| **原地状态标记 / 位打包** | 借用第 0 行与第 0 列存行列标记，或用高位 bit 存下一帧状态 `(next_state << 1) \| curr_state`，避免 $O(mn)$ 副本 | LC 73 Set Matrix Zeroes, LC 289 Game of Life |

### 通用代码模板

#### 模板 3A：四边界收缩螺旋遍历（LC 54 Spiral Matrix）

```python
from typing import List

def spiral_order(matrix: List[List[int]]) -> List[int]:
    if not matrix or not matrix[0]:
        return []
    top, bottom = 0, len(matrix) - 1
    left, right = 0, len(matrix[0]) - 1
    res = []

    while top <= bottom and left <= right:
        # 1. 上边：左 -> 右
        for c in range(left, right + 1):
            res.append(matrix[top][c])
        top += 1

        # 2. 右边：上 -> 下
        for r in range(top, bottom + 1):
            res.append(matrix[r][right])
        right -= 1

        # 3. 下边：右 -> 左（防止仅剩单行时重复扫描）
        if top <= bottom:
            for c in range(right, left - 1, -1):
                res.append(matrix[bottom][c])
            bottom -= 1

        # 4. 左边：下 -> 上（防止仅剩单列时重复扫描）
        if left <= right:
            for r in range(bottom, top - 1, -1):
                res.append(matrix[r][left])
            left += 1

    return res
```

#### 模板 3B：原地顺时针旋转 90°（LC 48 Rotate Image）

```python
from typing import List

def rotate_clockwise_90(matrix: List[List[int]]) -> None:
    n = len(matrix)
    # 1. 主对角线转置：内层必须从 r + 1 开始，保证每对元素只交换一次
    for r in range(n):
        for c in range(r + 1, n):
            matrix[r][c], matrix[c][r] = matrix[c][r], matrix[r][c]

    # 2. 每行水平翻转
    for row in matrix:
        row.reverse()
```

#### 模板 3C：原地状态编码（首行首列标记法 LC 73 & 位打包双状态 LC 289）

在需要“同步更新全矩阵且额外空间 $O(1)$”的题目中，核心矛盾是**新写入的状态不能污染尚未读取的旧状态**：

- **二值扩散标记（LC 73 Set Matrix Zeroes）**：先用两个布尔变量记录第 0 行、第 0 列原本是否含 `0`，随后把第 0 行和第 0 列复用为标记数组；回填时先处理子矩阵 `[1..m-1][1..n-1]`，最后再按两个布尔变量清理第 0 行与第 0 列。
- **细胞自动机同步演化（LC 289 Game of Life）**：每格当前状态只占最低位 `bit 0`（`cell & 1`），把下一帧状态写入 `bit 1`（`cell |= next_state << 1`），全图扫描完毕后统一右移 `cell >>= 1`。

<details class="solution">
<summary>展开 LC 73 与 LC 289 原地模板代码</summary>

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
                        live_neighbors += board[nr][nc] & 1  # 只读 bit 0（旧状态）

            alive = board[r][c] & 1
            if (alive and live_neighbors in (2, 3)) or (not alive and live_neighbors == 3):
                board[r][c] |= 2  # 将下一状态 1 写入 bit 1

    for r in range(m):
        for c in range(n):
            board[r][c] >>= 1  # 统一切换到下一帧状态
```

</details>

---

## 4. 数组题型速查与范式边界对照

面对一道以数组或矩阵为输入的算法题，可按如下信号快速路由到对应模板或组合范式：

| 题目信号 | 归属题型 | 核心不变量 / 首选模板 |
| :--- | :--- | :--- |
| 频繁区间和 / 子矩阵和 / 含负数子数组计数 | **核心 1 · 前缀和** | `P[r+1] - P[l]` 或 `prefix_freq[prefix - k]` |
| 批量区间增减后一次性还原最终数组 | **核心 1 · 差分数组** | `diff[l] += d; diff[r+1] -= d` + 前缀和扫回 |
| 除自身以外的乘积 / 左右前缀极值 | **核心 1 · 前后缀分解** | 先写结果再累乘，双向扫描 $O(1)$ 空间 |
| 嵌套/2D 懒加载流、预读、`O(1)` 随机增删 | **核心 2 · 迭代器与数组设计** | `_advance()` 单一不变量；数组 + 哈希表尾部交换删除 |
| 螺旋遍历、原地旋转、对角线、同步网格更新 | **核心 3 · 矩阵变换与模拟** | 四边界收缩、转置+翻转、`r ± c`、位打包 `bit 1` |
| 非负数组连续子区间最值 / 字符频次约束 | 组合范式 · 滑动窗口 | 单调双指针维护 `[left, right]`（见 Core Skills 16） |
| 左右首个更大 / 更小元素、直方图面积 | 组合范式 · 单调栈 | 栈内元素严格单调（见 Core Skills 17） |
| 有序数组 / 局部有序 / 最小化最大值 | 组合范式 · 二分查找 | 单调判定函数收缩区间（见 Core Skills 18） |
| 原地去重、多指针逼近、荷兰国旗三路划分 | 组合范式 · 双指针 | 快慢指针或对撞指针（见 Core Skills 15） |
