import { useEffect, useState } from 'react';
import './ArrayPatternsVisual.css';

const DYNAMIC_STEPS = [
  {
    op: 'init(capacity=2)',
    capacity: 2,
    size: 0,
    values: [null, null],
    copiedCount: 0,
    pushedIdx: -1,
    staleIdx: -1,
    resized: false,
    opCost: 1,
    costs: [1],
    code: 'self.capacity = 2\nself.data = [0] * 2\nself.size = 0',
    zh: '初始化连续缓冲区 capacity = 2，逻辑长度 size = 0。所有槽位均为空闲预留空间。',
    en: 'Allocate contiguous buffer with capacity = 2 and logical size = 0. All slots are reserved.',
  },
  {
    op: 'pushback(10)',
    capacity: 2,
    size: 1,
    values: [10, null],
    copiedCount: 0,
    pushedIdx: 0,
    staleIdx: -1,
    resized: false,
    opCost: 1,
    costs: [1, 1],
    code: 'data[size] = 10   # O(1)\nsize += 1         # size = 1',
    zh: 'size < capacity，直接在下标 0 原地写入 10，代价仅 1 次写入（O(1)）。',
    en: 'size < capacity: write 10 directly at index 0 in O(1) time (1 write).',
  },
  {
    op: 'pushback(20)',
    capacity: 2,
    size: 2,
    values: [10, 20],
    copiedCount: 0,
    pushedIdx: 1,
    staleIdx: -1,
    resized: false,
    opCost: 1,
    costs: [1, 1, 1],
    code: 'data[size] = 20   # O(1)\nsize += 1         # size == capacity (2)',
    zh: '写入 20 后 size == capacity == 2，缓冲区已满；下一次 pushback 将触发倍增扩容。',
    en: 'After writing 20, size == capacity == 2 (buffer full); the next push triggers 2x resize.',
  },
  {
    op: 'pushback(30) → 2× resize',
    capacity: 4,
    size: 3,
    values: [10, 20, 30, null],
    copiedCount: 2,
    pushedIdx: 2,
    staleIdx: -1,
    resized: true,
    opCost: 3,
    costs: [1, 1, 1, 3],
    code: 'new_data = [0] * (capacity * 2)  # cap=4\nfor i in range(2): new_data[i] = data[i]\ndata[2] = 30; size = 3',
    zh: '触发倍增扩容 (2 → 4)：复制旧元素 [10, 20]（2 次复制）并写入 30，单次代价 3。',
    en: '2x resize (2 → 4): copy old elements [10, 20] (2 copies) then write 30. Total ops = 3.',
  },
  {
    op: 'pushback(40)',
    capacity: 4,
    size: 4,
    values: [10, 20, 30, 40],
    copiedCount: 0,
    pushedIdx: 3,
    staleIdx: -1,
    resized: false,
    opCost: 1,
    costs: [1, 1, 1, 3, 1],
    code: 'data[size] = 40   # O(1)\nsize += 1         # size == capacity (4)',
    zh: '复用扩容预留槽位直接写入 40，代价仅 1；此时再次写满 capacity = 4。',
    en: 'Reuse reserved slot at index 3 for 40 in O(1); capacity = 4 is now full again.',
  },
  {
    op: 'pushback(50) → 2× resize',
    capacity: 8,
    size: 5,
    values: [10, 20, 30, 40, 50, null, null, null],
    copiedCount: 4,
    pushedIdx: 4,
    staleIdx: -1,
    resized: true,
    opCost: 5,
    costs: [1, 1, 1, 3, 1, 5],
    code: 'new_data = [0] * 8\nfor i in range(4): new_data[i] = data[i]\ndata[4] = 50; size = 5',
    zh: '再次倍增扩容 (4 → 8)：复制 4 个旧元素后写入 50。累计复制 2 + 4 < 2n，均摊仍为 O(1)。',
    en: 'Double again (4 → 8): copy 4 elements then write 50. Total copies 2 + 4 < 2n → amortized O(1).',
  },
  {
    op: 'popback() → 50 (lazy)',
    capacity: 8,
    size: 4,
    values: [10, 20, 30, 40, 50, null, null, null],
    copiedCount: 0,
    pushedIdx: -1,
    staleIdx: 4,
    resized: false,
    opCost: 1,
    costs: [1, 1, 1, 3, 1, 5, 1],
    code: 'size -= 1              # size = 4\nreturn data[size]      # lazy: slot 4 overwritten later',
    zh: 'Lazy popback：仅把逻辑长度 size 减 1 返回 50，不清空底层槽位 4，下次 pushback 直接覆盖。',
    en: 'Lazy popback: decrement size to 4 and return 50 without clearing slot 4; future push overwrites it.',
  },
];

const PREFIX_DIFF_BASE = [2, 1, 3, 4, 2, 5];

const PREFIX_DIFF_STEPS = [
  {
    labelZh: '初始状态',
    labelEn: 'Initial State',
    diff: [0, 0, 0, 0, 0, 0],
    pins: {},
    delta: null,
    updated: PREFIX_DIFF_BASE,
    prefix: null,
    query: null,
    formula: 'diff = [0] * n   # 离散导数，记录相邻差值变化',
    code: 'n = len(nums)\ndiff = [0] * (n + 1)',
    zh: '原数组 nums = [2, 1, 3, 4, 2, 5]，差分数组 diff 初始化全为 0，用于 O(1) 接收批量区间增减。',
    en: 'Base array nums = [2, 1, 3, 4, 2, 5]. Initialize diff = [0] * (n + 1) to record O(1) range updates.',
  },
  {
    labelZh: '区间加 [1, 3] +3',
    labelEn: 'Add [1, 3] by +3',
    diff: [0, 3, 0, 0, -3, 0],
    pins: { 1: 'pos', 4: 'neg' },
    delta: null,
    updated: PREFIX_DIFF_BASE,
    prefix: null,
    query: null,
    formula: 'range_add(L=1, R=3, +3)  ⇒  diff[1] += 3,  diff[4] -= 3   (O(1))',
    code: 'diff[1] += 3   # 起点 +3\ndiff[3 + 1] -= 3  # 终点后一位抵消 -3',
    zh: '区间 [1, 3] 全部 +3，无需循环修改 3 个元素：只在起点 diff[1] 打 +3 标记，在终点后一位 diff[4] 打 -3 抵消。',
    en: 'To add +3 across [1, 3], touch only two pins in O(1): diff[1] += 3 and diff[4] -= 3 to cancel at index 4.',
  },
  {
    labelZh: '区间减 [2, 5] -2',
    labelEn: 'Add [2, 5] by -2',
    diff: [0, 3, -2, 0, -3, 0],
    pins: { 2: 'neg' },
    delta: null,
    updated: PREFIX_DIFF_BASE,
    prefix: null,
    query: null,
    formula: 'range_add(L=2, R=5, -2)  ⇒  diff[2] -= 2   (R+1=6 越界跳过, O(1))',
    code: 'diff[2] -= 2\nif 5 + 1 < n: diff[6] += 2  # skipped',
    zh: '叠加第二笔区间更新 [2, 5] 全部 -2：只需 diff[2] -= 2；因 R+1 = 6 已到末尾，无需抵消标记。',
    en: 'Layer a second update [2, 5] -= 2: simply set diff[2] -= 2; R+1 = 6 is past the end so no cancel pin is needed.',
  },
  {
    labelZh: '前缀和还原数组',
    labelEn: 'Prefix Sweep Materializes',
    diff: [0, 3, -2, 0, -3, 0],
    pins: {},
    delta: [0, 3, 1, 1, -2, -2],
    updated: [2, 4, 4, 5, 0, 3],
    prefix: null,
    query: null,
    formula: 'delta[i] = sum(diff[0..i]) = [0, +3, +1, +1, -2, -2]  ⇒  nums\' = [2, 4, 4, 5, 0, 3]',
    code: 'acc = 0\nfor i in range(n):\n    acc += diff[i]\n    nums[i] += acc',
    zh: '所有区间修改完毕后，做一次 O(n) 前缀和扫描，差分标记自动展开为每个位置的净增量，还原出新数组 nums\'。',
    en: 'After all batch updates, one O(n) prefix sweep expands diff pins into exact per-index deltas, giving nums\'.',
  },
  {
    labelZh: '构建前缀和 P',
    labelEn: 'Build Prefix Sum P',
    diff: [0, 3, -2, 0, -3, 0],
    pins: {},
    delta: [0, 3, 1, 1, -2, -2],
    updated: [2, 4, 4, 5, 0, 3],
    prefix: [0, 2, 6, 10, 15, 15, 18],
    query: null,
    formula: 'P[0] = 0,  P[i + 1] = P[i] + nums\'[i]   (长度 n + 1 消除边界特判)',
    code: 'P = [0] * (n + 1)\nfor i, x in enumerate(nums):\n    P[i + 1] = P[i] + x',
    zh: '在最终数组上构建长度 n + 1 的前缀和 P，其中 P[k] 表示前 k 个元素之和，P[0] = 0 统一左边界为 0 的情况。',
    en: 'Build length-(n + 1) prefix sum P with sentinel P[0] = 0 so left boundary L = 0 needs zero special cases.',
  },
  {
    labelZh: 'O(1) 区间查询 [1, 4]',
    labelEn: 'O(1) Range Query [1, 4]',
    diff: [0, 3, -2, 0, -3, 0],
    pins: {},
    delta: [0, 3, 1, 1, -2, -2],
    updated: [2, 4, 4, 5, 0, 3],
    prefix: [0, 2, 6, 10, 15, 15, 18],
    query: { l: 1, r: 4, ans: 13 },
    formula: 'sum(1..4) = P[5] - P[1] = 15 - 2 = 13   (= 4 + 4 + 5 + 0,  O(1))',
    code: 'def range_sum(l, r):\n    return P[r + 1] - P[l]  # P[5] - P[1] = 13',
    zh: '任意闭区间 [1, 4] 求和只需一次减法 P[5] - P[1] = 15 - 2 = 13，与逐项相加 4+4+5+0 完全一致。',
    en: 'Any closed-range query [1, 4] answers in O(1) via P[5] - P[1] = 15 - 2 = 13 (= 4 + 4 + 5 + 0).',
  },
];

const VECTOR2D_DATA = [[1, 2], [], [3], [], [4, 5]];

const ITERATOR_2D_STEPS = [
  {
    row: 0,
    col: 0,
    skippedRow: -1,
    emitted: [],
    action: 'init → (r=0, c=0)',
    code: 'self.r, self.c = 0, 0\nself._advance()  # points to 1',
    zh: '初始化指针 (r=0, c=0)，不拷贝展平整个二维数组（空间 O(1)），直接停在首个有效元素 1。',
    en: 'Initialize (r=0, c=0) with O(1) extra space (no eager flattening); cursor sits on first valid element 1.',
  },
  {
    row: 0,
    col: 1,
    skippedRow: -1,
    emitted: [1],
    action: 'next() → 1',
    code: 'val = vec[0][0]  # 1\nself.c += 1      # (0, 1)',
    zh: 'next() 返回 1，并将列指针推进到 (0, 1)。',
    en: 'next() yields 1 and advances column cursor to (0, 1).',
  },
  {
    row: 1,
    col: 0,
    skippedRow: 1,
    emitted: [1, 2],
    action: 'next() → 2, _advance() 跳过空行 row 1',
    code: 'while r < len(vec) and c == len(vec[r]):\n    r += 1; c = 0   # skips empty row 1!',
    zh: '返回 2 后到达行尾，惰性 _advance() 检测到 row 1 为空数组 []，自动 while 循环跨过！',
    en: 'After yielding 2, cursor hits end of row 0; lazy _advance() detects empty row 1 [] and skips past it.',
  },
  {
    row: 2,
    col: 0,
    skippedRow: -1,
    emitted: [1, 2],
    action: 'hasNext() → True (停在 row 2: 3)',
    code: 'def hasNext(self):\n    self._advance()\n    return self.r < len(self.vec)',
    zh: '_advance() 保证每次调用 hasNext() 或 next() 前，指针一定停在合法元素 (2, 0) = 3 上。',
    en: '_advance() maintains the core invariant: before returning, cursor always rests on a valid element (2, 0) = 3.',
  },
  {
    row: 3,
    col: 0,
    skippedRow: 3,
    emitted: [1, 2, 3],
    action: 'next() → 3, _advance() 跳过空行 row 3',
    code: 'while r < len(vec) and c == len(vec[r]):\n    r += 1; c = 0   # skips empty row 3!',
    zh: '输出 3 后再次触发 _advance()，跳过空行 row 3，无缝落到 row 4 开头。',
    en: 'Yield 3; _advance() again skips empty row 3 and lands at the start of row 4.',
  },
  {
    row: 4,
    col: 1,
    skippedRow: -1,
    emitted: [1, 2, 3, 4],
    action: 'next() → 4, 推进至 (4, 1)',
    code: 'val = vec[4][0]  # 4\nself.c += 1      # (4, 1)',
    zh: '输出 4，指针前进到最后一个元素 (4, 1) = 5。',
    en: 'Yield 4 and advance to final element (4, 1) = 5.',
  },
  {
    row: 5,
    col: 0,
    skippedRow: -1,
    emitted: [1, 2, 3, 4, 5],
    action: 'next() → 5, hasNext() → False',
    code: 'self.r == len(self.vec)  # False',
    zh: '输出 5 后 r == len(vec)，所有元素惰性消费完毕，hasNext() 返回 False。',
    en: 'After yielding 5, r == len(vec); stream exhausted and hasNext() returns False.',
  },
];

const RSET_STEPS = [
  {
    action: '初始状态 (Initial)',
    vals: [10, 20, 30, 40],
    map: [
      { k: 10, v: 0, state: '' },
      { k: 20, v: 1, state: '' },
      { k: 30, v: 2, state: '' },
      { k: 40, v: 3, state: '' },
    ],
    slotStates: ['', '', '', ''],
    code: 'vals = [10, 20, 30, 40]\nval_to_idx = {10:0, 20:1, 30:2, 40:3}',
    zh: '数组存值支持 O(1) 随机采样，哈希表存 val → idx 支持 O(1) 定位。目标：O(1) 删除 20。',
    en: 'Array supports O(1) uniform sampling; map stores val → idx for O(1) lookup. Goal: remove(20) in O(1).',
  },
  {
    action: 'remove(20): 定位待删项与末尾项',
    vals: [10, 20, 30, 40],
    map: [
      { k: 10, v: 0, state: '' },
      { k: 20, v: 1, state: 'removing' },
      { k: 30, v: 2, state: '' },
      { k: 40, v: 3, state: 'updated' },
    ],
    slotStates: ['', 'target', '', 'tail'],
    code: 'idx = val_to_idx[20]   # idx = 1\nlast_val = vals[-1]    # last_val = 40',
    zh: '查哈希表 O(1) 找到 20 在下标 1；若直接删除会引发 O(n) 左移，于是取末尾元素 40 准备顶替。',
    en: 'O(1) map lookup finds 20 at idx 1. Direct deletion would shift elements in O(n), so grab tail element 40.',
  },
  {
    action: '尾部元素 40 覆写下标 1 并同步哈希表',
    vals: [10, 40, 30, 40],
    map: [
      { k: 10, v: 0, state: '' },
      { k: 20, v: 1, state: 'removing' },
      { k: 30, v: 2, state: '' },
      { k: 40, v: 1, state: 'updated' },
    ],
    slotStates: ['', 'swapped', '', 'tail'],
    code: 'vals[1] = 40           # 覆盖待删槽位\nval_to_idx[40] = 1     # 必须先更新再删键!',
    zh: '用末尾元素 40 覆写 vals[1]，并把 val_to_idx[40] 更新为 1（先更新后删键，天然兼容删的就是末尾元素）。',
    en: 'Overwrite vals[1] with 40 and update val_to_idx[40] = 1 (update before delete handles removing the tail itself).',
  },
  {
    action: 'pop() 弹出末尾 & 删除键 20',
    vals: [10, 40, 30],
    map: [
      { k: 10, v: 0, state: '' },
      { k: 30, v: 2, state: '' },
      { k: 40, v: 1, state: 'updated' },
    ],
    slotStates: ['', 'swapped', ''],
    code: 'vals.pop()             # O(1) 尾部弹出\ndel val_to_idx[20]     # O(1) 清理哈希表',
    zh: '弹出冗余末尾槽位并删除键 20，数组保持紧凑无空洞，全程严格 O(1)。',
    en: 'Pop redundant tail slot and delete key 20. Array stays contiguous with zero holes in strict O(1).',
  },
  {
    action: 'getRandom() → 等概率抽样',
    vals: [10, 40, 30],
    map: [
      { k: 10, v: 0, state: '' },
      { k: 30, v: 2, state: '' },
      { k: 40, v: 1, state: '' },
    ],
    slotStates: ['', '', 'sampled'],
    code: 'return random.choice(self.vals)  # O(1)',
    zh: '数组无空洞，直接在 [0, len(vals) - 1] 等概率随机取下标即可 O(1) 完成均匀采样。',
    en: 'Because vals has no gaps, uniform random index selection over [0, len - 1] runs in O(1).',
  },
];

const SPIRAL_MATRIX = [
  [1, 2, 3, 4],
  [5, 6, 7, 8],
  [9, 10, 11, 12],
  [13, 14, 15, 16],
];

const SPIRAL_STEPS = [
  {
    top: 0, bottom: 3, left: 0, right: 3, dir: '→', activeBound: 'top',
    currentCells: [[0, 0], [0, 1], [0, 2], [0, 3]],
    visited: [[0, 0], [0, 1], [0, 2], [0, 3]],
    trail: [1, 2, 3, 4],
    code: 'for c in range(left, right + 1):\n    res.append(mat[top][c])\ntop += 1   # top: 0 → 1',
    zh: '第 1 边（右行 →）：沿顶边 top=0 扫过 1→2→3→4，随后收缩上边界 top += 1。',
    en: 'Edge 1 (→): sweep top row (top=0) across 1→2→3→4, then shrink top += 1.',
  },
  {
    top: 1, bottom: 3, left: 0, right: 3, dir: '↓', activeBound: 'right',
    currentCells: [[1, 3], [2, 3], [3, 3]],
    visited: [[0, 0], [0, 1], [0, 2], [0, 3], [1, 3], [2, 3], [3, 3]],
    trail: [1, 2, 3, 4, 8, 12, 16],
    code: 'for r in range(top, bottom + 1):\n    res.append(mat[r][right])\nright -= 1 # right: 3 → 2',
    zh: '第 2 边（下行 ↓）：沿右边 right=3 扫过 8→12→16，随后收缩右边界 right -= 1。',
    en: 'Edge 2 (↓): sweep right column (right=3) across 8→12→16, then shrink right -= 1.',
  },
  {
    top: 1, bottom: 3, left: 0, right: 2, dir: '←', activeBound: 'bottom',
    currentCells: [[3, 2], [3, 1], [3, 0]],
    visited: [[0, 0], [0, 1], [0, 2], [0, 3], [1, 3], [2, 3], [3, 3], [3, 2], [3, 1], [3, 0]],
    trail: [1, 2, 3, 4, 8, 12, 16, 15, 14, 13],
    code: 'if top <= bottom:\n    for c in range(right, left - 1, -1): ...\n    bottom -= 1 # bottom: 3 → 2',
    zh: '第 3 边（左行 ←）：先检查 top <= bottom 防重复，沿底边扫过 15→14→13，收缩 bottom -= 1。',
    en: 'Edge 3 (←): guard top <= bottom, sweep bottom row 15→14→13, then shrink bottom -= 1.',
  },
  {
    top: 1, bottom: 2, left: 0, right: 2, dir: '↑', activeBound: 'left',
    currentCells: [[2, 0], [1, 0]],
    visited: [[0, 0], [0, 1], [0, 2], [0, 3], [1, 3], [2, 3], [3, 3], [3, 2], [3, 1], [3, 0], [2, 0], [1, 0]],
    trail: [1, 2, 3, 4, 8, 12, 16, 15, 14, 13, 9, 5],
    code: 'if left <= right:\n    for r in range(bottom, top - 1, -1): ...\n    left += 1   # left: 0 → 1',
    zh: '第 4 边（上行 ↑）：检查 left <= right，沿左边扫过 9→5，收缩 left += 1，外圈剥离完成！',
    en: 'Edge 4 (↑): guard left <= right, sweep left column 9→5, shrink left += 1. Outer layer peeled!',
  },
  {
    top: 1, bottom: 2, left: 1, right: 2, dir: '→ ↓', activeBound: 'top',
    currentCells: [[1, 1], [1, 2], [2, 2]],
    visited: [[0, 0], [0, 1], [0, 2], [0, 3], [1, 3], [2, 3], [3, 3], [3, 2], [3, 1], [3, 0], [2, 0], [1, 0], [1, 1], [1, 2], [2, 2]],
    trail: [1, 2, 3, 4, 8, 12, 16, 15, 14, 13, 9, 5, 6, 7, 11],
    code: '# 内圈: top=1, bottom=2, left=1, right=2\n# 扫过 6 → 7 (top=2), 11 (right=1)',
    zh: '进入内圈 [1..2] × [1..2]：复用完全相同的四边界模板，顺时针扫过 6 → 7 → 11。',
    en: 'Inner layer [1..2] × [1..2]: exact same 4-bound loop sweeps 6 → 7 → 11.',
  },
  {
    top: 2, bottom: 2, left: 1, right: 1, dir: '✓', activeBound: 'bottom',
    currentCells: [[2, 1]],
    visited: SPIRAL_MATRIX.flatMap((row, r) => row.map((_, c) => [r, c])),
    trail: [1, 2, 3, 4, 8, 12, 16, 15, 14, 13, 9, 5, 6, 7, 11, 10],
    code: '# 扫过 10 → bottom=1 < top=2\n# 循环终止，返回 16 个元素',
    zh: '扫过最后一个元素 10 后 bottom < top，循环自动终止，零越界、零 visited 额外空间！',
    en: 'After visiting 10, bottom < top terminates the loop with O(1) extra space and zero bounds bugs.',
  },
];

const ROTATE_STEPS = [
  {
    phase: 'original',
    titleZh: '阶段 0 · 原始矩阵 M[r][c]',
    titleEn: 'Phase 0 · Original Matrix M[r][c]',
    grid: [
      [1, 2, 3, 4],
      [5, 6, 7, 8],
      [9, 10, 11, 12],
      [13, 14, 15, 16],
    ],
    highlightDiag: false,
    code: '# 目标：原地顺时针旋转 90°\n# (r, c) → (c, n - 1 - r)',
    zh: '原地旋转 90° 的坐标映射是 (r, c) → (c, n - 1 - r)，可分解为两次纯原地对合变换。',
    en: 'In-place 90° clockwise rotation maps (r, c) → (c, n - 1 - r), factoring cleanly into two in-place involutions.',
  },
  {
    phase: 'transpose',
    titleZh: '阶段 1 · 主对角线转置 M[r][c] ↔ M[c][r]',
    titleEn: 'Phase 1 · Transpose M[r][c] ↔ M[c][r]',
    grid: [
      [1, 5, 9, 13],
      [2, 6, 10, 14],
      [3, 7, 11, 15],
      [4, 8, 12, 16],
    ],
    highlightDiag: true,
    code: 'for r in range(n):\n    for c in range(r + 1, n):  # 仅扫上三角\n        mat[r][c], mat[c][r] = mat[c][r], mat[r][c]',
    zh: '沿主对角线（紫色）对称交换，注意内层从 c = r + 1 开始，否则交换两次会还原！此时 (r, c) → (c, r)。',
    en: 'Swap across the main diagonal (purple). Loop c from r + 1 so each pair swaps once: (r, c) → (c, r).',
  },
  {
    phase: 'reverse',
    titleZh: '阶段 2 · 每行水平翻转 row.reverse()',
    titleEn: 'Phase 2 · Reverse Each Row',
    grid: [
      [13, 9, 5, 1],
      [14, 10, 6, 2],
      [15, 11, 7, 3],
      [16, 12, 8, 4],
    ],
    highlightDiag: false,
    code: 'for row in mat:\n    row.reverse()  # (c, r) → (c, n - 1 - r)',
    zh: '将每一行左右翻转，坐标由 (c, r) 变为 (c, n - 1 - r)，精确完成顺时针 90° 原地旋转（O(1) 额外空间）。',
    en: 'Reverse every row horizontally: (c, r) → (c, n - 1 - r), completing 90° clockwise rotation in O(1) extra space.',
  },
];

export default function ArrayPatternsVisual({ language = 'zh' }) {
  const isEnglish = language === 'en';
  const t = (zh, en) => (isEnglish ? en : zh);

  const [activeTab, setActiveTab] = useState('dynamic');
  const [iterMode, setIterMode] = useState('2d');
  const [matrixMode, setMatrixMode] = useState('spiral');
  const [step, setStep] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);

  const maxStep = (() => {
    if (activeTab === 'dynamic') return DYNAMIC_STEPS.length - 1;
    if (activeTab === 'prefix') return PREFIX_DIFF_STEPS.length - 1;
    if (activeTab === 'iterator') {
      return (iterMode === '2d' ? ITERATOR_2D_STEPS.length : RSET_STEPS.length) - 1;
    }
    return (matrixMode === 'spiral' ? SPIRAL_STEPS.length : ROTATE_STEPS.length) - 1;
  })();

  const safeStep = Math.min(step, maxStep);

  useEffect(() => {
    if (!isPlaying) {
      return undefined;
    }
    const timer = window.setInterval(() => {
      setStep((prev) => (prev >= maxStep ? 0 : prev + 1));
    }, 1550);
    return () => window.clearInterval(timer);
  }, [isPlaying, maxStep]);

  const switchTab = (nextTab) => {
    setActiveTab(nextTab);
    setStep(0);
    setIsPlaying(false);
  };

  const switchIterMode = (nextMode) => {
    setIterMode(nextMode);
    setStep(0);
    setIsPlaying(false);
  };

  const switchMatrixMode = (nextMode) => {
    setMatrixMode(nextMode);
    setStep(0);
    setIsPlaying(false);
  };

  const currentMeta = (() => {
    if (activeTab === 'dynamic') {
      const s = DYNAMIC_STEPS[safeStep];
      return {
        pill: `size=${s.size} · cap=${s.capacity} · amortized O(1)`,
        desc: isEnglish ? s.en : s.zh,
        code: s.code,
      };
    }
    if (activeTab === 'prefix') {
      const s = PREFIX_DIFF_STEPS[safeStep];
      return {
        pill: t('批量修改 O(1) · 区间查询 O(1)', 'Range Update O(1) · Query O(1)'),
        desc: isEnglish ? s.en : s.zh,
        code: s.code,
      };
    }
    if (activeTab === 'iterator') {
      if (iterMode === '2d') {
        const s = ITERATOR_2D_STEPS[safeStep];
        return {
          pill: t('惰性推进 · 额外空间 O(1)', 'Lazy Advance · O(1) Space'),
          desc: isEnglish ? s.en : s.zh,
          code: s.code,
        };
      }
      const s = RSET_STEPS[safeStep];
      return {
        pill: 'Insert / Remove / GetRandom: O(1)',
        desc: isEnglish ? s.en : s.zh,
        code: s.code,
      };
    }
    if (matrixMode === 'spiral') {
      const s = SPIRAL_STEPS[safeStep];
      return {
        pill: t('四边界收缩 · O(mn) / O(1)', '4-Bound Shrink · O(mn) / O(1)'),
        desc: isEnglish ? s.en : s.zh,
        code: s.code,
      };
    }
    const s = ROTATE_STEPS[safeStep];
    return {
      pill: t('转置 + 翻转 · O(n²) / O(1)', 'Transpose + Flip · O(n²) / O(1)'),
      desc: isEnglish ? s.en : s.zh,
      code: s.code,
    };
  })();

  const hasCell = (list, r, c) => list.some(([rr, cc]) => rr === r && cc === c);

  return (
    <section
      aria-label={t('数组核心题型动画实验室', 'Array Core Patterns Animation Studio')}
      className="array-lab"
    >
      <header className="array-lab-header">
        <div>
          <p className="array-lab-eyebrow">
            {t('ARRAY INTERACTIVE ANIMATION STUDIO', 'ARRAY INTERACTIVE ANIMATION STUDIO')}
          </p>
          <h3>
            {t(
              '数组底层实现与三大核心题型 · 动态演进可视化',
              'Dynamic Array & Three Core Array Patterns · Interactive Animation',
            )}
          </h3>
          <p className="array-lab-subtitle">
            {t(
              '切换下方模块并点击「播放动画」或单步推进，直观观察内存扩容、差分标记、惰性指针与矩阵坐标变换。',
              'Switch tabs and press Play or step manually to watch 2x resize waves, diff pins, lazy iterators, and matrix transforms.',
            )}
          </p>
        </div>
        <span className="array-lab-complexity-pill">{currentMeta.pill}</span>
      </header>

      <div
        aria-label={t('选择数组模块', 'Select array module')}
        className="array-lab-tabs"
        role="tablist"
      >
        <button
          aria-selected={activeTab === 'dynamic'}
          className={`array-lab-tab ${activeTab === 'dynamic' ? 'active' : ''}`}
          onClick={() => switchTab('dynamic')}
          role="tab"
          type="button"
        >
          <span className="array-lab-tab-tag">00 · Base</span>
          <strong>{t('动态数组扩容', 'Dynamic Array')}</strong>
        </button>
        <button
          aria-selected={activeTab === 'prefix'}
          className={`array-lab-tab ${activeTab === 'prefix' ? 'active' : ''}`}
          onClick={() => switchTab('prefix')}
          role="tab"
          type="button"
        >
          <span className="array-lab-tab-tag">01 · Range</span>
          <strong>{t('前缀和与差分', 'Prefix & Diff')}</strong>
        </button>
        <button
          aria-selected={activeTab === 'iterator'}
          className={`array-lab-tab ${activeTab === 'iterator' ? 'active' : ''}`}
          onClick={() => switchTab('iterator')}
          role="tab"
          type="button"
        >
          <span className="array-lab-tab-tag">02 · Design</span>
          <strong>{t('迭代器与数组设计', 'Iterator & Design')}</strong>
        </button>
        <button
          aria-selected={activeTab === 'matrix'}
          className={`array-lab-tab ${activeTab === 'matrix' ? 'active' : ''}`}
          onClick={() => switchTab('matrix')}
          role="tab"
          type="button"
        >
          <span className="array-lab-tab-tag">03 · Grid</span>
          <strong>{t('矩阵变换与模拟', 'Matrix Simulation')}</strong>
        </button>
      </div>

      <div className="array-lab-body">
        {/* Sub-mode switcher & live metrics */}
        <div className="array-lab-subbar">
          {activeTab === 'iterator' && (
            <div className="array-lab-subtabs" role="group" aria-label={t('设计子模式', 'Design sub-mode')}>
              <button
                className={`array-lab-subtab ${iterMode === '2d' ? 'active' : ''}`}
                onClick={() => switchIterMode('2d')}
                type="button"
              >
                {t('2D 惰性迭代器 (LC 251)', '2D Lazy Iterator (LC 251)')}
              </button>
              <button
                className={`array-lab-subtab ${iterMode === 'rset' ? 'active' : ''}`}
                onClick={() => switchIterMode('rset')}
                type="button"
              >
                {t('尾部交换 O(1) 删除 (LC 380)', 'Swap-with-Last O(1) (LC 380)')}
              </button>
            </div>
          )}

          {activeTab === 'matrix' && (
            <div className="array-lab-subtabs" role="group" aria-label={t('矩阵子模式', 'Matrix sub-mode')}>
              <button
                className={`array-lab-subtab ${matrixMode === 'spiral' ? 'active' : ''}`}
                onClick={() => switchMatrixMode('spiral')}
                type="button"
              >
                {t('螺旋边界收缩 (LC 54)', 'Spiral Boundary Shrink (LC 54)')}
              </button>
              <button
                className={`array-lab-subtab ${matrixMode === 'rotate' ? 'active' : ''}`}
                onClick={() => switchMatrixMode('rotate')}
                type="button"
              >
                {t('原地 90° 旋转 (LC 48)', 'In-Place 90° Rotate (LC 48)')}
              </button>
            </div>
          )}

          <div className="array-lab-metrics">
            {activeTab === 'dynamic' && (() => {
              const s = DYNAMIC_STEPS[safeStep];
              return (
                <>
                  <span className="array-lab-metric highlight">{s.op}</span>
                  <span className="array-lab-metric">size: {s.size}</span>
                  <span className={`array-lab-metric ${s.resized ? 'warn' : ''}`}>capacity: {s.capacity}</span>
                  <span className={`array-lab-metric ${s.opCost > 1 ? 'warn' : 'good'}`}>
                    {t('本次写入', 'Writes')}: {s.opCost}
                  </span>
                </>
              );
            })()}
            {activeTab === 'prefix' && (() => {
              const s = PREFIX_DIFF_STEPS[safeStep];
              return (
                <span className="array-lab-metric highlight">
                  {t(`步骤 ${safeStep + 1}: ${s.labelZh}`, `Step ${safeStep + 1}: ${s.labelEn}`)}
                </span>
              );
            })()}
            {activeTab === 'iterator' && iterMode === '2d' && (
              <span className="array-lab-metric highlight">{ITERATOR_2D_STEPS[safeStep].action}</span>
            )}
            {activeTab === 'iterator' && iterMode === 'rset' && (
              <span className="array-lab-metric highlight">{RSET_STEPS[safeStep].action}</span>
            )}
            {activeTab === 'matrix' && matrixMode === 'spiral' && (
              <span className="array-lab-metric highlight">
                {t('方向', 'Dir')}: {SPIRAL_STEPS[safeStep].dir}
              </span>
            )}
            {activeTab === 'matrix' && matrixMode === 'rotate' && (
              <span className="array-lab-metric highlight">
                {isEnglish ? ROTATE_STEPS[safeStep].titleEn : ROTATE_STEPS[safeStep].titleZh}
              </span>
            )}
          </div>
        </div>

        {/* Visual Stage */}
        <div className="array-lab-stage">
          {activeTab === 'dynamic' && (() => {
            const s = DYNAMIC_STEPS[safeStep];
            return (
              <>
                <div className="dyn-buffer-row">
                  <div className="dyn-row-label">
                    <span>{t('底层连续内存缓冲区 data[]', 'Contiguous Memory Buffer data[]')}</span>
                    {s.resized && (
                      <span className="dyn-resize-badge">
                        {t('⚡ 倍增扩容 & 搬移旧元素', '⚡ 2× Resize & Copy Wave')}
                      </span>
                    )}
                  </div>
                  <div className="dyn-slots">
                    {s.values.map((val, idx) => {
                      const isCopied = s.resized && idx < s.copiedCount;
                      const isPushed = idx === s.pushedIdx;
                      const isStale = idx === s.staleIdx;
                      const isFilled = idx < s.size;
                      const stateClass = isPushed
                        ? 'newly-pushed'
                        : isCopied
                          ? 'copied'
                          : isStale
                            ? 'stale'
                            : isFilled
                              ? 'filled'
                              : '';
                      return (
                        <div
                          className={`dyn-slot ${stateClass}`}
                          key={`${s.capacity}-${idx}-${safeStep}`}
                          style={isCopied ? { animationDelay: `${idx * 75}ms` } : undefined}
                        >
                          <span className="dyn-slot-idx">[{idx}]</span>
                          <span className="dyn-slot-val">{val === null ? '·' : val}</span>
                          {idx === s.size && s.size < s.capacity && (
                            <span className="dyn-slot-tag">size</span>
                          )}
                        </div>
                      );
                    })}
                  </div>
                </div>
                <div className="dyn-cost-strip" aria-label={t('每次操作真实代价柱状图', 'Per-operation write cost bars')}>
                  <span className="dyn-row-label">{t('单步代价', 'Op Cost')}:</span>
                  {s.costs.map((cost, idx) => (
                    <div className="dyn-cost-item" key={idx}>
                      <div
                        className={`dyn-cost-bar ${cost > 1 ? 'spike' : ''} ${idx === s.costs.length - 1 ? 'active' : ''}`}
                        style={{ height: `${Math.max(14, cost * 11)}px` }}
                      />
                      <span className="dyn-cost-label">#{idx + 1} ({cost})</span>
                    </div>
                  ))}
                </div>
              </>
            );
          })()}

          {activeTab === 'prefix' && (() => {
            const s = PREFIX_DIFF_STEPS[safeStep];
            return (
              <div className="pdiff-grid">
                <div className="pdiff-row">
                  <span className="pdiff-row-name">diff[0..5]</span>
                  <div className="pdiff-cells">
                    {s.diff.map((v, i) => {
                      const pin = s.pins[i];
                      return (
                        <div
                          className={`pdiff-cell ${pin === 'pos' ? 'pin-pos' : pin === 'neg' ? 'pin-neg' : ''}`}
                          key={`d-${i}-${safeStep}`}
                        >
                          <small>{i}</small>
                          <span>{v > 0 ? `+${v}` : v}</span>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {s.delta && (
                  <div className="pdiff-row">
                    <span className="pdiff-row-name">delta (Σdiff)</span>
                    <div className="pdiff-cells">
                      {s.delta.map((v, i) => (
                        <div
                          className="pdiff-cell swept"
                          key={`del-${i}-${safeStep}`}
                          style={{ animationDelay: `${i * 65}ms` }}
                        >
                          <small>{i}</small>
                          <span>{v > 0 ? `+${v}` : v}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}

                <div className="pdiff-row">
                  <span className="pdiff-row-name">{s.delta ? "nums'[0..5]" : 'nums[0..5]'}</span>
                  <div className="pdiff-cells">
                    {s.updated.map((v, i) => {
                      const inQuery = s.query && i >= s.query.l && i <= s.query.r;
                      return (
                        <div
                          className={`pdiff-cell ${inQuery ? 'query-range' : s.delta && safeStep === 3 ? 'swept' : ''}`}
                          key={`u-${i}-${safeStep}`}
                          style={s.delta && safeStep === 3 ? { animationDelay: `${i * 65}ms` } : undefined}
                        >
                          <small>{i}</small>
                          <span>{v}</span>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {s.prefix && (
                  <div className="pdiff-row">
                    <span className="pdiff-row-name">P[0..6]</span>
                    <div className="pdiff-cells">
                      {s.prefix.map((v, i) => {
                        const isEnd = s.query && i === s.query.r + 1;
                        const isStart = s.query && i === s.query.l;
                        return (
                          <div
                            className={`pdiff-cell ${isEnd ? 'query-end' : isStart ? 'query-start' : ''}`}
                            key={`p-${i}-${safeStep}`}
                          >
                            <small>{i}</small>
                            <span>{v}</span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                )}

                <div className="pdiff-formula-banner">{s.formula}</div>
              </div>
            );
          })()}

          {activeTab === 'iterator' && iterMode === '2d' && (() => {
            const s = ITERATOR_2D_STEPS[safeStep];
            return (
              <>
                <div className="iter-rows">
                  {VECTOR2D_DATA.map((rowArr, rIdx) => {
                    const isSkipped = s.skippedRow === rIdx;
                    const isActiveRow = s.row === rIdx;
                    return (
                      <div
                        className={`iter-row ${isSkipped ? 'skipped-row' : isActiveRow ? 'active-row' : ''}`}
                        key={rIdx}
                      >
                        <span className="iter-row-idx">row {rIdx}</span>
                        {rowArr.length === 0 ? (
                          <span className={`iter-empty-pill ${isSkipped ? 'skipping' : ''}`}>
                            {isSkipped ? t('[] → _advance() 跳过', '[] → skipped by _advance()') : '[]'}
                          </span>
                        ) : (
                          rowArr.map((val, cIdx) => {
                            const isCursor = s.row === rIdx && s.col === cIdx;
                            const isVisited = s.emitted.includes(val);
                            return (
                              <span
                                className={`iter-cell ${isCursor ? 'cursor' : isVisited ? 'visited' : ''}`}
                                key={val}
                              >
                                {val}
                              </span>
                            );
                          })
                        )}
                      </div>
                    );
                  })}
                </div>
                <div className="iter-stream">
                  <span>{t('输出流 Output:', 'Yielded Stream:')}</span>
                  {s.emitted.length === 0 ? (
                    <span>[ ]</span>
                  ) : (
                    s.emitted.map((val) => (
                      <span className="iter-stream-chip" key={val}>{val}</span>
                    ))
                  )}
                </div>
              </>
            );
          })()}

          {activeTab === 'iterator' && iterMode === 'rset' && (() => {
            const s = RSET_STEPS[safeStep];
            return (
              <div className="rset-layout">
                <div className="rset-box">
                  <p className="rset-box-title">{t('连续数组 vals[] (支持 O(1) 随机访问)', 'Contiguous vals[] (O(1) random access)')}</p>
                  <div className="rset-array">
                    {s.vals.map((val, idx) => (
                      <div className={`rset-slot ${s.slotStates[idx] || ''}`} key={`${idx}-${val}-${safeStep}`}>
                        <small>[{idx}]</small>
                        <span>{val}</span>
                      </div>
                    ))}
                  </div>
                </div>
                <div className="rset-box">
                  <p className="rset-box-title">{t('索引映射 val_to_idx (支持 O(1) 定位)', 'Index Map val_to_idx (O(1) lookup)')}</p>
                  <div className="rset-map-list">
                    {s.map.map((entry) => (
                      <span className={`rset-map-entry ${entry.state}`} key={`${entry.k}-${entry.v}`}>
                        {entry.k} → [{entry.v}]
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            );
          })()}

          {activeTab === 'matrix' && matrixMode === 'spiral' && (() => {
            const s = SPIRAL_STEPS[safeStep];
            return (
              <div className="matrix-stage-grid">
                <div className="matrix-board" aria-label={t('4x4 螺旋矩阵', '4x4 spiral matrix')}>
                  {SPIRAL_MATRIX.map((row, r) =>
                    row.map((val, c) => {
                      const isCurrent = hasCell(s.currentCells, r, c);
                      const isVisited = hasCell(s.visited, r, c);
                      return (
                        <div
                          className={`matrix-cell ${isCurrent ? 'spiral-current' : isVisited ? 'spiral-visited' : ''}`}
                          key={`${r}-${c}`}
                        >
                          <small>{r},{c}</small>
                          <span>{val}</span>
                        </div>
                      );
                    }),
                  )}
                </div>
                <div className="matrix-side-info">
                  <div className="matrix-bounds-grid">
                    <div className={`matrix-bound-card ${s.activeBound === 'top' ? 'active' : ''}`}>top = {s.top}</div>
                    <div className={`matrix-bound-card ${s.activeBound === 'bottom' ? 'active' : ''}`}>bottom = {s.bottom}</div>
                    <div className={`matrix-bound-card ${s.activeBound === 'left' ? 'active' : ''}`}>left = {s.left}</div>
                    <div className={`matrix-bound-card ${s.activeBound === 'right' ? 'active' : ''}`}>right = {s.right}</div>
                  </div>
                  <div>
                    <div className="dyn-row-label" style={{ marginBottom: '0.35rem' }}>
                      {t('遍历输出序列', 'Traversal Output')} ({s.trail.length}/16)
                    </div>
                    <div className="matrix-trail">
                      {s.trail.map((num, idx) => (
                        <span
                          className={`matrix-trail-chip ${idx >= s.trail.length - s.currentCells.length ? 'latest' : ''}`}
                          key={num}
                        >
                          {num}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            );
          })()}

          {activeTab === 'matrix' && matrixMode === 'rotate' && (() => {
            const s = ROTATE_STEPS[safeStep];
            return (
              <div className="matrix-stage-grid">
                <div className="matrix-board" aria-label={t('4x4 旋转矩阵', '4x4 rotation matrix')}>
                  {s.grid.map((row, r) =>
                    row.map((val, c) => {
                      const isDiag = s.highlightDiag && r === c;
                      const isInner = (r === 1 || r === 2) && (c === 1 || c === 2);
                      const tone = isDiag ? 'rot-diag' : isInner ? 'rot-inner' : 'rot-outer';
                      return (
                        <div
                          className={`matrix-cell ${tone} rot-animate`}
                          key={`${s.phase}-${r}-${c}`}
                          style={{ animationDelay: `${(r + c) * 35}ms` }}
                        >
                          <small>{r},{c}</small>
                          <span>{val}</span>
                        </div>
                      );
                    }),
                  )}
                </div>
                <div className="matrix-side-info">
                  <div className="matrix-bound-card active">
                    {t('坐标映射', 'Coordinate Map')}:{' '}
                    {s.phase === 'original'
                      ? '(r, c)'
                      : s.phase === 'transpose'
                        ? '(r, c) → (c, r)'
                        : '(c, r) → (c, n - 1 - r)'}
                  </div>
                  <div className="matrix-bound-card">
                    {t('色块图例：蓝色=外圈 · 琥珀=内圈 · 紫色=主对角线轴', 'Legend: Blue=Outer Ring · Amber=Inner Ring · Purple=Main Diagonal')}
                  </div>
                </div>
              </div>
            );
          })()}
        </div>

        {/* Playback Controls */}
        <div className="array-lab-controls">
          <div className="array-lab-btn-group">
            <button
              className="array-lab-btn primary"
              onClick={() => setIsPlaying((prev) => !prev)}
              type="button"
            >
              {isPlaying ? t('⏸ 暂停动画', '⏸ Pause') : t('▶ 播放动画', '▶ Play Animation')}
            </button>
            <button
              className="array-lab-btn"
              disabled={safeStep <= 0}
              onClick={() => {
                setIsPlaying(false);
                setStep((prev) => Math.max(0, prev - 1));
              }}
              type="button"
            >
              {t('← 上一步', '← Prev')}
            </button>
            <button
              className="array-lab-btn"
              disabled={safeStep >= maxStep}
              onClick={() => {
                setIsPlaying(false);
                setStep((prev) => Math.min(maxStep, prev + 1));
              }}
              type="button"
            >
              {t('下一步 →', 'Next →')}
            </button>
            <button
              className="array-lab-btn"
              onClick={() => {
                setIsPlaying(false);
                setStep(0);
              }}
              type="button"
            >
              {t('重置', 'Reset')}
            </button>
          </div>

          <div className="array-lab-dots" aria-label={t('步骤进度', 'Step progress')}>
            {Array.from({ length: maxStep + 1 }, (_, idx) => (
              <button
                aria-label={t(`跳转到第 ${idx + 1} 步`, `Go to step ${idx + 1}`)}
                className={`array-lab-dot ${idx === safeStep ? 'active' : ''}`}
                key={idx}
                onClick={() => {
                  setIsPlaying(false);
                  setStep(idx);
                }}
                type="button"
              />
            ))}
          </div>
        </div>

        {/* Narration & Code */}
        <div className="array-lab-narration">
          <div className="array-lab-explain">
            <strong>{t('当前状态解析：', 'Step Invariant: ')}</strong>
            {currentMeta.desc}
          </div>
          <pre className="array-lab-snippet"><code>{currentMeta.code}</code></pre>
        </div>
      </div>
    </section>
  );
}
