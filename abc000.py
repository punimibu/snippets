#https://github.com/punimibu/snippets/blob/main/abc000.py

from collections import deque
from functools import cache
import sys
from typing import Any, Callable, Hashable, Iterable, TypeVar
from heapq import heappush, heappop, heapify
from bisect import bisect_left, bisect_right
from itertools import accumulate, permutations, combinations

sys.setrecursionlimit(10**9)  # 深い再帰でエラーにならないよう上限を緩和
INF = float('inf')

"""
# === 使用例1：フィボナッチ数列（1次元DP） ===
# 状態 state = n（求めたい項の番号）
fib = dp_solve(
    target=30,  # 第30項を求める
    base_fn=lambda n: n if n <= 1 else None,  # nが0か1ならそのまま返す
    transition_fn=lambda n, dp: dp(n - 1) + dp(n - 2),  # F(n) = F(n-1) + F(n-2)
)
print("フィボナッチ:", fib)  # 出力: 832040


# === 使用例2：0-1 ナップサック問題（2次元DP） ===
weights = [2, 3, 4, 5]
values = [3, 4, 5, 6]

# 状態 state = (現在の品物インデックス i, 残り容量 w)
knapsack = dp_solve(
    target=(0, 5),  # 0番目の品物から検討開始、初期容量は5
    base_fn=lambda s: (
        0 if s[0] == len(weights) or s[1] == 0 else None
    ),  # 全品物を確認済み、または容量0なら価値0
    transition_fn=lambda s, dp: (
        # 容量オーバーで入らない場合は「入れない」選択肢のみ
        dp((s[0] + 1, s[1]))
        if weights[s[0]] > s[1]
        # 「入れない場合」と「入れる場合」の価値の最大値を選ぶ
        else max(
            dp((s[0] + 1, s[1])),
            values[s[0]] + dp((s[0] + 1, s[1] - weights[s[0]])),
        )
    ),
)
print("ナップサック最大価値:", knapsack)  # 出力: 7
# ※ 前述の dp_solve 関数をそのまま使用します

# === 使用例3：最長共通部分列（LCS：2つの文字列の比較） ===
s1 = "AGGTAB"
s2 = "GXTXAYB"

# 状態 state = (s1の現在位置 i, s2の現在位置 j)
lcs = dp_solve(
    target=(0, 0),  # 両文字列の先頭から比較開始
    base_fn=lambda s: (
        0 if s[0] == len(s1) or s[1] == len(s2) else None
    ),  # どちらかが末尾に達したら共通部分は0
    transition_fn=lambda s, dp: (
        # 文字が一致したら +1 して両方1文字進める
        1 + dp((s[0] + 1, s[1] + 1))
        if s1[s[0]] == s2[s[1]]
        # 一致しなければ「s1を1文字進める」か「s2を1文字進める」の最大値
        else max(dp((s[0] + 1, s[1])), dp((s[0], s[1] + 1)))
    ),
)
print("LCSの長さ:", lcs)  # 出力: 4 ("GTAB")


# === 使用例4：グリッドの最小経路和（2次元グリッドの最短経路） ===
# 左上(0, 0)から右下まで、右または下のみに移動して到達する最小コスト
grid = [
    [1, 3, 1],
    [1, 5, 1],
    [4, 2, 1],
]

# 状態 state = (行 r, 列 c)：(0, 0)から(r, c)までの最小経路和
min_path = dp_solve(
    target=(len(grid) - 1, len(grid[0]) - 1),  # ゴール（右下座標）のコストを求める
    base_fn=lambda s: (
        grid[0][0] if s == (0, 0)  # スタート地点ならそのマスの値
        else float("inf") if s[0] < 0 or s[1] < 0  # 盤面外に出たら選ばれないよう無限大
        else None
    ),
    transition_fn=lambda s, dp: (
        # 現在のマスの値 ＋ 「上から来た場合」と「左から来た場合」の最小値
        grid[s[0]][s[1]] + min(dp((s[0] - 1, s[1])), dp((s[0], s[1] - 1)))
    ),
)
print("最小経路和:", min_path)  # 出力: 7 (1→3→1→1→1)
"""
def dp_solve(target, base_fn, transition_fn):
    """動的計画法（メモ化再帰）の最小汎用コード
    target        : 求めたい最終状態（int や tuple などハッシュ可能な型）
    base_fn(s)    : 終了条件なら初期値を返し、計算を続けるなら None を返す関数
    transition_fn : 漸化式（次の状態への遷移）を定義する関数
    """

    @cache  # 計算結果を自動保存し、同じ状態の再計算を防ぐ（メモ化）
    def dp(state):
        base = base_fn(state)
        if base is not None:  # 終了条件（ベースケース）に達したら値を確定
            return base
        return transition_fn(
            state, dp
        )  # 部分問題を再帰呼び出しして漸化式を計算

    return dp(target)


"""
# === 1. 基本操作（配列の動的更新と区間和） ===
arr = [10, 20, 30, 40, 50]
bit = BIT(len(arr))
for i, v in enumerate(arr):
    bit.add(i, v)

print("区間和 [1, 4):", bit.sum(1, 4))  # 20 + 30 + 40 = 90
print("1点取得 [2]:", bit.sum(2, 3))    # 30

# 1点加算（インデックス2に +5）
bit.add(2, 5)
print("加算後 [1, 4):", bit.sum(1, 4))  # 20 + 35 + 40 = 95

# 1点代入（インデックス2を 100 に書き換え）
bit.add(2, 100 - bit.sum(2, 3))
print("代入後 [2]:", bit.sum(2, 3))     # 100

# === 2. 応用例：転倒数（バブルソートの交換回数） ===
nums = [3, 1, 4, 2]
inv_bit = BIT(max(nums) + 1)
inv_count = 0

for i, a in enumerate(nums):
    inv_count += i - inv_bit.sum(0, a + 1)  # 自分より前にある「aより大きい数」を数える
    inv_bit.add(a, 1)

print("転倒数:", inv_count)  # 3  ((3,1), (3,2), (4,2))
"""
class BIT:
    def __init__(self, n: int):
        self.n = n
        self.tree = [0] * (n + 1)

    def add(self, i: int, x) -> None:
        """i番目 (0-indexed) に x を加算する: O(log N)"""
        i += 1
        while i <= self.n:
            self.tree[i] += x
            i += i & -i

    def _sum(self, i: int):
        """先頭から i 個の和 [0, i) を返す: O(log N)"""
        s = 0
        while i > 0:
            s += self.tree[i]
            i -= i & -i
        return s

    def sum(self, l: int, r: int):
        """区間 [l, r) の和を返す: O(log N)"""
        return self._sum(r) - self._sum(l)

"""
# 例: 0->1, 1->2, 2->1 (閉路[1,2]), 3->0, 4->4 (自己ループ)
to = [1, 2, 1, 0, 4]
fg = FunctionalGraph(to)

# 1. すべての閉路を列挙する（閉路検出）
print(fg.cycles)  # -> [[1, 2], [4]]

# 2. 各頂点が閉路に含まれるか判定する
print(fg.in_cycle)  # -> [False, True, True, False, True]

# 3. 各頂点から到達可能な頂点数（自分自身を含む）を求める
reachable = [fg.dist[u] + len(fg.cycles[fg.comp_id[u]]) for u in range(fg.n)]
print(reachable)  # -> [3, 2, 2, 4, 1]

# 4. K回移動した先の頂点を求める（巨大Kでも高速）
print(fg.jump(3, 1))        # -> 0 (木の上を移動)
print(fg.jump(3, 10**18))   # -> 1 (閉路上でO(1)計算)

# 5. 木部分のDP（例: 各頂点に集まる木の部分木サイズを閉路の手前まで集計）
subtree_size = [1] * fg.n
for u in fg.order:  # 葉 -> 閉路の根 の順
    subtree_size[fg.to[u]] += subtree_size[u]
# ※ 閉路上の頂点には、自分に合流する木の総サイズが集約されている
"""
class FunctionalGraph:
    def __init__(self, to: list[int]):
        n = len(to)
        self.n = n
        self.to = list(to)
        self._dbl = None

        indeg = [0] * n
        for v in self.to:
            indeg[v] += 1

        # 1. 入次数0（木の葉）から削り、非サイクル部分をトポロジカル順に並べる
        q = deque(i for i in range(n) if indeg[i] == 0)
        self.order = []  # 葉 -> 閉路手前 の順（reversedで根->葉）
        while q:
            u = q.popleft()
            self.order.append(u)
            v = self.to[u]
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

        # 残った頂点 (indeg[i] > 0) が閉路上の頂点
        self.in_cycle = [indeg[i] > 0 for i in range(n)]
        self.cycles = []            # 各連結成分の閉路（遷移順の頂点リスト）
        self.comp_id = [-1] * n     # 頂点が属する連結成分（= cycles）のID
        self.dist = [0] * n         # 閉路までの距離（閉路上なら 0）
        self.root = list(range(n))  # 閉路に合流する最初の頂点（閉路上なら自分自身）
        self.pos = [-1] * n         # 閉路上におけるインデックス

        # 2. 閉路の抽出
        for i in range(n):
            if self.in_cycle[i] and self.comp_id[i] == -1:
                cid = len(self.cycles)
                cyc = []
                cur = i
                while self.comp_id[cur] == -1:
                    self.comp_id[cur] = cid
                    self.pos[cur] = len(cyc)
                    cyc.append(cur)
                    cur = self.to[cur]
                self.cycles.append(cyc)

        # 3. 閉路側から木部分へ情報を伝播
        for u in reversed(self.order):
            v = self.to[u]
            self.comp_id[u] = self.comp_id[v]
            self.dist[u] = self.dist[v] + 1
            self.root[u] = self.root[v]

    def jump(self, u: int, k: int) -> int:
        """頂点 u から k 回移動した先の頂点を返す（k >= 0）"""
        if k >= self.dist[u]:
            cyc = self.cycles[self.comp_id[u]]
            return cyc[(self.pos[self.root[u]] + k - self.dist[u]) % len(cyc)]
        # 木の中に留まる場合のみ、必要な段数(最大distのbit長)だけダブリングを遅延構築
        if self._dbl is None:
            max_d = max(self.dist, default=0)
            self._dbl = [self.to]
            for _ in range(max_d.bit_length() - 1):
                prev = self._dbl[-1]
                self._dbl.append([prev[x] for x in prev])
        b = 0
        while k:
            if k & 1:
                u = self._dbl[b][u]
            k >>= 1
            b += 1
        return u


# S: 状態を表す型（@cache で辞書キーにするため Hashable な型に限定）
S = TypeVar("S", bound=Hashable)
# R: 部分問題の計算結果の型
R = TypeVar("R")
"""
# 1. フィボナッチ数列（線形DP: 前の2つの状態の和）
# 状態: 求める項数 n (int)
fib_dp = GenericDP(
    is_base=lambda n: n <= 1,                        # F(0)=0, F(1)=1 で停止
    base_value=lambda n: n,
    transitions=lambda n: [(0, n - 1), (0, n - 2)],  # n-1 と n-2 へ遷移
    combine=lambda _, res: res,                      # 遷移コストは使わず結果のみ渡す
    aggregate=sum,                                   # 2つの結果を足し合わせる
)
print(f"1. フィボナッチ(n=10): {fib_dp.solve(10)} | 統計: {fib_dp.stats}")

# 2. 0/1 ナップサック問題（組み合わせ最適化: 容量制限内で価値を最大化）
# 状態: (見ている品物のインデックス i, 残り容量 cap)
items = [(2, 3), (3, 4), (4, 5), (5, 6)]  # (重さ, 価値)
capacity = 5

def knapsack_trans(state: tuple[int, int]):
    i, cap = state
    yield 0, (i + 1, cap)             # 選択肢A: 品物 i を選ばない（価値+0）
    w, v = items[i]
    if w <= cap:
        yield v, (i + 1, cap - w)     # 選択肢B: 容量内なら選ぶ（価値+v, 容量-w）

knapsack_dp = GenericDP(
    is_base=lambda s: s[0] == len(items) or s[1] == 0,  # 全品物確認済み or 容量0
    base_value=lambda _: 0,
    transitions=knapsack_trans,
    aggregate=max,                    # 価値の最大値を選択
)
print(f"2. ナップサック最大価値: {knapsack_dp.solve((0, capacity))}")

# 3. 最長共通部分列 / LCS（文字列DP: 2つの文字列に共通する最長の部分列長）
# 状態: (s1の現在位置 i, s2の現在位置 j)
s1, s2 = "ABCBDAB", "BDCABA"

def lcs_trans(state: tuple[int, int]):
    i, j = state
    if s1[i] == s2[j]:
        yield 1, (i + 1, j + 1)       # 文字が一致したら共通長+1して両方進める
    else:
        yield 0, (i + 1, j)           # 不一致なら s1 を1文字スキップ
        yield 0, (i, j + 1)           # または s2 を1文字スキップ

lcs_dp = GenericDP(
    is_base=lambda s: s[0] == len(s1) or s[1] == len(s2),  # どちらかの終端に到達
    base_value=lambda _: 0,
    transitions=lcs_trans,
    aggregate=max,                    # 最長の共通部分列長を選択
)
print(f"3. 最長共通部分列(LCS)の長さ: {lcs_dp.solve((0, 0))}")

# 4. コイン問題（最小個数探索: 目標金額を作る最小枚数）
# 状態: 残りの金額 a (int)
coins = [1, 3, 4]
target_amount = 6

coin_dp = GenericDP(
    is_base=lambda a: a == 0,         # 残り金額0なら追加枚数は0枚
    base_value=lambda _: 0,
    transitions=lambda a: ((1, a - c) for c in coins if c <= a),  # 払える硬貨を1枚使う
    aggregate=min,                    # 最小枚数を選択
    default=float("inf"),             # どの硬貨も使えず詰んだ場合は無限大
)
print(f"4. コイン最小枚数(合計{target_amount}): {coin_dp.solve(target_amount)}")

# 5. 編集距離 / レーベンシュタイン距離（文字列変換の最小操作回数）
# 状態: (w1の現在位置 i, w2の現在位置 j)
w1, w2 = "kitten", "sitting"

def edit_dist_trans(state: tuple[int, int]):
    i, j = state
    if w1[i] == w2[j]:
        yield 0, (i + 1, j + 1)       # 文字が同じなら操作不要（コスト0）
    else:
        yield 1, (i + 1, j)           # w1[i] を削除（コスト1）
        yield 1, (i, j + 1)           # w2[j] を挿入（コスト1）
        yield 1, (i + 1, j + 1)       # w1[i] を w2[j] に置換（コスト1）

edit_dp = GenericDP(
    is_base=lambda s: s[0] == len(w1) or s[1] == len(w2),
    # 片方が終端に達したら、もう片方の残り文字数分だけ挿入/削除が必要
    base_value=lambda s: (len(w1) - s[0]) + (len(w2) - s[1]),
    transitions=edit_dist_trans,
    aggregate=min,                    # 最小操作回数を選択
)
print(f"5. 編集距離('{w1}' -> '{w2}'): {edit_dp.solve((0, 0))}")
"""
class GenericDP:
    """
    動的計画法（DP）の汎用ソルバー（メモ化再帰＝トップダウン方式）。
    あらゆるDPを「ベースケース」「状態遷移」「結合」「集約」の4要素に抽象化して解く。
    """

    def __init__(
        self,
        is_base: Callable[[S], bool],                          # 終了条件（最小の部分問題か）を判定する関数
        base_value: Callable[[S], R],                         # 終了条件に達したときに返す値
        transitions: Callable[[S], Iterable[tuple[Any, S]]],  # (遷移コスト/報酬, 次の状態) を列挙する関数
        combine: Callable[[Any, R], R] = lambda cost, res: cost + res,  # コストと部分問題の解を結合する関数
        aggregate: Callable[[Iterable[R]], R] = min,          # 複数の遷移候補から最適解を選ぶ集約関数 (min/max/sum等)
        default: R | None = None,                             # 遷移先が1つもない場合（到達不能など）のデフォルト値
    ):
        self.is_base = is_base
        self.base_value = base_value
        self.transitions = transitions
        self.combine = combine
        self.aggregate = aggregate
        self.default = default
        self._last_cache_info = None

    def solve(self, initial_state: S) -> R:
        # @cache により同じ状態の計算結果を自動記憶し、重複計算を防ぐ（メモ化）
        @cache
        def _dp(state: S) -> R:
            # 1. ベースケース：これ以上分割できない最小単位なら即座に値を返す
            if self.is_base(state):
                return self.base_value(state)

            # 2. 状態遷移：可能な次の状態をすべて再帰的に計算し、遷移コストと結合
            candidates = [
                self.combine(info, _dp(next_state))
                for info, next_state in self.transitions(state)
            ]

            # 遷移先が存在しない（条件を満たす手がない）場合はデフォルト値を返す
            if not candidates and self.default is not None:
                return self.default

            # 3. 集約：全候補の中から最小値・最大値・合計などを選んで返す
            return self.aggregate(candidates)

        # 初期状態から探索を開始し、キャッシュ統計を保存して結果を返す
        result = _dp(initial_state)
        self._last_cache_info = _dp.cache_info()
        return result

    @property
    def stats(self):
        """直近の solve() におけるキャッシュヒット数・計算された状態数を返す"""
        return self._last_cache_info

if __name__ == "__main__":
    N = int(input())
    A = list(map(int,input().split()))
    #N,M = map(int,input().split())
    ans = 0
    res = []