from collections import deque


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

N = int(input())
to = list(map(int,input().split()))
to = [x-1 for x in to]
fg = FunctionalGraph(to)
ans=0
for d in fg.cycles:
    ans+=len(d)
print(ans)