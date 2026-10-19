"""Instrumented Dijkstra: counts key comparisons inside a binary heap and measures
the working-set sizes of every extraction (Haeupler et al., FOCS 2024)."""
import heapq
import math


class Key:
    """float wrapper that counts comparisons made by heapq."""
    __slots__ = ("x",)
    counter = 0

    def __init__(self, x):
        self.x = x

    def __lt__(self, other):
        Key.counter += 1
        return self.x < other.x


def dijkstra(adj, s=0):
    """plain binary-heap Dijkstra (lazy deletion). Returns distances, the order in
    which vertices are settled, and operation counts."""
    n = len(adj)
    dist = [math.inf] * n
    dist[s] = 0.0
    done = [False] * n
    order = []
    Key.counter = 0
    pq = [(Key(0.0), s)]
    pushes, pops = 1, 0
    while pq:
        kd, u = heapq.heappop(pq)
        pops += 1
        if done[u]:
            continue
        done[u] = True
        order.append(u)
        du = kd.x
        for v, w in adj[u]:
            nd = du + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(pq, (Key(nd), v))
                pushes += 1
    return dist, order, dict(comparisons=Key.counter, pushes=pushes, pops=pops)


def working_set_profile(adj, s=0):
    """Dijkstra with decrease-key semantics (each vertex is ONE heap item, from its
    first insertion until its extraction).

    Working set, as defined by Haeupler et al. (arXiv:2311.11793v4, Sec. 4.2):
    the working set of item x is the set of items inserted into the heap from the
    time x is inserted until the time x is deleted, including x itself; W(x) is its
    size. Items inserted in that window count even if they have already been
    deleted again. With insertions numbered 0, 1, 2, ..., this is
        W(x) = (number of insertions so far at the deletion of x) - ins_index(x).

    Returns sum_x log2 W(x) (working-set cost) and sum_x log2 h(x), where h(x) is
    the heap size when x is extracted (what a size-based heap pays)."""
    n = len(adj)
    dist = [math.inf] * n
    dist[s] = 0.0
    ins_index = [-1] * n
    done = [False] * n
    inserted = 1          # insertions so far
    ins_index[s] = 0
    in_heap = 1
    pq = [(0.0, s)]
    ws_sum = 0.0
    size_sum = 0.0
    while pq:
        d, u = heapq.heappop(pq)
        if done[u] or d > dist[u]:
            continue
        done[u] = True
        W = inserted - ins_index[u]          # >= 1, includes u itself
        ws_sum += math.log2(W)
        size_sum += math.log2(in_heap)
        in_heap -= 1
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                if ins_index[v] < 0:         # first insertion of v
                    ins_index[v] = inserted
                    inserted += 1
                    in_heap += 1
                dist[v] = nd                 # later improvements = decrease-key
                heapq.heappush(pq, (nd, v))
    return dict(ws_bits=ws_sum, heap_bits=size_sum)
