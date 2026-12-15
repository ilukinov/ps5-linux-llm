```python
class _Node:
    """Doubly linked list node carrying a key/value pair."""
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key=None, value=None):
        self.key = key
        self.value = value
        self.prev = self
        self.next = self


class LRU:
    """Least Recently Used cache with O(1) get / put.

    A dict maps keys to list nodes; the nodes sit in a doubly linked list
    ordered from most recently used (head side) to least recently used
    (tail side). Two dummy sentinels keep insertion/removal branch-free.
    """

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._index = {}                     # key -> _Node
        self._head = _Node()                 # dummy, MRU side
        self._tail = _Node()                 # dummy, LRU side
        self._head.next = self._tail
        self._tail.prev = self._head

    # ---------------- public API ----------------

    def get(self, key):
        """Return the value for `key`, marking it most recently used."""
        node = self._index.get(key)
        if node is None:
            return -1
        self._move_to_front(node)
        return node.value

    def put(self, key, value):
        """Insert or update `key`; evict the LRU entry if over capacity."""
        node = self._index.get(key)
        if node is not None:                 # update existing
            node.value = value
            self._move_to_front(node)
            return
        node = _Node(key, value)
        self._index[key] = node
        self._insert_front(node)
        if len(self._index) > self.capacity: # evict tail-side (LRU)
            lru = self._tail.prev
            self._unlink(lru)
            del self._index[lru.key]

    def __len__(self):
        return len(self._index)

    def __contains__(self, key):
        return key in self._index

    # ---------------- internals ----------------

    def _insert_front(self, node):
        nxt = self._head.next
        node.next = nxt
        node.prev = self._head
        self._head.next = node
        nxt.prev = node

    def _unlink(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev

    def _move_to_front(self, node):
        self._unlink(node)
        self._insert_front(node)
```

Usage:

```python
c = LRU(2)
c.put(1, "a")
c.put(2, "b")
print(c.get(1))    # "a"  -> 1 is now the most recently used
c.put(3, "c")      # evicts key 2
print(c.get(2))    # -1
```

Note: `get` returning the sentinel `-1` collides with a legitimate value of `-1`; if that matters, use `None` or raise `KeyError` instead. Each `get`/`put` touches a constant number of dict slots and pointer updates, so both are O(1).