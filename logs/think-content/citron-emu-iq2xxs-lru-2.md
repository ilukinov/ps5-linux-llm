```python
class LRU:
    """Least Recently Used cache with O(1) get and put.

    A dict maps key -> node, and a doubly linked list (with two sentinel
    nodes) orders nodes by recency: head.next is the most recently used
    entry, tail.prev is the least recently used (eviction candidate).
    """

    class _Node:
        __slots__ = "key", "value", "prev", "next"

        def __init__(self, key=None, value=None):
            self.key = key
            self.value = value
            self.prev = None
            self.next = None

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._head = self._Node()          # MRU sentinel
        self._tail = self._Node()          # LRU sentinel
        self._head.next = self._tail
        self._tail.prev = self._head
        self._index = {}                   # key -> _Node

    # ------------------------------------------------------------------ API

    def get(self, key):
        """Return the value for key, or -1 if absent. Marks key as used."""
        node = self._index.get(key)
        if node is None:
            return -1
        self._move_to_front(node)
        return node.value

    def put(self, key, value):
        """Insert or update key, evicting the LRU entry if over capacity."""
        node = self._index.get(key)
        if node is not None:
            node.value = value
            self._move_to_front(node)
            return
        node = self._Node(key, value)
        self._link_front(node)
        self._index[key] = node
        if len(self._index) > self.capacity:
            del self._index[self._unlink_back().key]

    # ------------------------------------------------------------- helpers

    def _link_front(self, node):
        nxt = self._head.next
        node.next = nxt
        node.prev = self._head
        self._head.next = node
        nxt.prev = node

    def _unlink(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev
        node.prev = node.next = None

    def _move_to_front(self, node):
        self._unlink(node)
        self._link_front(node)

    def _unlink_back(self):
        """Detach and return the least recently used node."""
        node = self._tail.prev
        self._unlink(node)
        return node

    # -------------------------------------------------------------- extras

    def __len__(self):
        return len(self._index)

    def __contains__(self, key):
        return key in self._index

    def keys(self):
        """Keys in order from most recently used to least."""
        out, node = [], self._head.next
        while node is not self._tail:
            out.append(node.key)
            node = node.next
        return out

    def __repr__(self):
        return f"LRU(capacity={self.capacity}, size={len(self._index)})"
```

All operations are O(1): the dict gives O(1) key lookup, and the sentinel doubly linked list allows O(1) promotion and eviction without shifting elements.

Usage:

```python
cache = LRU(2)
cache.put("a", 1); cache.put("b", 2)
cache.get("a")      # 1  -> 'a' is now MRU
cache.put("c", 3)   # evicts 'b'
cache.get("b")      # -1
```