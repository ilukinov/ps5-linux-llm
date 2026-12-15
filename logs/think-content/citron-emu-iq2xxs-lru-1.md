```python
class _Node:
    """Doubly linked list node (slots keep memory/attribute lookup cheap)."""
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key=None, value=None):
        self.key = key
        self.value = value
        self.prev = None
        self.next = None


class LRU:
    """Least Recently Used cache with O(1) get() and put().

    A dict maps each key to a node in a doubly linked list. `head.next` is the
    most recently used entry and `tail.prev` is the least recently used one,
    so eviction is a constant-time removal.

    Example:
        cache = LRU(2)
        cache.put("a", 1)
        cache.put("b", 2)
        cache.get("a")      # 1  ("a" is now most recently used)
        cache.put("c", 3)   # evicts "b"
        cache.get("b")      # -1
    """

    def __init__(self, capacity):
        if capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        self._capacity = capacity
        self._map = {}
        # Two sentinels make insert/remove branch-free (no None checks).
        self._head = _Node()
        self._tail = _Node()
        self._head.next = self._tail
        self._tail.prev = self._head

    # ---------------------------------------------------------------- helpers
    def _unlink(self, node):
        node.prev.next = node.next
        node.next.prev = node.prev

    def _push_front(self, node):
        after = self._head.next
        node.next = after
        node.prev = self._head
        after.prev = node
        self._head.next = node

    # ------------------------------------------------------------------- API
    def get(self, key):
        """Return the cached value, marking it recently used; -1 if absent."""
        node = self._map.get(key)
        if node is None:
            return -1
        self._unlink(node)          # O(1) move-to-front
        self._push_front(node)
        return node.value

    def put(self, key, value):
        """Insert/update a value, evicting the least recently used key if full."""
        node = self._map.get(key)
        if node is not None:        # update in place
            node.value = value
            self._unlink(node)
            self._push_front(node)
            return
        if len(self._map) == self._capacity:
            evicted = self._tail.prev   # least recently used
            self._unlink(evicted)
            del self._map[evicted.key]
        fresh = _Node(key, value)
        self._map[key] = fresh
        self._push_front(fresh)

    # ---------------------------------------------------------------- extras
    def __len__(self):
        return len(self._map)

    def __contains__(self, key):
        return key in self._map

    def keys(self):
        """Keys ordered most-recently-used first."""
        result, node = [], self._head.next
        while node is not self._tail:
            result.append(node.key)
            node = node.next
        return result

    def __repr__(self):
        return f"LRU(capacity={self._capacity}, size={len(self._map)})"
```