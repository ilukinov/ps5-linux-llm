```python
def merge_intervals(iv):
    """Merge overlapping or touching intervals.

    Accepts an iterable of [start, end] integer pairs (unsorted, possibly
    overlapping, possibly touching such as [1,2] & [2,3]) and returns a new
    sorted list of disjoint [start, end] pairs with touching intervals merged.
    """
    if not iv:
        return []

    # Normalize (in case start > end) and sort by start.
    pairs = sorted((min(a, b), max(a, b)) for a, b in iv)

    merged = []
    for start, end in pairs:
        if merged and start <= merged[-1][1]:   # overlapping or touching
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    return merged


if __name__ == "__main__":
    print(merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]))
    # [[1, 6], [8, 10], [15, 18]]
    print(merge_intervals([[1, 2], [2, 3], [3, 4]]))
    # [[1, 4]]
    print(merge_intervals([[5, 7], [1, 2], [9, 12]]))
    # [[1, 2], [5, 7], [9, 12]]
    print(merge_intervals([]))
    # []
```

Time complexity is `O(n log n)` for the sort, and `O(n)` for the linear sweep. Note that touching intervals merge because the test is `start <= last_end`, not a strict `<`; intervals sharing only a single endpoint (e.g. `[1,2]` and `[2,3]`) therefore collapse into `[1,3]`.