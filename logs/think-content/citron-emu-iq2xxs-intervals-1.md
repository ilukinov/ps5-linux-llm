```python
def merge_intervals(iv):
    """
    Merge overlapping and touching intervals.

    Args:
        iv: list/iterable of [start, end] integer pairs (start <= end),
            possibly unsorted.

    Returns:
        A new sorted list of disjoint intervals [[start, end], ...] where
        touching intervals (e.g. [1,2] and [2,3]) are merged into [1,3].
        An empty input yields an empty list.
    """
    if not iv:
        return []

    # Sort by start point (ties broken by end point); normalize reversed pairs.
    ordered = sorted(
        (min(s, e), max(s, e)) for s, e in iv
    )

    merged = [[ordered[0][0], ordered[0][1]]]
    for start, end in ordered[1:]:
        last = merged[-1]
        if start <= last[1]:          # overlaps or touches -> extend
            last[1] = max(last[1], end)
        else:                         # gap -> new interval
            merged.append([start, end])

    return merged


if __name__ == "__main__":
    print(merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]))
    # [[1, 6], [8, 10], [15, 18]]
    print(merge_intervals([[3, 4], [2, 3], [1, 2]]))
    # [[1, 4]]      <- touching intervals merge
    print(merge_intervals([[5, 10], [6, 8]]))
    # [[5, 10]]     <- nested
    print(merge_intervals([]))
    # []
```