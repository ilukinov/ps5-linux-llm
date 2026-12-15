```python
def merge_intervals(iv):
    """
    Merge a list of [start, end] integer intervals (possibly unsorted,
    possibly touching or overlapping) into a sorted list of disjoint
    intervals, where touching intervals (e.g. [1,2] and [2,3]) are merged.

    Returns a list of [start, end] pairs.
    """
    if not iv:
        return []

    # Sort by start; ties broken by end (not strictly necessary but tidy).
    ordered = sorted(
        (int(start), int(end)) for start, end in iv
    )

    merged = []
    for start, end in ordered:
        # If this interval starts at or before the end of the previous
        # merged interval, they touch or overlap -> extend it.
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])

    return merged


# Examples
if __name__ == "__main__":
    print(merge_intervals([[1, 3], [2, 6], [8, 10], [15, 18]]))
    # [[1, 6], [8, 10], [15, 18]]

    print(merge_intervals([[1, 2], [2, 3], [3, 4]]))
    # [[1, 4]]

    print(merge_intervals([[10, 12], [1, 3], [2, 4], [11, 11]]))
    # [[1, 4], [10, 12]]

    print(merge_intervals([[3, 3], [1, 1], [2, 2]]))
    # [[1, 1], [2, 2], [3, 3]]

    print(merge_intervals([]))
    # []
```

**How it works**

1. Sort the intervals by their start value — `O(n log n)`.
2. Walk through them in order, keeping a list of intervals already merged.
3. For each new interval, if its start is `<=` the end of the last kept interval, it overlaps *or* touches it, so extend the last interval's end with `max(...)`. Otherwise, start a new disjoint interval.

The `<=` comparison is what makes `[1,2]` and `[2,3]` merge into `[1,2,3]` (i.e. `[1,3]`) rather than staying separate. Using `max` for the end handles the nested case like `[[1,10],[2,3]]` → `[[1,10]]`.

Edge cases: empty input returns `[]`; degenerate intervals like `[5,5]` are preserved as-is.