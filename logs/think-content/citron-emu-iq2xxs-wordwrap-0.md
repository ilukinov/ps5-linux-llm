```python
def wrap(text, width):
    """Greedily word-wrap `text` into lines of at most `width` characters.

    Words are separated by any run of whitespace (spaces, tabs, newlines),
    and are packed into each line as long as the line, including a single
    separating space, still fits in `width` characters.  A single word that
    is longer than `width` is broken into `width`-sized chunks and placed on
    its own line(s) when it cannot be appended to the current line.

    Returns a list of lines.  Empty text yields an empty list, so
    "\n".join(wrap(text, width)) reproduces the re-wrapped text.

    >>> wrap("the quick brown fox", 9)
    ['the quick', 'brown fox']
    >>> wrap("supercalifragilistic", 5)
    ['super', 'calif', 'ragil', 'istic']
    """
    if width < 1:
        raise ValueError("width must be at least 1")

    lines = []
    current = ""

    for word in text.split():
        # Chunk any word that is too long for a single line.
        for chunk in (word[i:i + width] for i in range(0, len(word), width)):
            if not current:
                current = chunk                      # chunk is always <= width
            elif len(current) + 1 + len(chunk) <= width:
                current = current + " " + chunk      # still fits: stay greedy
            else:
                lines.append(current)                # no room: start a new line
                current = chunk

    if current:
        lines.append(current)

    return lines
```