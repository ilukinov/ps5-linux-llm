```python
def wrap(text, width):
    """Greedily wrap ``text`` into a list of lines of at most ``width`` characters.

    Words are separated on whitespace runs (leading/trailing and repeated
    whitespace is normalised away).  A word longer than ``width`` is broken
    into consecutive chunks of ``width`` characters (the last chunk may be
    shorter); each chunk is then filled greedily onto a line like a normal
    word.

    An empty or whitespace-only ``text`` yields an empty list.

    >>> wrap("The quick brown fox jumps", 10)
    ['The quick', 'brown fox', 'jumps']
    >>> wrap("supercalifragilistic", 5)
    ['super', 'calif', 'ragil', 'istic']
    >>> wrap("hi supercalifragilistic", 5)
    ['hi', 'super', 'calif', 'ragil', 'istic']
    >>> wrap("", 10)
    []

    """
    if width <= 0:
        raise ValueError("width must be a positive integer")

    lines = []
    line = ""

    for word in text.split():
        # break an over-long word into width-sized chunks
        for start in range(0, len(word), width):
            chunk = word[start:start + width]
            if not line:
                line = chunk                       # start a fresh line
            elif len(line) + 1 + len(chunk) <= width:
                line += " " + chunk                # append greedily
            else:
                lines.append(line)                 # flush, start new line
                line = chunk

    if line:
        lines.append(line)

    return lines
```