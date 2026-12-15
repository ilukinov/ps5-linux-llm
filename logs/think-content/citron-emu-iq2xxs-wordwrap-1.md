```python
import re


def wrap(text, width):
    """Greedily wrap ``text`` into lines of at most ``width`` characters.

    Words are separated by runs of whitespace.  A word that is longer than
    ``width`` is broken up into ``width``-sized chunks (which are glued onto
    the following line rather than the current one).

    >>> wrap("The quick brown fox jumps over the lazy dog", 9)
    ['The quick', 'brown fox', 'jumps over', 'the lazy', 'dog']

    >>> wrap("Supercalifragilisticexpialidocious", 10)
    ['Supercalif', 'ragilistic', 'expialido', 'cious']

    >>> wrap("", 5)
    []
    """
    if width <= 0:
        raise ValueError("width must be a positive integer")

    lines = []
    current = []          # list of chunks on the line being built
    length = 0            # length of " ".join(current) + separators

    for word in re.split(r"\s+", text.strip()):
        if not word:
            continue
        for start in range(0, len(word), width):
            chunk = word[start:start + width]
            needed = len(chunk) + (1 if current else 0)  # +1 for a separating space
            if length + needed <= width:
                current.append(chunk)
                length += needed
            else:
                if current:
                    lines.append(" ".join(current))
                    current = [chunk]
                    length = len(chunk)
                else:
                    # current is already empty, so the chunk always fits
                    current = [chunk]
                    length = len(chunk)

    if current:
        lines.append(" ".join(current))
    return lines


if __name__ == "__main__":
    import doctest
    doctest.testmod()
```