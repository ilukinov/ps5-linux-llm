```python
def calc(s):
    """Evaluate an arithmetic expression given as a string.

    Supported: non-negative integers, '+', '-', '*', '/' (integer
    division truncated toward zero), parentheses, unary +/-, and
    arbitrary whitespace.  Raises ValueError on malformed input and
    ZeroDivisionError on division by zero.

    >>> calc("  2 + 3 * 4 ")
    14
    >>> calc("-( 7 - 12 ) / 2")
    2
    >>> calc("17 / 3 * 3 - 4")
    11
    >>> calc(" - - -5 ")
    -5
    """
    n = len(s)

    def tokenize(s):
        toks = []
        i = 0
        while i < n:
            c = s[i]
            if c.isspace():
                i += 1
            elif c.isdigit():
                start = i
                while i < n and s[i].isdigit():
                    i += 1
                toks.append(("num", int(s[start:i])))
            elif c in "+-*/":
                toks.append(("op", c))
                i += 1
            elif c in "()":
                toks.append(("paren", c))
                i += 1
            else:
                raise ValueError("unexpected character %r at index %d" % (c, i))
        toks.append(("end", None))
        return toks

    def div_trunc(a, b):
        """Integer division truncated toward zero."""
        if b == 0:
            raise ZeroDivisionError("division by zero")
        q = abs(a) // abs(b)
        return -q if (a < 0) != (b < 0) else q

    toks = tokenize(s)
    pos = 0

    def peek():
        return toks[pos] if pos < len(toks) else ("end", None)

    def eat():
        nonlocal pos
        tok = peek()
        if tok[0] == "end":
            raise ValueError("unexpected end of expression")
        pos += 1
        return tok

    def parse_expr():          # term (('+' | '-') term)*
        value = parse_term()
        while True:
            kind, op = peek()
            if kind == "op" and op in "+-":
                eat()
                rhs = parse_term()
                value = value + rhs if op == "+" else value - rhs
            else:
                return value

    def parse_term():          # factor (('*' | '/') factor)*
        value = parse_factor()
        while True:
            kind, op = peek()
            if kind == "op" and op in "*/":
                eat()
                rhs = parse_factor()
                value = div_trunc(value, rhs) if op == "/" else value * rhs
            else:
                return value

    def parse_factor():        # ('+' | '-') factor | atom
        kind, op = peek()
        if kind == "op" and op in "+-":
            eat()
            operand = parse_factor()
            return operand if op == "+" else -operand
        return parse_atom()

    def parse_atom():          # number | '(' expr ')'
        kind, val = eat()
        if kind == "num":
            return val
        if kind == "paren" and val == "(":
            value = parse_expr()
            if peek() != ("paren", ")"):
                raise ValueError("missing closing parenthesis")
            eat()
            return value
        raise ValueError("unexpected token %r" % (val,))

    result = parse_expr()
    if peek()[0] != "end":
        raise ValueError("trailing input near %r" % (peek()[1],))
    return result
```