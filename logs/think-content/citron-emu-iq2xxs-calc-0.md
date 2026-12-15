```python
import re

_TOKEN_RE = re.compile(r'\d+|[-+*/()]')


def calc(s):
    """
    Evaluate an arithmetic expression given as a string.

    Supported: non-negative integers, + - * / , parentheses, unary minus
    (and any amount of whitespace).  '/' is integer division truncating
    toward zero, i.e. -7 / 2 == -3.

    >>> calc(" 1 + 2 * (3 - 4) / 2 ")
    1
    >>> calc("-(3+4)*-2")
    14
    >>> calc("-7 / 2")
    -3
    """
    tokens = _TOKEN_RE.findall(s)
    if not tokens:
        raise ValueError("empty expression")

    i = 0
    n = len(tokens)

    def peek():
        return tokens[i] if i < n else None

    def eat():
        nonlocal i
        i += 1
        return tokens[i - 1]

    def idiv(a, b):
        """Integer division truncating toward zero."""
        if b == 0:
            raise ZeroDivisionError("division by zero")
        q = abs(a) // abs(b)
        return -q if (a < 0) != (b < 0) else q

    # expr := term (('+' | '-') term)*
    def expr():
        value = term()
        while peek() in ('+', '-'):
            op = eat()
            rhs = term()
            value = value + rhs if op == '+' else value - rhs
        return value

    # term := unary (('*' | '/') unary)*
    def term():
        value = unary()
        while peek() in ('*', '/'):
            op = eat()
            rhs = unary()
            value = value * rhs if op == '*' else idiv(value, rhs)
        return value

    # unary := ('-' | '+') unary | atom
    def unary():
        tok = peek()
        if tok == '-':
            eat()
            return -unary()
        if tok == '+':
            eat()
            return unary()
        return atom()

    # atom := NUMBER | '(' expr ')'
    def atom():
        tok = peek()
        if tok == '(':
            eat()
            value = expr()
            if peek() != ')':
                raise SyntaxError("missing ')'")
            eat()
            return value
        if tok is not None and tok[0].isdigit():
            return int(eat())
        raise SyntaxError("unexpected token: %r" % (tok,))

    result = expr()
    if i != n:
        raise SyntaxError("unexpected token: %r" % (tokens[i],))
    return result


if __name__ == "__main__":
    print(calc("1 + 2 * (3 - 4) / 2"))     # 1
    print(calc("-(3 + 4) * -2"))           # 14
    print(calc("-7 / 2"))                  # -3
    print(calc("  10   -   3 * 2  "))      # 4
    print(calc("(((1+2)*3))"))             # 9
```