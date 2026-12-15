```python
import re

# Tokenizer --------------------------------------------------------------
_TOKEN_RE = re.compile(r"""
    \s*                          # skip leading whitespace
    (?:
          (?P<num>\d+)          # integer literal
        | (?P<lparen>\()        # open parenthesis
        | (?P<rparen>\))        # close parenthesis
        | (?P<op>[+\-*/])       # arithmetic operator (incl. unary +/-)
    )
""", re.VERBOSE)


def _tokenize(s):
    """Turn the expression string into a list of (kind, value) tokens."""
    tokens, pos, n = [], 0, len(s)
    while pos < n:
        m = _TOKEN_RE.match(s, pos)
        if m is None:
            raise ValueError(
                "invalid character %r at position %d" % (s[pos], pos)
            )
        pos = m.end()
        if m.group('num'):
            tokens.append(('num', int(m.group('num'))))
        elif m.group('lparen'):
            tokens.append(('lparen', None))
        elif m.group('rparen'):
            tokens.append(('rparen', None))
        else:
            tokens.append(('op', m.group('op')))
    return tokens


# Division that truncates toward zero (like C, not like Python's floor) ---
def _div_trunc(a, b):
    if b == 0:
        raise ZeroDivisionError("division by zero")
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


# Recursive descent parser ------------------------------------------------
def calc(s):
    """
    Evaluate an arithmetic expression string.

    Supported: non-negative integers, + - * /, parentheses, unary minus
    and arbitrary whitespace.  '/' is integer division truncating toward
    zero, i.e. -7 / 2 == -3.

    >>> calc(' 2 + 3 * (4 - 1) ')
    11
    >>> calc('-7 / 2')
    -3
    >>> calc('3 - -2')
    5
    """
    tokens = _tokenize(s)
    if not tokens:
        raise ValueError("empty expression")

    idx = 0  # index of the next token to consume

    def peek():
        return tokens[idx] if idx < len(tokens) else None

    def match(kind, value=None):
        """Consume the next token if it matches, otherwise return None."""
        nonlocal idx
        tok = peek()
        if tok is not None and tok[0] == kind and (value is None or tok[1] == value):
            idx += 1
            return True
        return False

    def parse_expr():
        # expression := term (('+' | '-') term)*
        value = parse_term()
        while True:
            if match('op', '+'):
                value += parse_term()
            elif match('op', '-'):
                value -= parse_term()
            else:
                break
        return value

    def parse_term():
        # term := unary (('*' | '/') unary)*
        value = parse_unary()
        while True:
            if match('op', '*'):
                value *= parse_unary()
            elif match('op', '/'):
                value = _div_trunc(value, parse_unary())
            else:
                break
        return value

    def parse_unary():
        # unary := ('+' | '-') unary | primary
        if match('op', '-'):
            return -parse_unary()
        if match('op', '+'):
            return parse_unary()
        return parse_primary()

    def parse_primary():
        # primary := NUMBER | '(' expression ')'
        if match('num'):
            return tokens[idx - 1][1]
        if match('lparen'):
            value = parse_expr()
            if not match('rparen'):
                raise ValueError("missing ')'")
            return value
        tok = peek()
        if tok is None:
            raise ValueError("unexpected end of expression")
        raise ValueError("unexpected token %r" % (tok,))

    result = parse_expr()
    if idx != len(tokens):
        raise ValueError("unexpected trailing tokens: %r" % (tokens[idx:],))
    return result


if __name__ == "__main__":
    for expr in ["3 + 4", " 2*(3 + 5) ", "-3 * -2", "7 / 2", "-7 / 2",
                 "3 - - -2", "(1 + (2 - 3)) * 4", "100 / 7 / 2"]:
        print("%-22s = %d" % (expr, calc(expr)))
```