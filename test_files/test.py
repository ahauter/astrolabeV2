"""Exercise Python-specific tree-sitter nodes for the astrolabe analyzer."""
from __future__ import annotations

import math as m
import os, sys
from collections import defaultdict
from typing import Any, Iterable
from .. import sibling  # relative import
from .base import CoreThing as CT

counter = 0

VERSION: str = "0.1.0"
MAX_ITEMS = 1 << 10


# ---------- type aliases / PEP 695 generics ----------

type Coords = tuple[float, float]  # type_alias_statement
Vector = list[int]


def identity[T](x: T) -> T:  # generic function syntax
    return x


class Box[T]:  # generic class syntax
    def __init__(self, value: T) -> None:
        self.value = value


# ---------- decorator ----------

def logged(fn):
    def wrapper(*args, **kwargs):
        print(f"calling {fn.__name__}")
        return fn(*args, **kwargs)
    return wrapper


# ---------- the shared function set ----------

def fib(n: int) -> int:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)


def max_of(a, b):
    return a if a > b else b  # conditional_expression


def sum_to(n):
    total = 0
    for i in range(1, n + 1):
        total += i
    else:  # for-else clause
        total = total or 0
    return total


def is_even(n):
    return not n % 2  # not_operator


def greet(name, *, punct="!", upper=False):  # keyword-only + typed defaults
    msg = f"hello, {name.title()}{punct}"  # interpolation in f-string
    return msg.upper() if upper else msg


def count_vowels(s):
    return sum(1 for ch in s.lower() if ch in "aeiou")  # generator expression


def factorial(n):
    if n == 0:
        return 1
    return n * factorial(n - 1)


def dot_product(xs, ys):
    return sum(x * y for x, y in zip(xs, ys))


# ---------- walrus, chained comparison, augmented assign ----------

def walrus_demo(values: Iterable[float]):
    results = []
    if (total := sum(values)) > 100 and 0 < total <= 200:  # named_expression, comparison chain
        results.append(total // 3)
        results.append(total ** 2)
        results.append(-total)
        results.append(~total)
    first, *middle, last = [1, 2, 3, 4]  # starred assignment
    a = b = c = 0  # multiple assignment
    a += 1
    a -= 1
    a *= 2
    a //= 1
    a %= 5
    a **= 2
    a <<= 1
    a >>= 1
    a |= 0b1010
    a &= 0b0101
    a ^= 1
    cont = 1 + \
        2  # line continuation
    joined = ("abc" "def")  # concatenated strings
    return results, first, middle, last, b, c, cont, joined


# ---------- match statement covering every pattern kind ----------

class Point:
    __match_args__ = ("x", "y")

    def __init__(self, x=0, y=0):
        self.x, self.y = x, y


def describe(obj):
    match obj:
        case 0 | None | True:  # union_pattern + literals
            return "special literal"
        case [first, *rest]:  # list_pattern with star
            return ("sequence", first, rest)
        case {"key": value, **extra}:  # mapping pattern with wildcards
            return ("mapping", value, extra)
        case Point(x=0, y=0):  # class_pattern with keywords
            return "origin"
        case Point(x=x) if x > 10:  # guard
            return f"far point at {x}"
        case (str() | bytes()) as data:  # as_pattern
            return ("buffer", data)
        case _ if len(obj) == 3:  # wildcard with guard
            return "length three"
        case _:
            return "other"


# ---------- classes: slots, dunders, classmethod, staticmethod, property ----------

class Vector2D:
    __slots__ = ("x", "y")

    def __init__(self, x: float = 0, y: float = 0) -> None:
        self.x, self.y = x, y

    def __repr__(self) -> str:
        return f"Vector2D({self.x:.2f}, {self.y:.2f})"  # format_specifier

    def __add__(self, other: Vector2D) -> Vector2D:
        return Vector2D(self.x + other.x, self.y + other.y)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Vector2D) and (self.x, self.y) == (other.x, other.y)

    def __iter__(self):
        yield self.x
        yield self.y  # yield in generator

    @classmethod
    def from_dict(cls, d):
        return cls(**d)  # dictionary_splat in call

    @staticmethod
    def zero():
        return Vector2D(0, 0)

    @property
    def norm(self) -> float:
        return m.sqrt(self.x ** 2 + self.y ** 2)

    @logged
    def shout(self):
        return repr(self).upper()


# ---------- exceptions ----------

def risky(n):
    table = {1: "one"}
    try:
        value = table[n]
    except KeyError as exc:  # raise ... from
        raise ValueError(f"bad key: {n}") from exc
    except (TypeError, IndexError):
        pass
    else:
        assert value is not None, "value must exist"  # assert_statement
    finally:
        print("always runs")
    return value


def raise_demo():
    try:
        risky(2)
    except Exception:
        raise  # bare raise
    raise KeyboardInterrupt("interrupt")


# ---------- global / nonlocal ----------

def bump():
    global counter
    counter += 1

    def deeper():
        local = counter

        def deepest():
            nonlocal local  # nonlocal_statement
            local += 1
            return local
        return deepest()
    return deeper()


# ---------- lambda, del, slice, Ellipsis, pass ----------

stub = lambda *args, **kwargs: ...  # lambda + ellipsis


def deletion_demo():
    items = [1, 2, 3, 4, 5]
    obj = Point(1, 2)
    matrix = [[1, 2, 3], [4, 5, 6]]
    sliced = items[1:4:2]  # slice with step
    reversed_ = items[::-1]
    block = matrix[0:1, 1:2]  # extended subscript tuple
    del items[0]
    del obj.x
    del sliced, reversed_, block
    return items


def with_demo(path):
    with open(path) as fh, open(path + ".bak", "w") as out:  # multiple with_items
        data = fh.read()
        out.write(data)
    attributes = {1: "a"}
    copied = {**attributes, 2: "b"}  # dictionary splat
    numbers = {3, 4} | {5}  # set literal
    squares = {x * x for x in range(10) if x % 2}  # set comprehension
    table = {k: v for k, v in "ab"}  # dict comprehension
    nested = [[c for c in row] for row in ["ab", "cd"]]  # nested list comprehension
    return copied, numbers, squares, table, nested


# ---------- comprehensions with ternary / splat patterns ----------

def splat_pattern_demo(seqs):
    [*head, tail] = seqs[0]  # list_splat_pattern in assignment
    match seqs[1]:
        case {**rest}:  # dictionary_splat_pattern
            return head, tail, rest
    return head, tail, {}


# ---------- async ----------

async def stream(urls):
    for url in urls:
        yield url
        await asyncio_sleep(url)


async def asyncio_sleep(token):
    pass


async def fetch_all(urls):
    results = []
    async for u in stream(urls):  # async for
        async with SessionContext() as session:  # async with
            results.append(await session.get(u))
    return results


class SessionContext:
    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return exc_type is None

    async def get(self, u):
        return f"response for {u}"


def union_annotations(x: int | str | None) -> dict[str, Any]:
    return {"value": x, "raw": b"bytes", "uni": u"unicode", "rb": rb"raw\bytes"}
