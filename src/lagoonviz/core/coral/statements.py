# SPDX-License-Identifier: GPL-3.0-or-later
# Architect: Hans Bihs
"""coral.txt as CORAL reads it, line by line, and edited without losing anything
(no Qt).

CORAL reads one item per line ('#' starts a comment, a line ending in '\\'
continues on the next); the words after the keyword are key-value pairs it finds
by searching for the key from the third word of a named item (the second is its
name), else from the second (``io/coral_input.cpp``). :func:`parse` splits a file
into :class:`Item` s, each with its physical lines as they were and its words;
an item that is not changed is written back as it was, comments and all. The
options are read and changed in place through the catalog
(:mod:`.keywords`): a changed value replaces the words it had, a new option goes
to the end of the line, and words the catalog does not know stay where they are::

    items = parse(text)
    item = items[3]
    item.keyword, item.name, item.option("mass")        # ['1000']
    item = item.with_option("mass", ["1200"])
    text = write(items)
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from lagoonviz.core.coral.keywords import KEYWORDS, MESHES, Keyword, Opt

WIDTH = 100


_KEYS: dict[str, set[str]] = {}
_SAID: dict[str, set[str]] = {}
_KEY = re.compile(r"[\[(|]\s*([A-Za-z_][A-Za-z0-9_+-]*)\s*(?:<|\]|\[)")


def all_keys(keyword: str) -> set[str]:
    """The option keys of a keyword: the catalog's and the words before a value
    ('key <') or alone in brackets ('[flag]') in REEF3D's description of it."""
    if keyword not in _KEYS:
        from lagoonviz.core.coral.keyword_help import HELP

        found: set[str] = set()
        spec = KEYWORDS.get(keyword)
        if spec is not None:
            found |= {o.key for o in spec.opts}
            for opts in spec.variants.values():
                found |= {o.key for o in opts}
        for m in _KEY.finditer(HELP.get(keyword, "")):
            found.add(m.group(1))
        found.discard(keyword)
        _KEYS[keyword] = found
    return _KEYS[keyword]


def said_of(keyword: str) -> set[str]:
    """All the words of REEF3D's description of a keyword."""
    if keyword not in _SAID:
        from lagoonviz.core.coral.keyword_help import HELP

        text = HELP.get(keyword, "")
        if keyword == "line_type":  # (a line takes its type's keys, and the other way round)
            text += HELP.get("mooring", "")
        _SAID[keyword] = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text))
    return _SAID[keyword]


def number(word: str) -> bool:
    try:
        float(word)
    except ValueError:
        return False
    return True


@dataclass
class Item:
    """One item of coral.txt (or a run of comment and blank lines: no words)."""

    words: list[str]
    #: the physical lines as they were in the file (None: made or changed here)
    raw: list[str] | None = None
    #: the comments of those lines (kept when the item is written anew)
    comment: str = ""
    #: the first physical line (1-based) in the file it was read from
    line: int = 0

    @property
    def keyword(self) -> str:
        return self.words[0] if self.words else ""

    @property
    def spec(self) -> Keyword | None:
        return KEYWORDS.get(self.keyword)

    @property
    def name(self) -> str:
        """The second word (a named item's name, else what it refers to)."""
        return self.words[1] if len(self.words) > 1 else ""

    @property
    def variant(self) -> str:
        spec = self.spec
        return spec.variant(self.words) if spec else ""

    def options(self) -> list[Opt]:
        spec = self.spec
        return spec.options(self.variant) if spec else []

    def keys(self) -> set[str]:
        """The keys of the keyword: the catalog's and those of REEF3D's description."""
        return all_keys(self.keyword)

    @property
    def first_key(self) -> int:
        spec = self.spec
        return spec.first_key if spec else 1

    # ------------------------------------------------------------ reading
    def find(self, key: str) -> int:
        """The index of the key, as CORAL finds it (-1: not there)."""
        for i in range(self.first_key, len(self.words)):
            if self.words[i] == key:
                return i
        return -1

    def span(self, opt: Opt) -> tuple[int, int] | None:
        """Where an option's key and values are: [start, end) of the words."""
        i = self.find(opt.key)
        return None if i < 0 else self._span(opt, i)

    def spans(self, opt: Opt) -> list[tuple[int, int]]:
        """All the places of an option that may be given again (``repeat``)."""
        first = self.span(opt)
        if first is None:
            return []
        found = [first]
        while opt.repeat:
            after = found[-1][1]
            if opt.key not in self.words[after:]:
                break
            found.append(self._span(opt, self.words.index(opt.key, after)))
        return found

    def _span(self, opt: Opt, i: int) -> tuple[int, int]:
        w = self.words
        n = len(w)
        if opt.arity >= 0:
            return i, min(n, i + 1 + opt.arity)
        j = i + 1
        if opt.kind == "nums":
            while j < n and (opt.count == 0 or j - i - 1 < opt.count) and number(w[j]):
                j += 1
        elif opt.kind == "counted":
            try:
                count = int(float(w[j])) if j < n else 0
            except ValueError:
                count = 0
            j = min(n, j + 1 + max(count, 0))
        elif opt.kind == "mesh":
            # a mesh file, or an analytic mesh and its numbers
            if j < n:
                j = j + 1 + MESHES.get(w[j], 0)
            j = min(j, n)
        elif opt.kind == "end":
            # a body and a point (four words), or a mooring point (one)
            if j < n:
                j = j + 4 if j + 3 < n and all(number(x) for x in w[j + 1 : j + 4]) else j + 1
            j = min(j, n)
        elif opt.kind in ("place", "named"):  # a name, and the numbers (or *) after it
            j = min(n, j + 1)
            while j < n and (w[j] == "*" or number(w[j])):
                j += 1
        else:  # words, bodies, members: up to the next key
            keys = self.keys()
            limit = opt.count if opt.kind == "words" and opt.count > 0 else n
            if opt.kind in ("bodies", "members", "shells") and j < n:
                j += 1  # (the first is a name, also one that reads like a key: a body "box")
            while j < n and w[j] not in keys and j - i - 1 < limit:
                j += 1
        return i, j

    def option(self, key: str) -> list[str] | None:
        """An option's values (a flag: []; None: not there)."""
        opt = self.opt(key)
        if opt is None:
            i = self.find(key)
            return None if i < 0 else self.words[i + 1 : i + 2]
        found = self.span(opt)
        if found is None:
            return None
        return self.words[found[0] + 1 : found[1]]

    def opt(self, key: str) -> Opt | None:
        for o in self.options():
            if o.key == key:
                return o
        return None

    def position(self, index: int) -> str:
        return self.words[index] if index < len(self.words) else ""

    def covered(self) -> set[int]:
        """The words the catalog explains: the keyword, the name, the places, the
        options and their values."""
        spec = self.spec
        if spec is None:
            return set(range(len(self.words)))
        found = {0}
        if spec.defines is not None or spec.first_key == 2:
            found.add(1)
        if spec.variants and self.variant:
            found.add(spec.variant_at)
        for p in spec.places(self.variant):
            if p.index < len(self.words):
                found.add(p.index)
        for o in self.options():
            for s in self.spans(o):
                found.update(range(*s))
        return found

    def more(self) -> list[str]:
        """The words the catalog does not explain (kept as they are)."""
        cover = self.covered()
        return [w for i, w in enumerate(self.words) if i not in cover]

    def strange(self) -> list[str]:
        """The words that are neither explained by the catalog nor a key of REEF3D's
        description, its value, or a number: most likely typos."""
        cover, keys, found = self.covered(), self.keys(), []
        after_key = False
        for i, word in enumerate(self.words):
            if i in cover:
                after_key = False
            elif word in keys:
                after_key = True
            else:
                said = said_of(self.keyword)  # (bend_stiffener_p2: bend_stiffener_p<i>)
                known = word == "*" or number(word) or word in said
                known = known or word.rstrip("0123456789") in said
                if not after_key and not known:
                    found.append(word)
                after_key = after_key and number(word)
        return found

    # ------------------------------------------------------------ changing
    def _new(self, words: list[str]) -> Item:
        return Item(list(words), None, self.comment, self.line)

    def with_option(self, key: str, values: list[str] | None) -> Item:
        """The item with the option's values (None removes it; [] a flag)."""
        opt = self.opt(key) or Opt(key, key, "word")
        found = self.span(opt)
        words = list(self.words)
        if found is not None:
            start, end = found
            new = [] if values is None else [key, *values]
            words[start:end] = new
        elif values is not None:
            words += [key, *values]
        else:
            return self
        return self._new(words)

    def with_position(self, index: int, value: str) -> Item:
        words = list(self.words)
        while len(words) <= index:
            words.append("0")
        words[index] = value
        return self._new(words)

    def with_more(self, more: list[str]) -> Item:
        """The item with other words for those the catalog does not explain, where
        those stand: CORAL reads many of them with the key before them."""
        cover = self.covered()
        at = [i for i in range(len(self.words)) if i not in cover]
        words = list(self.words)
        if len(more) == len(at):
            for i, word in zip(at, more, strict=True):
                words[i] = word
        elif not at:
            words += more
        elif at[-1] - at[0] + 1 == len(at):  # one run of them
            words[at[0] : at[-1] + 1] = more
        else:
            raise ValueError(
                "these words stand at several places of the line: change them in 'As text'"
            )
        return self._new(words)

    def with_words(self, words: list[str]) -> Item:
        return self._new(words)

    # ------------------------------------------------------------ writing
    def lines(self) -> list[str]:
        if self.raw is not None:
            return list(self.raw)
        if not self.words:
            return [f"# {self.comment}"] if self.comment else [""]
        out, current = [], ""
        for w in self.words:
            if current and len(current) + 1 + len(w) > WIDTH - 2:
                out.append(current + " \\")
                current = "    " + w
            else:
                current = f"{current} {w}" if current else w
        out.append(current)
        if self.comment:
            out[-1] += f"  # {self.comment}"
        return out


def parse(text: str) -> list[Item]:
    """The items of a coral.txt (runs of comments and blank lines as items without
    words)."""
    items: list[Item] = []
    raw: list[str] = []
    words: list[str] = []
    comments: list[str] = []
    start = 0
    lines = text.splitlines()
    for number_, line in enumerate(lines, 1):
        if not raw:
            start = number_
        raw.append(line)
        body, hash_, rest = line.partition("#")
        if hash_:
            comments.append(rest.strip())
        body = body.rstrip(" \t\r")
        cont = body.endswith("\\")
        if cont:
            body = body[:-1]
        words += body.split()
        if cont:
            continue
        if words:
            items.append(Item(words, raw, " ".join(c for c in comments if c), start))
        elif items and not items[-1].words and items[-1].raw is not None:
            items[-1].raw += raw  # comments and blank lines run together
        else:
            items.append(Item([], raw, "", start))
        raw, words, comments = [], [], []
    if raw:  # a continuation at the end of the file
        items.append(Item(words, raw, " ".join(comments), start))
    return items


def write(items: list[Item]) -> str:
    out: list[str] = []
    for item in items:
        out += item.lines()
    return "\n".join(out) + "\n"


@dataclass
class Reference:
    """A word of an item that names another object: where, and of what kind."""

    index: int
    kind: str
    name: str


def references(item: Item) -> list[Reference]:
    """The words of an item that name other objects (bodies, sections, ...)."""
    spec = item.spec
    if spec is None:
        return []
    found: list[Reference] = []
    w = item.words
    for p in spec.places(item.variant):
        if p.kind in _REFS and p.index < len(w):
            found.append(Reference(p.index, p.kind, w[p.index]))
    for o in item.options():
        if o.kind not in _REFS:
            continue
        for start, end in item.spans(o):
            if o.kind in _SEVERAL:
                found += [Reference(i, _SEVERAL[o.kind], w[i]) for i in range(start + 1, end)]
            elif o.kind == "end":
                if start + 1 < end:
                    kind = "body" if end - start == 5 else "point"
                    found.append(Reference(start + 1, kind, w[start + 1]))
            elif start + 1 < end:
                kind = "body" if o.kind == "place" else o.kind
                found.append(Reference(start + 1, kind, w[start + 1]))
    return found


_REFS = {"body", "joint", "section", "member", "line_type", "soil", "rotor", "modal", "point",
         "bodies", "members", "end", "shell", "shells", "line", "place"}  # fmt: skip
#: the kinds of several names -> what each of them is
_SEVERAL = {"bodies": "body", "members": "member", "shells": "shell"}


@dataclass
class Defined:
    """The objects a file defines: kind -> name -> item index."""

    names: dict[str, dict[str, int]] = field(default_factory=dict)

    def add(self, kind: str, name: str, index: int) -> None:
        self.names.setdefault(kind, {})[name] = index

    def get(self, kind: str) -> dict[str, int]:
        return self.names.get(kind, {})
