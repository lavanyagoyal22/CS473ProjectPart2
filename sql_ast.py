"""Shared SQL AST utilities for Approach 1 (options A, B, C).

Pipeline for one (q, r) pair:
  1. clean_sql()  - strip non-SQL prose before the first SELECT/WITH, keep the first statement.
  2. parse_sql()  - SQLGlot parse with the SQLite dialect (both course DBs are SQLite).
  3. ast_edits()  - SQLGlot's ChangeDistiller diff (sqlglot.diff) -> edit script of
                    Insert / Remove / Update / Move operations (Keep is ignored).
                    Each edit is annotated with:
                      * node labels at two granularities (node type; type+identifier name)
                      * the SQL clause it belongs to (select/from/join/where/group/...)
                      * whether it is the root of an inserted/removed subtree
  4. token_edits() - fallback when either query fails to parse: SQL token-level
                     edit script (SQLGlot tokenizer + difflib), which works on broken SQL.

Edit-direction convention (q = student query, r = repaired query):
  Insert = node present in r but missing from q   ("missing" component)
  Remove = node present in q but not in r          ("extra" component)
  Update = node relabelled (e.g. > -> >=, column a -> b)
  Move   = node matched but in a different position
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.diff import Insert, Keep, Move, Remove, Update, diff

DIALECT = "sqlite"
SQLGLOT_VERSION = sqlglot.__version__

_SQL_START = re.compile(r"(?is)\b(select|with)\b")

# Clause categories used for option C and for explanations.
CLAUSES = ("select", "distinct", "from", "join", "where", "group", "having",
           "order", "limit", "setop", "other")
_ARG_TO_CLAUSE = {
    "expressions": "select", "distinct": "distinct", "from": "from", "from_": "from",
    "joins": "join", "laterals": "join", "where": "where", "group": "group",
    "having": "having", "order": "order", "limit": "limit", "offset": "limit",
}
KINDS = ("insert", "remove", "update", "move")


# --------------------------------------------------------------------------- parsing
def clean_sql(text: str) -> str:
    """Minimal cleanup only (canonicalization is not a project focus)."""
    text = (text or "").replace("\r\n", "\n").strip()
    # Drop leading prose such as "Edited Student SQL:" that precedes the query.
    stripped = re.sub(r"^(\s*(--[^\n]*\n|/\*.*?\*/))*", "", text, flags=re.S).lstrip()
    if stripped and not re.match(r"(?is)^(select|with|\()", stripped):
        m = _SQL_START.search(stripped)
        if m:
            text = stripped[m.start():]
    return text


def parse_sql(text: str):
    """Return the first parsed statement, or None if SQLGlot cannot parse it."""
    try:
        statements = sqlglot.parse(clean_sql(text), read=DIALECT)
    except Exception:
        return None
    for stmt in statements:
        if stmt is not None and not isinstance(stmt, exp.Semicolon):
            return stmt
    return None


def canonicalize(tree):
    """Light canonicalization (optional, chosen by CV):
    * table aliases are replaced by the table they stand for (A.salary -> agent.salary),
      because renaming an alias is not a grading error but changes many Column nodes;
    * identifiers are lower-cased and unquoted ([order] / "order" / `order` are equal).
    Derived-table (subquery) aliases are left untouched. No query rewriting is done."""
    tree = tree.copy()
    alias_map = {}
    for t in tree.find_all(exp.Table):
        if t.alias and t.name:
            alias_map[t.alias.lower()] = t.name.lower()
    for t in tree.find_all(exp.Table):
        if t.args.get("alias") is not None and t.alias.lower() in alias_map:
            t.set("alias", None)
    for c in tree.find_all(exp.Column):
        if c.table and c.table.lower() in alias_map:
            c.set("table", exp.to_identifier(alias_map[c.table.lower()]))
    for i in tree.find_all(exp.Identifier):
        i.set("this", str(i.this).lower())
        i.set("quoted", False)
    return tree


# --------------------------------------------------------------------------- labels
def node_name(node) -> str | None:
    """Identifier-like name of a node (lower-cased), if any."""
    if isinstance(node, exp.Identifier):
        return str(node.this).lower()
    if isinstance(node, (exp.Column, exp.Table, exp.TableAlias, exp.Alias)):
        name = node.alias_or_name if isinstance(node, exp.Alias) else node.name
        return str(name).lower() if name else None
    if isinstance(node, exp.Anonymous):
        return str(node.this).lower()
    return None


def node_label(node, granularity: str = "name") -> str:
    """Label for IDF weighting.

    granularity='type'  -> 'Column', 'Join', 'Count', 'GT', ...
    granularity='name'  -> identifiers keep their name ('Column:salary', 'Table:agent');
                           literals keep only their kind ('Literal:str'), because the
                           specific constant value is almost never seen twice.
    """
    t = type(node).__name__
    if granularity == "type":
        return t
    if isinstance(node, exp.Literal):
        return "Literal:" + ("str" if node.is_string else "num")
    if isinstance(node, exp.Join):
        parts = [str(node.args.get(k) or "").lower() for k in ("method", "side", "kind")]
        parts = [p for p in parts if p]
        return "Join:" + ("_".join(parts) if parts else "inner")
    name = node_name(node)
    return f"{t}:{name}" if name else t


def tree_labels(tree, granularity: str = "name") -> list[str]:
    return [node_label(n, granularity) for n in tree.walk()] if tree is not None else []


def clause_of(node) -> str:
    """SQL clause (relative to the nearest enclosing SELECT) that a node belongs to."""
    if isinstance(node, (exp.Union, exp.Intersect, exp.Except)):
        return "setop"
    child, parent = node, node.parent
    while parent is not None:
        if isinstance(parent, exp.Select):
            return _ARG_TO_CLAUSE.get(child.arg_key, "other")
        if isinstance(parent, (exp.Union, exp.Intersect, exp.Except)) and not isinstance(child, exp.Select):
            return "setop"
        child, parent = parent, parent.parent
    return "other"


def depth_of(node) -> int:
    """Number of enclosing subqueries (0 = outer query)."""
    d, p = 0, node.parent
    while p is not None:
        if isinstance(p, exp.Subquery):
            d += 1
        p = p.parent
    return d


# --------------------------------------------------------------------------- edits
@dataclass
class Edit:
    kind: str                 # insert / remove / update / move
    type_label: str           # node type of the affected node
    name_label: str           # type+name label of the affected node
    clause: str
    is_root: bool = True      # False if a parent node is affected by the same insert/remove
    subtree_size: int = 1
    target_type_label: str | None = None   # for update
    target_name_label: str | None = None
    sql: str = ""             # short SQL snippet for explanations
    depth: int = 0


@dataclass
class PairAnalysis:
    parsed: bool
    edits: list = field(default_factory=list)
    q_size: int = 0
    r_size: int = 0
    q_labels: dict = field(default_factory=dict)   # granularity -> list[str]
    r_labels: dict = field(default_factory=dict)
    token_ops: dict = field(default_factory=dict)  # fallback: insert/remove/update token counts
    q_tokens: int = 0
    r_tokens: int = 0
    error: str = ""


def _snippet(node, n=60):
    try:
        s = node.sql(dialect=DIALECT)
    except Exception:
        s = type(node).__name__
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 3] + "..."


def ast_edits(q_tree, r_tree) -> list[Edit]:
    script = [e for e in diff(q_tree, r_tree) if not isinstance(e, Keep)]
    inserted = {id(e.expression) for e in script if isinstance(e, Insert)}
    removed = {id(e.expression) for e in script if isinstance(e, Remove)}
    edits = []
    for e in script:
        if isinstance(e, Insert):
            n = e.expression
            root = not (n.parent is not None and id(n.parent) in inserted)
            edits.append(Edit("insert", node_label(n, "type"), node_label(n, "name"),
                              clause_of(n), root, sum(1 for _ in n.walk()) if root else 1,
                              sql=_snippet(n), depth=depth_of(n)))
        elif isinstance(e, Remove):
            n = e.expression
            root = not (n.parent is not None and id(n.parent) in removed)
            edits.append(Edit("remove", node_label(n, "type"), node_label(n, "name"),
                              clause_of(n), root, sum(1 for _ in n.walk()) if root else 1,
                              sql=_snippet(n), depth=depth_of(n)))
        elif isinstance(e, Update):
            s, t = e.source, e.target
            edits.append(Edit("update", node_label(s, "type"), node_label(s, "name"),
                              clause_of(s), True, 1, node_label(t, "type"), node_label(t, "name"),
                              sql=f"{_snippet(s, 30)} -> {_snippet(t, 30)}", depth=depth_of(s)))
        elif isinstance(e, Move):
            s = e.source
            edits.append(Edit("move", node_label(s, "type"), node_label(s, "name"),
                              clause_of(s), True, 1, sql=_snippet(s), depth=depth_of(s)))
    return edits


# --------------------------------------------------------------------------- fallback
_TOKEN_RE = re.compile(r"'[^']*'|\"[^\"]*\"|`[^`]*`|\w+|<=|>=|<>|!=|\S")


def sql_tokens(text: str) -> list[str]:
    """SQL tokens; SQLGlot's tokenizer handles broken SQL, regex is a last resort."""
    text = clean_sql(text)
    try:
        toks = sqlglot.tokenize(text, read=DIALECT)
        out = []
        for t in toks:
            if t.token_type.name in ("VAR", "IDENTIFIER"):
                out.append(t.text.lower())
            elif t.token_type.name == "STRING":
                out.append("'" + t.text + "'")
            else:
                out.append(t.text.upper())
        return out
    except Exception:
        return [t.upper() if t.isalpha() else t for t in _TOKEN_RE.findall(text)]


def token_edits(q_text: str, r_text: str) -> dict:
    qt, rt = sql_tokens(q_text), sql_tokens(r_text)
    ops = {"insert": 0, "remove": 0, "update": 0}
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, qt, rt, autojunk=False).get_opcodes():
        if tag == "insert":
            ops["insert"] += j2 - j1
        elif tag == "delete":
            ops["remove"] += i2 - i1
        elif tag == "replace":
            common = min(i2 - i1, j2 - j1)
            ops["update"] += common
            ops["remove"] += (i2 - i1) - common
            ops["insert"] += (j2 - j1) - common
    return {"ops": ops, "q_tokens": len(qt), "r_tokens": len(rt)}


# --------------------------------------------------------------------------- main entry
def analyze_pair(q_text: str, r_text: str, canon: bool = False) -> PairAnalysis:
    """Everything the three Approach-1 models need for one (q, r) pair."""
    tok = token_edits(q_text, r_text)
    base = dict(token_ops=tok["ops"], q_tokens=tok["q_tokens"], r_tokens=tok["r_tokens"])
    q_tree, r_tree = parse_sql(q_text), parse_sql(r_text)
    if q_tree is None or r_tree is None:
        which = "q" if q_tree is None else "r"
        return PairAnalysis(parsed=False, error=f"{which} failed to parse", **base)
    try:
        if canon:
            q_tree, r_tree = canonicalize(q_tree), canonicalize(r_tree)
        edits = ast_edits(q_tree, r_tree)
    except Exception as exc:  # defensive: diff on unusual trees
        return PairAnalysis(parsed=False, error="diff failed: " + type(exc).__name__, **base)
    return PairAnalysis(
        parsed=True, edits=edits,
        q_size=sum(1 for _ in q_tree.walk()), r_size=sum(1 for _ in r_tree.walk()),
        q_labels={g: tree_labels(q_tree, g) for g in ("type", "name")},
        r_labels={g: tree_labels(r_tree, g) for g in ("type", "name")},
        **base)
