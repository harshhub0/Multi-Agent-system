"""Small, explicit tools with bounded inputs and failure-safe outputs."""
import ast
import json
import os
import subprocess
import sqlite3
import sys
from pathlib import Path

from langchain_core.tools import tool

DB_PATH = Path(os.getenv("DATABASE_PATH", "./data/demo.db"))


def _connection() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE IF NOT EXISTS products (id INTEGER PRIMARY KEY, name TEXT, category TEXT, price REAL, stock INTEGER)")
    if conn.execute("SELECT COUNT(*) FROM products").fetchone()[0] == 0:
        conn.executemany("INSERT INTO products(name,category,price,stock) VALUES(?,?,?,?)", [("Notebook", "Stationery", 4.5, 120), ("Pen", "Stationery", 1.2, 300), ("Desk lamp", "Office", 24.0, 18)])
    return conn


@tool
def sql_query(query: str) -> str:
    """Run one read-only SELECT query on the demo products database."""
    q = query.strip().rstrip(";")
    if not q.lower().startswith("select") or any(x in q for x in (";", "--", "/*")):
        return "Error: only a single read-only SELECT statement is allowed."
    try:
        rows = _connection().execute(q).fetchmany(50)
        return json.dumps([dict(row) for row in rows], default=str)
    except sqlite3.Error as e:
        return f"SQL error: {e}"


CODE_TIMEOUT_SECONDS = 5
CODE_OUTPUT_LIMIT = 16_384
CODE_INPUT_LIMIT = 8_192
_SAFE_CALLS = {"print", "range", "enumerate", "len", "sum", "min", "max", "abs", "round", "sorted", "all", "any", "int", "float", "str", "bool", "list", "tuple", "dict", "set", "zip", "reversed"}
_ALLOWED_NODES = (ast.Module, ast.Expr, ast.Assign, ast.AnnAssign, ast.AugAssign, ast.If, ast.While, ast.For, ast.Break, ast.Continue, ast.Pass, ast.Name, ast.Constant, ast.Call, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.Subscript, ast.Slice, ast.Load, ast.Store, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.USub, ast.UAdd, ast.Not, ast.And, ast.Or, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn)


def _validate_code(source: str) -> ast.Module:
    if len(source.encode("utf-8")) > CODE_INPUT_LIMIT:
        raise ValueError(f"Code exceeds {CODE_INPUT_LIMIT} byte limit")
    tree = ast.parse(source, mode="exec")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED_NODES):
            raise ValueError(f"Blocked syntax: {type(node).__name__}")
        if isinstance(node, ast.Name):
            if node.id.startswith("__"):
                raise ValueError("Dunder names are blocked")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_CALLS:
                raise ValueError("Only approved built-in functions may be called")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            left, right = node.left, node.right
            if isinstance(left, ast.Constant) and isinstance(left.value, str) and isinstance(right, ast.Constant) and isinstance(right.value, int) and right.value > CODE_OUTPUT_LIMIT:
                raise ValueError("String repetition exceeds output limit")
            if isinstance(right, ast.Constant) and isinstance(right.value, str) and isinstance(left, ast.Constant) and isinstance(left.value, int) and left.value > CODE_OUTPUT_LIMIT:
                raise ValueError("String repetition exceeds output limit")
    # Preserve convenient calculator behavior: display a final bare expression.
    if tree.body and isinstance(tree.body[-1], ast.Expr) and not isinstance(tree.body[-1].value, ast.Call):
        last = tree.body[-1]
        tree.body[-1] = ast.Expr(value=ast.Call(func=ast.Name(id="print", ctx=ast.Load()), args=[last.value], keywords=[]))
        ast.fix_missing_locations(tree)
    return tree


_CHILD_RUNNER = r'''import sys
class LimitReached(Exception): pass
class LimitedWriter:
    def __init__(self, target, limit): self.target, self.limit, self.used = target, limit, 0
    def write(self, value):
        value = str(value); size = len(value.encode("utf-8")) + (value.count("\n") if sys.platform == "win32" else 0)
        if self.used + size > self.limit: raise LimitReached()
        self.used += size; return self.target.write(value)
    def flush(self): self.target.flush()
real = sys.stdout
limited = LimitedWriter(real, int(sys.argv[1]))
sys.stdout = limited; sys.stderr = limited
import builtins
names = "print range enumerate len sum min max abs round sorted all any int float str bool list tuple dict set zip reversed".split()
safe = {name: getattr(builtins, name) for name in names}
namespace = {"__builtins__": safe}
try:
    source = sys.stdin.read()
    exec(compile(source, "<sandbox>", "exec"), namespace, namespace)
except LimitReached:
    real.write("[output limit exceeded]\n")
except BaseException as error:
    try: limited.write("Execution error: " + type(error).__name__ + ": " + str(error) + "\n")
    except LimitReached: real.write("[output limit exceeded]\n")
'''


@tool
def run_python(code: str) -> str:
    """Run restricted Python code in a child process with a 5-second timeout and bounded output."""
    try:
        tree = _validate_code(code)
        safe_code = compile(tree, "<sandbox>", "exec")
        # Send validated code only; no API key or parent environment is inherited.
        child_env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP") if k in os.environ}
        process = subprocess.Popen([sys.executable, "-I", "-S", "-c", _CHILD_RUNNER, str(CODE_OUTPUT_LIMIT)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=child_env)
        try:
            output, _ = process.communicate(ast.unparse(tree).encode("utf-8"), timeout=CODE_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            return f"Execution timed out after {CODE_TIMEOUT_SECONDS} seconds"
        return output.decode("utf-8", errors="replace")
    except (ValueError, SyntaxError, UnicodeError, OSError) as e:
        return f"Execution error: {e}"


@tool
def web_search(query: str) -> str:
    """Search the web for recent information using DuckDuckGo."""
    try:
        from langchain_community.tools import DuckDuckGoSearchRun
        return DuckDuckGoSearchRun().run(query[:300])[:5000]
    except Exception as e:
        return f"Web search unavailable: {type(e).__name__}: {e}"

