"""Small, explicit tools with bounded inputs and failure-safe outputs."""
import ast
import json
import math
import os
import operator
import subprocess
import sqlite3
import sys
from pathlib import Path
import uuid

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
    conn = None
    try:
        conn = _connection()
        rows = conn.execute(q).fetchmany(50)
        return json.dumps([dict(row) for row in rows], default=str)
    except sqlite3.Error as e:
        return f"SQL error: {e}"
    finally:
        if conn is not None:
            conn.close()


CODE_TIMEOUT_SECONDS = 5
CODE_OUTPUT_LIMIT = 16_384
CODE_INPUT_LIMIT = 8_192
DOCKER_SANDBOX_IMAGE = os.getenv("PYTHON_SANDBOX_IMAGE", "agent-system-python-sandbox:local")
DOCKER_SANDBOX_CPU_LIMIT = os.getenv("PYTHON_SANDBOX_CPUS", "0.5")
DOCKER_SANDBOX_MEMORY_LIMIT = os.getenv("PYTHON_SANDBOX_MEMORY", "128m")
PYTHON_SANDBOX_BACKEND = os.getenv("PYTHON_SANDBOX_BACKEND", "docker").lower()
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
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            right = node.right
            if isinstance(right, ast.Constant) and type(right.value) is int and abs(right.value) > 100:
                raise ValueError("Exponent must be between -100 and 100")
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


def _docker_client_env() -> dict[str, str]:
    allowed = ("SYSTEMROOT", "WINDIR", "PATH", "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP")
    return {key: os.environ[key] for key in allowed if key in os.environ}


def _ensure_docker_image() -> str | None:
    env = _docker_client_env()
    try:
        subprocess.run(["docker", "version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, timeout=10, check=True)
        inspect = subprocess.run(["docker", "image", "inspect", DOCKER_SANDBOX_IMAGE], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, timeout=10)
        if inspect.returncode == 0:
            return None
        dockerfile = Path(__file__).resolve().parent.parent / "Dockerfile.python-sandbox"
        if not dockerfile.exists():
            return f"Sandbox Dockerfile not found: {dockerfile}"
        build = subprocess.run(["docker", "build", "-f", str(dockerfile), "-t", DOCKER_SANDBOX_IMAGE, str(dockerfile.parent)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, timeout=300)
        if build.returncode != 0:
            return "Failed to build Python sandbox image: " + build.stdout.decode("utf-8", errors="replace").strip()
        return None
    except FileNotFoundError:
        return "Docker is not available. Install/start Docker Desktop and retry."
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"Docker sandbox unavailable: {exc}"


def _run_in_docker(source: str) -> str:
    setup_error = _ensure_docker_image()
    if setup_error:
        return f"Execution error: {setup_error}"

    container_name = f"astapi-python-{uuid.uuid4().hex}"
    command = [
        "docker", "run", "--rm", "--name", container_name,
        "--network", "none",
        "--read-only",
        "--tmpfs", "/tmp:rw,noexec,nosuid,nodev,size=16m,mode=1777",
        "--pids-limit", "64",
        "--memory", DOCKER_SANDBOX_MEMORY_LIMIT,
        "--cpus", DOCKER_SANDBOX_CPU_LIMIT,
        "--security-opt", "no-new-privileges",
        "--cap-drop", "ALL",
        "--user", "65532:65532",
        DOCKER_SANDBOX_IMAGE,
        "python", "-I", "-S", "-c", _CHILD_RUNNER, str(CODE_OUTPUT_LIMIT),
    ]
    env = _docker_client_env()
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
    try:
        output, _ = process.communicate(source.encode("utf-8"), timeout=CODE_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        subprocess.run(["docker", "kill", container_name], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, timeout=10)
        process.communicate()
        return f"Execution timed out after {CODE_TIMEOUT_SECONDS} seconds"
    if process.returncode != 0:
        text = output.decode("utf-8", errors="replace").strip()
        if text:
            return text
        return f"Execution error: Docker sandbox exited with status {process.returncode}"
    return output.decode("utf-8", errors="replace")


def _run_in_local_child(source: str) -> str:
    child_env = {k: os.environ[k] for k in ("SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP") if k in os.environ}
    process = subprocess.Popen([sys.executable, "-I", "-S", "-c", _CHILD_RUNNER, str(CODE_OUTPUT_LIMIT)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=child_env)
    try:
        output, _ = process.communicate(source.encode("utf-8"), timeout=CODE_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        return f"Execution timed out after {CODE_TIMEOUT_SECONDS} seconds"
    return output.decode("utf-8", errors="replace")


@tool
def run_python(code: str) -> str:
    """Run restricted Python code in an isolated Docker sandbox by default."""
    try:
        tree = _validate_code(code)
        safe_code = compile(tree, "<sandbox>", "exec")
        del safe_code
        source = ast.unparse(tree)
        if PYTHON_SANDBOX_BACKEND == "local":
            return _run_in_local_child(source)
        if PYTHON_SANDBOX_BACKEND == "docker":
            return _run_in_docker(source)
        return f"Execution error: Unsupported PYTHON_SANDBOX_BACKEND={PYTHON_SANDBOX_BACKEND}"
    except (ValueError, SyntaxError, UnicodeError, OSError) as e:
        return f"Execution error: {e}"


_CALCULATOR_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_CALCULATOR_COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


def _calculate(node: ast.AST):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _calculate(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and type(node.op) in _CALCULATOR_BINARY:
        left, right = _calculate(node.left), _calculate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent must be between -100 and 100")
        return _CALCULATOR_BINARY[type(node.op)](left, right)
    if isinstance(node, ast.Compare):
        left = _calculate(node.left)
        for op, comparator in zip(node.ops, node.comparators):
            right = _calculate(comparator)
            if type(op) not in _CALCULATOR_COMPARE or not _CALCULATOR_COMPARE[type(op)](left, right):
                return False
            left = right
        return True
    raise ValueError("Only numeric arithmetic and comparisons are allowed")


@tool
def calculator(expression: str) -> str:
    """Evaluate a numeric arithmetic or comparison expression without executing Python code."""
    try:
        if len(expression) > 512:
            return "Calculator error: expression is too long (512 character limit)."
        tree = ast.parse(expression, mode="eval")
        result = _calculate(tree.body)
        if type(result) is float and not math.isfinite(result):
            return "Calculator error: result is not finite."
        return str(result)
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, TypeError) as exc:
        return f"Calculator error: {exc}"


WEB_SEARCH_TIMEOUT_SECONDS = 10


def _ddgs_text(query: str):
    from ddgs import DDGS
    return DDGS(timeout=WEB_SEARCH_TIMEOUT_SECONDS).text(query, max_results=3)


@tool
def web_search(query: str) -> str:
    """Search current or external information and return up to three titles, snippets, and URLs."""
    try:
        results = _ddgs_text(query[:300])[:3]
        if not results:
            return "Web search returned no results. Try a more specific query."
        return "\n\n".join(
            f"{index}. {item.get('title', 'Untitled')}\nSnippet: {item.get('body', '')}\nURL: {item.get('href', '')}"
            for index, item in enumerate(results, start=1)
        )
    except Exception as e:
        if isinstance(e, (TimeoutError, subprocess.TimeoutExpired)) or type(e).__name__ == "TimeoutException":
            return f"Web search timed out after {WEB_SEARCH_TIMEOUT_SECONDS} seconds. Try again with a shorter query."
        return f"Web search failed ({type(e).__name__}): {e}"

