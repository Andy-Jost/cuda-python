# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check how tests create and use CUDA memory pools.

A pool created without ``max_size`` reserves an address-space window sized from
installed device memory rather than from what the test allocates, and the whole
cuda_core suite shares one process. Enough of those reservations exhaust the
address space, after which the rest of the session fails with
CUDA_ERROR_OUT_OF_MEMORY on a device with free physical memory.

A pool that a test creates and destroys must not do its work on the legacy
default stream. Free-threaded CI runs test bodies in several threads, and a
driver-only reproducer crashes or hangs inside the driver in most runs when
three or more threads each create, use and destroy a pool on that one shared
stream (#3350).

Three rules are enforced:

* cuda_core: ``DeviceMemoryResource`` / ``PinnedMemoryResource`` and their
  options classes must be given ``max_size``.
* cuda.bindings: a pool properties object (``MemPoolProps_v1``,
  ``CUmemPoolProps``, ``cudaMemPoolProps``) assigned to a name must have
  ``max_size`` / ``maxSize`` set in the same function (or at module level, for
  module-level code). Graph alloc-node ``params.poolProps`` is a field, not a
  constructor call, so it is not checked; that pool cannot be capped anyway.
* cuda_core: a function that creates a pool (``DeviceMemoryResource``,
  ``PinnedMemoryResource`` or ``ManagedMemoryResource`` called with options)
  must not name the default stream (``<expr>.default_stream``,
  ``default_stream()``, ``LEGACY_DEFAULT_STREAM``). Only a pool that the same
  function constructs is seen, not one from a fixture or a factory, so a clean
  result does not show that every test follows the rule. ``*args`` and
  ``**kwargs`` count as options. Child-process helpers
  (``helpers/*_children.py``) are skipped: each child has its own default
  stream.

Only ``.py`` files are checked. ``ast`` cannot parse Cython, so ``.pyx`` tests
(e.g. ``cuda_bindings_*/tests/cython``) are out of scope and must be capped by
hand.

See cuda_core/tests/AGENTS.md and cuda_bindings_13/AGENTS.md for the rules this
enforces.
"""

from __future__ import annotations

import argparse
import ast
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TREES = (
    ROOT / "cuda_core" / "tests",
    ROOT / "cuda_bindings_12" / "tests",
    ROOT / "cuda_bindings_13" / "tests",
)

# Managed pools cannot be right-sized: cuMemPoolCreate requires maxSize == 0 for
# managed pools, so ManagedMemoryResourceOptions has no max_size to set.
CAPPABLE_OPTIONS = frozenset({"DeviceMemoryResourceOptions", "PinnedMemoryResourceOptions"})
CAPPABLE_RESOURCES = frozenset({"DeviceMemoryResource", "PinnedMemoryResource"})

# Pool properties types of the cuda.bindings APIs; the size cap is a plain
# attribute, spelled ``max_size`` on the v2 types and ``maxSize`` on the others.
POOL_PROPS_TYPES = frozenset(
    {"MemPoolProps_v1", "CUmemPoolProps", "CUmemPoolProps_v1", "CUmemPoolProps_st", "cudaMemPoolProps"}
)
POOL_PROPS_CAP_ATTRIBUTES = frozenset({"max_size", "maxSize"})

OPT_OUT_MARKER = "uncapped-pool-ok"

# Any options argument makes a resource create a new pool, which the test then
# destroys; with none it wraps an existing pool that the test does not own.
POOL_RESOURCES = CAPPABLE_RESOURCES | {"ManagedMemoryResource"}
DEFAULT_STREAM_NAMES = frozenset({"default_stream", "LEGACY_DEFAULT_STREAM"})
# Each child process has its own default stream. Child code is recognized by
# its path, CHILD_HELPER_DIR/*CHILD_HELPER_SUFFIX.
CHILD_HELPER_DIR = "helpers"
CHILD_HELPER_SUFFIX = "_children.py"

DEFAULT_STREAM_MARKER = "default-stream-ok"

RULE_RESOURCE = "resource"
RULE_PROPS = "props"
RULE_STREAM = "stream"


class Violation(NamedTuple):
    rule: str
    message: str


def _callee_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _is_capped(node: ast.Call) -> bool:
    # ``**kwargs`` (arg is None) may carry max_size; do not guess.
    return any(kw.arg is None or kw.arg == "max_size" for kw in node.keywords)


def _dict_is_capped(node: ast.Dict) -> bool:
    for key in node.keys:
        if key is None:  # ``**other`` inside the literal
            return True
        if isinstance(key, ast.Constant) and key.value == "max_size":
            return True
    return False


def _opted_out(lines: list[str], node: ast.AST) -> bool:
    """True if the call, or the line above it, carries the opt-out marker."""
    start = max(node.lineno - 2, 0)  # -1 for 0-based, -1 more for a preceding comment
    end = getattr(node, "end_lineno", node.lineno)
    return any(OPT_OUT_MARKER in line for line in lines[start:end])


def _walk_scope(scope: ast.AST) -> Iterator[ast.AST]:
    """Yield ``scope``'s descendants in source order, not entering nested function/lambda/class bodies."""
    # Push children reversed so the leftmost (earliest) child pops first.
    pending = list(reversed(list(ast.iter_child_nodes(scope))))
    while pending:
        node = pending.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            pending.extend(reversed(list(ast.iter_child_nodes(node))))


def _assign_targets(node: ast.AST) -> list[ast.expr]:
    """The assignment targets of ``node``, or ``[]`` if it is not an assignment."""
    if isinstance(node, ast.Assign):
        return node.targets
    if isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        return [node.target]
    return []


def _pool_props_violations(path: Path, scope: ast.AST, lines: list[str]) -> list[Violation]:
    """Report each ``var = PoolPropsType(...)`` with no ``var.max_size`` set in the same scope.

    Processes nodes in source order.  When ``var`` is reassigned to a new
    construction, any cap set on the previous object is reset; only a cap that
    follows the new construction (in the same scope) excuses it.

    Recurses into nested scopes so a cap set in another function does not count.

    Handles both plain and type-annotated assignments (``ast.Assign`` and
    ``ast.AnnAssign``).
    """
    found: list[Violation] = []
    # Maps variable name -> (construction node, type name) for the latest
    # uncapped construction.  Removed when the variable is capped; overwritten
    # (with a report of the old entry if it was still pending) on reassignment.
    pending: dict[str, tuple[ast.AST, str]] = {}

    for node in _walk_scope(scope):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found += _pool_props_violations(path, node, lines)
            continue
        # Cap: props.max_size = ... or props.maxSize = ...
        for target in _assign_targets(node):
            if (
                isinstance(target, ast.Attribute)
                and target.attr in POOL_PROPS_CAP_ATTRIBUTES
                and isinstance(target.value, ast.Name)
            ):
                pending.pop(target.value.id, None)
        # Construction: props = PoolPropsType(...) or props: T = PoolPropsType(...)
        con_target = con_value = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            con_target, con_value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            con_target, con_value = node.target, node.value
        if (
            isinstance(con_target, ast.Name)
            and isinstance(con_value, ast.Call)
            and _callee_name(con_value) in POOL_PROPS_TYPES
        ):
            var, type_name = con_target.id, _callee_name(con_value)
            if var in pending:
                prev_node, prev_type = pending.pop(var)
                if not _opted_out(lines, prev_node):
                    found.append(
                        Violation(
                            RULE_PROPS,
                            f"{path.as_posix()}:{prev_node.lineno}: {prev_type} assigned to '{var}' "
                            f"without {var}.max_size / {var}.maxSize",
                        )
                    )
            pending[var] = (node, type_name)

    for var, (node, type_name) in pending.items():
        if not _opted_out(lines, node):
            found.append(
                Violation(
                    RULE_PROPS,
                    f"{path.as_posix()}:{node.lineno}: {type_name} assigned to '{var}' "
                    f"without {var}.max_size / {var}.maxSize",
                )
            )
    return found


def _resource_violations(path: Path, tree: ast.AST, lines: list[str]) -> list[Violation]:
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _callee_name(node)
        if name in CAPPABLE_OPTIONS:
            uncapped = not _is_capped(node)
        elif name in CAPPABLE_RESOURCES:
            # The options may also be given as a dict literal.
            dicts = [arg for arg in [*node.args, *(kw.value for kw in node.keywords)] if isinstance(arg, ast.Dict)]
            uncapped = any(not _dict_is_capped(d) for d in dicts)
        else:
            continue
        if uncapped and not _opted_out(lines, node):
            found.append(Violation(RULE_RESOURCE, f"{path.as_posix()}:{node.lineno}: {name} without max_size"))
    return found


def _creates_pool(node: ast.AST) -> bool:
    """True if ``node`` constructs a memory resource with an options argument."""
    if not isinstance(node, ast.Call):
        return False
    name = _callee_name(node)
    if name not in POOL_RESOURCES:
        return False
    # ``*args`` and ``**kwargs`` may carry options. Assume that they do: a false
    # alarm is loud and the marker covers it, a missed pool is silent.
    if any(isinstance(arg, ast.Starred) for arg in node.args) or any(kw.arg is None for kw in node.keywords):
        return True
    # DeviceMemoryResource takes the device first; the others take only options.
    positional = node.args[1:] if name == "DeviceMemoryResource" else node.args
    options = [*positional, *(kw.value for kw in node.keywords if kw.arg == "options")]
    return any(not (isinstance(arg, ast.Constant) and arg.value is None) for arg in options)


def _is_default_stream(node: ast.AST) -> bool:
    """True for ``<expr>.default_stream``, ``default_stream()`` and ``LEGACY_DEFAULT_STREAM``."""
    if isinstance(node, ast.Attribute):
        return node.attr in DEFAULT_STREAM_NAMES
    if isinstance(node, ast.Name):
        return node.id == "LEGACY_DEFAULT_STREAM"
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "default_stream"


def _default_stream_opted_out(lines: list[str], node: ast.AST) -> bool:
    """True if the node's own lines, or a comment line directly above it, carry the marker.

    The line above counts only when it is a comment line, so a marker that
    trails one default-stream line does not also exempt the next line.
    """
    marked = lines[node.lineno - 1 : getattr(node, "end_lineno", node.lineno)]
    above = lines[node.lineno - 2] if node.lineno >= 2 else ""
    if above.lstrip().startswith("#"):
        marked = [above, *marked]
    return any(DEFAULT_STREAM_MARKER in line for line in marked)


def _outermost_functions(tree: ast.AST) -> Iterator[ast.FunctionDef | ast.AsyncFunctionDef]:
    """Yield each function of ``tree`` that is not nested in another function; methods count."""
    pending = [tree]
    while pending:
        for child in ast.iter_child_nodes(pending.pop()):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                yield child
            else:
                pending.append(child)


def _default_stream_violations(path: Path, tree: ast.AST, lines: list[str]) -> list[Violation]:
    """Report each line that names the default stream in a function that also creates a pool.

    A nested function belongs to the outermost one, so a pool created in a test
    body and a default stream used in a closure inside it are found together.
    """
    if path.parent.name == CHILD_HELPER_DIR and path.name.endswith(CHILD_HELPER_SUFFIX):
        return []
    found = []
    for function in _outermost_functions(tree):
        nodes = list(ast.walk(function))
        if not any(_creates_pool(node) for node in nodes):
            continue
        flagged = {
            node.lineno for node in nodes if _is_default_stream(node) and not _default_stream_opted_out(lines, node)
        }
        where = f"default stream in '{function.name}', which creates a pool"
        found += [Violation(RULE_STREAM, f"{path.as_posix()}:{lineno}: {where}") for lineno in flagged]
    return found


def _violations(path: Path) -> list[Violation]:
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    tree = ast.parse(source, filename=str(path))
    return [
        *_resource_violations(path, tree, lines),
        *_pool_props_violations(path, tree, lines),
        *_default_stream_violations(path, tree, lines),
    ]


def violations_in(path: Path) -> list[str]:
    """Return one message per violation of any rule in ``path``."""
    return [violation.message for violation in _violations(path)]


def _report(header: str, messages: list[str], hint: str) -> None:
    """Print ``header``, the bulleted ``messages``, and ``hint`` to stderr; a no-op if empty."""
    if not messages:
        return
    print(header, file=sys.stderr)
    for message in messages:
        print(f"  - {message}", file=sys.stderr)
    print(hint, file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="Files to check. Defaults to every .py under "
        + ", ".join(tree.relative_to(ROOT).as_posix() for tree in DEFAULT_TREES)
        + ".",
    )
    args = parser.parse_args(argv)

    paths = args.paths or sorted(path for tree in DEFAULT_TREES for path in tree.rglob("*.py"))
    violations = sorted(v for path in paths if path.suffix == ".py" for v in _violations(path))
    if not violations:
        return 0

    _report(
        "error: memory pools created by tests must set max_size:",
        [v.message for v in violations if v.rule == RULE_RESOURCE],
        f"Use the suite-wide POOL_SIZE from cuda_core/tests/helpers/constants.py, or annotate a\n"
        f"deliberate exception with a '# {OPT_OUT_MARKER}: <reason>' comment.\n"
        f"See cuda_core/tests/AGENTS.md.",
    )
    _report(
        "error: pool properties created by tests must set max_size / maxSize:",
        [v.message for v in violations if v.rule == RULE_PROPS],
        f"Set max_size (v2 bindings) or maxSize (other bindings) on the props object you constructed,\n"
        f"using POOL_SIZE from cuda_python_test_helpers.memory, or annotate a deliberate exception\n"
        f"with a '# {OPT_OUT_MARKER}: <reason>' comment. See cuda_bindings_13/AGENTS.md.",
    )
    _report(
        "error: tests that create a memory pool must not use the default stream:",
        [v.message for v in violations if v.rule == RULE_STREAM],
        f"Do the pool's work on a stream from device.create_stream(), or annotate a deliberate\n"
        f"exception with a '# {DEFAULT_STREAM_MARKER}: <reason>' comment on the reported line or in a\n"
        f"comment line directly above it. See cuda_core/tests/AGENTS.md.",
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
