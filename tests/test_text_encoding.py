"""Every text file the package reads or writes names its encoding.

Without ``encoding=``, Python 3.11-3.14 use the locale's encoding, which on
Windows is usually a legacy code page: a UTF-8 trajectory, patch or manifest
that loads on Linux and macOS fails there (or is written in a way other
platforms misread). Binary I/O is exempt.
"""

from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent.parent / "agent_trajviz"
_NOT_FILE_OPENERS = {"os", "webbrowser", "zipfile", "zf", "archive", "tarfile", "sqlite3", "gzip", "resource"}
_BINARY_MODES = {"rb", "rb+", "r+b", "wb", "wb+", "w+b", "ab", "ab+", "a+b", "xb", "xb+", "x+b"}
_DOMAIN_OPEN_TYPES = {"SourceReadScope", "SessionLibrary", "_Kernel"}
# These keywords belong to the domain APIs and are not accepted by builtin
# open() or Path.open(). They identify an otherwise untyped adapter parameter.
_DOMAIN_OPEN_OPTIONS = {"expected_revision", "max_bytes", "directory"}


def _annotation_kind(node: ast.AST | None, bindings: dict[str, str]) -> str:
    if isinstance(node, ast.Name):
        return bindings.get(node.id, "")
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        try:
            return _annotation_kind(ast.parse(node.value, mode="eval").body, bindings)
        except SyntaxError:
            return ""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        kinds = {_annotation_kind(item, bindings) for item in (node.left, node.right)} - {""}
        return kinds.pop() if len(kinds) == 1 else ""
    return ""


class _OpenCalls(ast.NodeVisitor):
    """Track known receiver types locally; variable names alone grant no exemption."""

    def __init__(self) -> None:
        self.bindings = {name: "domain" for name in _DOMAIN_OPEN_TYPES} | {"Path": "path"}
        self.calls: list[tuple[ast.Call, str]] = []

    def kind(self, node: ast.AST) -> str:
        if isinstance(node, ast.Name):
            return self.bindings.get(node.id, "")
        if isinstance(node, ast.Call):
            return self.kind(node.func)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if self.bindings.get(node.value.id) == "pathlib" and node.attr == "Path":
                return "path"
        return ""

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for item in node.names:
            kind = "path" if node.module == "pathlib" and item.name == "Path" else (
                "domain" if item.name in _DOMAIN_OPEN_TYPES else "")
            self.bindings[item.asname or item.name] = kind

    def visit_Import(self, node: ast.Import) -> None:
        for item in node.names:
            self.bindings[item.asname or item.name] = "pathlib" if item.name == "pathlib" else ""

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        kind = _annotation_kind(node.returns, self.bindings)
        # Small unannotated local factories, such as catalog(), are also
        # unambiguous when their body consists of one constructor return.
        if not kind and len(node.body) == 1 and isinstance(node.body[0], ast.Return):
            returned = node.body[0].value
            kind = self.kind(returned) if isinstance(returned, ast.Call) else ""
        self.bindings[node.name] = kind
        parent = self.bindings
        self.bindings = dict(parent)
        arguments = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
        if node.args.vararg:
            arguments.append(node.args.vararg)
        if node.args.kwarg:
            arguments.append(node.args.kwarg)
        for argument in arguments:
            self.bindings[argument.arg] = _annotation_kind(argument.annotation, parent)
        for statement in node.body:
            self.visit(statement)
        self.bindings = parent

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        parent = self.bindings
        self.bindings = dict(parent)
        for statement in node.body:
            self.visit(statement)
        self.bindings = parent

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for target in node.targets:
            self.bind(target, self.kind(node.value))

    def bind(self, target: ast.AST, kind: str) -> None:
        if isinstance(target, ast.Name):
            self.bindings[target.id] = kind
        elif isinstance(target, (ast.Tuple, ast.List)):
            for item in target.elts:
                self.bind(item, "")

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value:
            self.visit(node.value)
        if isinstance(node.target, ast.Name):
            self.bindings[node.target.id] = ((self.kind(node.value) if node.value else "")
                                            or _annotation_kind(node.annotation, self.bindings))

    def visit_With(self, node: ast.With | ast.AsyncWith) -> None:
        for item in node.items:
            self.visit(item.context_expr)
            if isinstance(item.optional_vars, ast.Name):
                self.bindings[item.optional_vars.id] = self.kind(item.context_expr)
        for statement in node.body:
            self.visit(statement)

    visit_AsyncWith = visit_With

    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        self.visit(node.iter)
        self.bind(node.target, "")
        for statement in [*node.body, *node.orelse]:
            self.visit(statement)

    visit_AsyncFor = visit_For

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        parent = dict(self.bindings)
        branches = []
        for statements in (node.body, node.orelse):
            self.bindings = dict(parent)
            for statement in statements:
                self.visit(statement)
            branches.append(self.bindings)
        self.bindings = {key: branches[0].get(key, "") if branches[0].get(key) == branches[1].get(key) else ""
                         for key in branches[0].keys() | branches[1].keys()}

    def visit_Call(self, node: ast.Call) -> None:
        receiver = self.kind(node.func.value) if isinstance(node.func, ast.Attribute) else ""
        self.calls.append((node, receiver))
        self.generic_visit(node)


def _opens_in_memory_image(node: ast.Call, keywords: set[str | None]) -> bool:
    # Pillow decodes a binary stream here. There is no text file or locale.
    return ("formats" in keywords and bool(node.args) and isinstance(node.args[0], ast.Call)
            and ast.unparse(node.args[0].func) == "io.BytesIO")


def _text_io_without_encoding(path: Path) -> list[str]:
    found = []
    calls = _OpenCalls()
    calls.visit(ast.parse(path.read_text(encoding="utf-8")))
    for node, receiver in calls.calls:
        func = node.func
        name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else ""
        keywords = {k.arg for k in node.keywords}
        if "encoding" in keywords:
            continue
        if name in ("read_text", "write_text"):
            if isinstance(func, ast.Attribute) and receiver != "path" and ast.unparse(func.value) in _NOT_FILE_OPENERS:
                continue
            found.append(f"{path.relative_to(PACKAGE.parent)}:{node.lineno} {name}()")
        elif name == "open":
            if isinstance(func, ast.Attribute) and (_opens_in_memory_image(node, keywords) or receiver == "domain"
                    or not receiver and bool(keywords & _DOMAIN_OPEN_OPTIONS)
                    or receiver != "path" and ast.unparse(func.value) in _NOT_FILE_OPENERS):
                continue
            mode = next((a.value for a in node.args[1:2] if isinstance(a, ast.Constant)), None)
            # Path.open(mode) has no filename positional argument. Restrict
            # this fallback to actual mode strings so a file called "blob"
            # does not accidentally exempt a builtin open("blob") call.
            if isinstance(func, ast.Attribute) and node.args:
                first = node.args[0]
                if isinstance(first, ast.Constant) and first.value in _BINARY_MODES:
                    mode = first.value
            mode = next((k.value.value for k in node.keywords
                         if k.arg == "mode" and isinstance(k.value, ast.Constant)), mode)
            if isinstance(mode, str) and "b" in mode:
                continue
            found.append(f"{path.relative_to(PACKAGE.parent)}:{node.lineno} {ast.unparse(node)[:80]}")
    return found


class TextEncodingTests(unittest.TestCase):
    def _check_sources(self, cases: dict[str, int]) -> None:
        with tempfile.TemporaryDirectory(dir=PACKAGE.parent) as tmp:
            path = Path(tmp) / "probe.py"
            for source, count in cases.items():
                with self.subTest(source=source):
                    path.write_text(source, encoding="utf-8")
                    self.assertEqual(len(_text_io_without_encoding(path)), count)

    def test_binary_path_open_is_exempt_but_text_opens_still_need_encoding(self):
        cases = {"open('blob')": 1, "open('blob', 'rb')": 0,
                 "path.open('rb')": 0, "path.open('r')": 1,
                 "path.open(mode='rb')": 0, "path.open(encoding='utf-8')": 0,
                 "archive.open(member)": 0,
                 "decoder.open(io.BytesIO(png), formats=['PNG'])": 0,
                 "decoder.open(io.StringIO(text), formats=['PNG'])": 1,
                 "decoder.open('file.txt', formats=['PNG'])": 1}
        self._check_sources(cases)

    def test_known_domain_open_apis_use_scoped_types_and_factories(self):
        self._check_sources({
            "library = SessionLibrary('catalog.sqlite')\nlibrary.open(entry_id)": 0,
            "with SessionLibrary('catalog.sqlite') as library:\n    library.open(entry_id)": 0,
            "scope = SourceReadScope(source)\nscope.open(source)": 0,
            "kernel = _Kernel()\nkernel.open(source, directory=False)": 0,
            "def load(library: SessionLibrary):\n    return library.open(entry_id)": 0,
            "def read(scope: 'SourceReadScope | None'):\n    return scope.open(source)": 0,
            "def catalog():\n    return SessionLibrary(db)\ncatalog().open(entry_id)": 0,
            "def current() -> SourceReadScope | None:\n    return saved\ncurrent().open(source)": 0,
            "from agent_trajviz.library import SessionLibrary as Catalog\nlib = Catalog(db)\nlib.open(entry_id)": 0,
            "def dispatch(library: Any):\n    return library.open(entry_id, expected_revision=revision)": 0,
        })

    def test_domain_names_do_not_hide_actual_file_opens(self):
        self._check_sources({
            "library = Path('message.txt')\nlibrary.open()": 1,
            "scope = Path('message.txt')\nscope.open('w')": 1,
            "kernel = Path('message.txt')\nkernel.open(mode='r')": 1,
            "archive = Path('message.txt')\narchive.open()": 1,
            "def read(library: Path):\n    return library.open()": 1,
            "def catalog():\n    return Path('message.txt')\ncatalog().open()": 1,
            "library = SessionLibrary(db)\ndef read(library):\n    return library.open()": 1,
            "library = SessionLibrary(db)\ndef read():\n    library = Path('message.txt')\n    library.open()": 1,
            "library = Path('message.txt')\nlibrary.open('rb')": 0,
            "scope = Path('message.txt')\nscope.open(encoding='utf-8')": 0,
            "kernel = Path('message.txt')\nkernel.read_text()": 1,
            "from pathlib import Path as File\nfile = File('message.txt')\nfile.open()": 1,
            "import pathlib as pl\npl.Path('message.txt').open()": 1,
            "open('message.txt')": 1,
            "Path('message.txt').write_text('hello')": 1,
            "library = SessionLibrary(db)\nfor library in paths:\n    library.open()": 1,
            "library = Path('message.txt')\nif condition:\n    library = SessionLibrary(db)\nelse:\n    library.open()": 1,
            "library = Path('message.txt')\nif condition:\n    library = SessionLibrary(db)\nlibrary.open()": 1,
        })

    def test_text_io_names_its_encoding(self):
        found = [hit for path in sorted(PACKAGE.rglob("*.py")) for hit in _text_io_without_encoding(path)]
        self.assertEqual(found, [])


if __name__ == "__main__":  # pragma: no cover
    unittest.main()
