"""Hard-coding and independence checks over the source tree (spec 5.3, 13)."""
import ast
import re

import yaml

ALLOWED_NUMBERS = {0, 1, -1}
CONSTANTS_FILE = "constants.py"


def _py_files(root):
    for base in ("src", "adapters"):
        yield from (root / base).rglob("*.py")


def test_no_hard_coded_parameters(root):
    problems = []
    for path in _py_files(root):
        if path.name == CONSTANTS_FILE:
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            where = f"{path.relative_to(root)}:{getattr(node, 'lineno', '?')}"
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                for default in [*node.args.defaults, *[d for d in node.args.kw_defaults if d is not None]]:
                    if isinstance(default, ast.Constant) and default.value is not None:
                        problems.append(f"{where}: literal parameter default {default.value!r}")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
                if len(node.args) > 1 and isinstance(node.args[1], ast.Constant):
                    problems.append(f"{where}: .get() literal default {node.args[1].value!r}")
            if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                if node.value not in ALLOWED_NUMBERS:
                    problems.append(f"{where}: numeric literal {node.value!r}")
    assert not problems, "\n".join(problems)


def test_no_paths_outside_project(root):
    pattern = re.compile(r"~/Projects|/home/|ultimatevocalremovergui(?!\.git)")
    problems = []
    for base in ("src", "adapters", "scripts", "config"):
        for path in (root / base).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".sh", ".yaml", ".json"}:
                if pattern.search(path.read_text()):
                    problems.append(str(path.relative_to(root)))
    assert not problems, problems


def test_config_paths_are_relative(root):
    data = yaml.safe_load((root / "config/default.yaml").read_text())

    def walk(node, trail):
        if isinstance(node, dict):
            for key, value in node.items():
                walk(value, f"{trail}.{key}")
        elif isinstance(node, list):
            for value in node:
                walk(value, trail)
        elif isinstance(node, str):
            assert not node.startswith(("/", "~")), f"{trail}: {node}"

    walk(data, "")


def test_subprocess_env_has_cache_variables(root):
    from glamchord.tools import subprocess_env
    env = subprocess_env(root)
    for name in ("UV_CACHE_DIR", "UV_PYTHON_INSTALL_DIR", "TORCH_HOME", "HF_HOME", "XDG_CACHE_HOME"):
        assert env[name].startswith(str(root))
    assert env["UV_LINK_MODE"] == "copy"


def test_adapters_do_not_import_project(root):
    for path in (root / "adapters").glob("*.py"):
        assert "glamchord" not in path.read_text(), path
