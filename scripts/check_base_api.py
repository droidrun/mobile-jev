"""Fail early when installed framework or core imports used by the add-on fail."""

import ast
import importlib.metadata
import sys
from collections.abc import Callable, Iterable
from importlib import import_module
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
Import = tuple[str, str | None]


def required_imports(root: Path) -> set[Import]:
    """Collect absolute Mobilerun dependencies directly from the add-on source."""
    imports: set[Import] = set()
    for path in root.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                imports.update((node.module, alias.name) for alias in node.names)
            elif isinstance(node, ast.Import):
                imports.update((alias.name, None) for alias in node.names)
    return {item for item in imports if item[0].split(".", 1)[0] in {"mobilerun", "mobilerun_core"}}


def check_imports(
    imports: Iterable[Import], load: Callable[[str], ModuleType], versions: str
) -> int:
    """Check modules and their imported members, including from-imported submodules."""
    missing = []
    for module, member in sorted(imports, key=lambda item: (item[0], item[1] or "")):
        label = f"{module}.{member}" if member else module
        try:
            imported = load(module)
            if member not in {None, "*"} and not hasattr(imported, member):
                load(label)
        except (ImportError, AttributeError):
            missing.append(label)
    if missing:
        print(f"{versions} lacks required APIs: {', '.join(missing)}", file=sys.stderr)
        return 1
    print(f"{versions}: required framework and core APIs available")
    return 0


def installed_version(package: str) -> str:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


if __name__ == "__main__":
    versions = " / ".join(
        f"{name} {installed_version(name)}" for name in ("mobilerun", "mobilerun-core")
    )
    sys.exit(
        check_imports(required_imports(ROOT / "src/mobilerun_agents"), import_module, versions)
    )
