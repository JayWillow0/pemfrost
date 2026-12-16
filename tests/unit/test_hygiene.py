"""Static repository hygiene, dependency isolation, and clean-provenance tests."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# Patterns that indicate machine-specific or OS-specific hardcoded absolute paths
ABS_PATH_PATTERNS = [
    re.compile(r"/Users/[A-Za-z0-9_.-]+"),
    re.compile(r"/home/[A-Za-z0-9_.-]+"),
    re.compile(r"[A-Za-z]:\\\\[A-Za-z0-9_.-]+"),
]

# Patterns that indicate internal design/planning/roadmap leaks into code or public docs
INTERNAL_PLAN_PATTERNS = [
    re.compile(r"\bRFC-\d+\b", re.IGNORECASE),
    re.compile(r"architecture_rfc", re.IGNORECASE),
    re.compile(r"\bPhase\s+[0-9][A-Z]?\b"),
    re.compile(r"AGENTS\.md"),
]


def _public_text_files() -> list[Path]:
    checked_roots = [REPO_ROOT / "src", REPO_ROOT / "tests", REPO_ROOT / "examples"]
    single_files = [REPO_ROOT / "pyproject.toml", REPO_ROOT / "README.md"]

    files: list[Path] = [p for p in single_files if p.is_file()]
    this_file = Path(__file__).resolve()
    for root in checked_roots:
        if root.is_dir():
            for path in root.rglob("*"):
                if (
                    path.is_file()
                    and path.suffix in {".py", ".md", ".toml", ".json", ".yaml", ".yml"}
                    and path.resolve() != this_file
                ):
                    files.append(path)
    return files


def test_no_hardcoded_absolute_paths() -> None:
    """No machine-specific or OS-specific absolute paths may appear in repository files."""
    violations: list[str] = []
    for path in _public_text_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in ABS_PATH_PATTERNS:
            match = pat.search(text)
            if match:
                rel = path.relative_to(REPO_ROOT)
                violations.append(f"{rel}: matched '{match.group(0)}'")

    assert not violations, "Hardcoded absolute paths found:\n" + "\n".join(violations)


def test_no_internal_rfc_or_plan_references_in_code_and_public_docs() -> None:
    """Code comments, docstrings, tests, examples, and README must not reference internal plans/RFCs."""
    violations: list[str] = []
    for path in _public_text_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        for pat in INTERNAL_PLAN_PATTERNS:
            match = pat.search(text)
            if match:
                rel = path.relative_to(REPO_ROOT)
                violations.append(f"{rel}: matched '{match.group(0)}'")

    assert not violations, "Internal plan/RFC references found in public code/docs:\n" + "\n".join(
        violations
    )


def test_base_import_does_not_import_optional_heavy_deps() -> None:
    """Importing core, physics, presets, micro, and diagnostics requires only NumPy and SciPy."""
    code = (
        "import sys, pemfrost, pemfrost.core, pemfrost.physics, pemfrost.presets, "
        "pemfrost.micro, pemfrost.diagnostics; "
        "loaded = [m for m in ('casadi', 'matplotlib', 'pyvista', 'networkx') if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}"


def test_module_dependency_boundaries() -> None:
    """Physics never imports macro/micro; macro and micro never import each other."""
    physics_dir = REPO_ROOT / "src" / "pemfrost" / "physics"
    for py_file in physics_dir.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "pemfrost.macro" not in text, f"{py_file.name} must not import pemfrost.macro"
        assert "pemfrost.micro" not in text, f"{py_file.name} must not import pemfrost.micro"

    macro_dir = REPO_ROOT / "src" / "pemfrost" / "macro"
    for py_file in macro_dir.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "pemfrost.micro" not in text, f"{py_file.name} must not import pemfrost.micro"

    micro_dir = REPO_ROOT / "src" / "pemfrost" / "micro"
    for py_file in micro_dir.rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "pemfrost.macro" not in text, f"{py_file.name} must not import pemfrost.macro"
        assert "import casadi" not in text, f"{py_file.name} must not import casadi"
