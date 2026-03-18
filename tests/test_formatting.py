"""Test code formatting and import organization compliance.

These tests verify that the codebase conforms to Black and isort standards
without requiring manual formatting checks before commits.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


class TestCodeFormatting:
    """Verify Black formatting compliance."""

    def test_black_formatting_compliance(self) -> None:
        """Python files comply with Black formatting."""
        project_root = Path(__file__).parent.parent
        # Run from current environment to use venv
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "black",
                "--check",
                "src/",
                "tests/",
                "run_pipeline.py",
            ],
            cwd=project_root,
            capture_output=True,
            text=True,
        )

        assert (
            result.returncode == 0
        ), f"Black formatting check failed:\n{result.stdout}\n{result.stderr}"


class TestImportSorting:
    """Verify isort import organization."""

    def test_isort_import_organization(self) -> None:
        """Imports are properly sorted across files."""
        project_root = Path(__file__).parent.parent
        # Run from current environment to use venv
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "isort",
                "--check-only",
                "src/",
                "tests/",
                "run_pipeline.py",
            ],
            cwd=project_root,
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0, f"isort check failed:\n{result.stdout}\n{result.stderr}"


class TestFormattingAutoFix:
    """Show how to auto-fix formatting."""

    def test_formatting_help_message(self) -> None:
        """Document how to auto-fix formatting issues if tests fail."""
        help_message = (
            "If Black or isort tests fail, run these commands to auto-fix:\n"
            "  black src/ tests/ run_pipeline.py\n"
            "  isort src/ tests/ run_pipeline.py\n"
        )
        assert help_message, help_message
