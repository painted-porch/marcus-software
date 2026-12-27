"""
Unit tests for runtime validation (test execution).

Tests the runtime validation that runs task-scoped tests to catch
configuration issues like missing dependencies.
"""

from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from marcus_software.commands import CheckResult
from marcus_software.validation.validation_models import SourceFile, WorkEvidence
from marcus_software.validation.work_analyzer import WorkAnalyzer

pytestmark = pytest.mark.unit


class TestRuntimeValidation:
    """Test suite for runtime validation feature."""

    @pytest.fixture
    def analyzer(self) -> WorkAnalyzer:
        """A reviewer with no model."""
        return WorkAnalyzer(Mock())

    @pytest.fixture
    def mock_task(self) -> Mock:
        """Create mock task."""
        task = Mock()
        task.id = "task-123"
        task.name = "Implement calculator"
        task.completion_criteria = [
            "All functionality is implemented as per specifications",
            "All tests run successfully without errors (npm test or pytest passes)",
        ]
        return task

    @pytest.fixture
    def nodejs_evidence(self, tmp_path: Path) -> WorkEvidence:
        """Create evidence for Node.js project with tests."""
        # Create package.json with jest test script
        (tmp_path / "package.json").write_text(
            '{"name": "calculator", "scripts": {"test": "jest"}}'
        )

        # Create source file
        src_dir = tmp_path / "src"
        src_dir.mkdir()
        (src_dir / "calculator.js").write_text("function add(a, b) { return a + b; }")

        # Create test file
        (src_dir / "calculator.test.js").write_text(
            "test('adds', () => { expect(add(1, 2)).toBe(3); });"
        )

        return WorkEvidence(
            source_files=[
                SourceFile(
                    path=str(src_dir / "calculator.js"),
                    relative_path="src/calculator.js",
                    size_bytes=100,
                    content="function add(a, b) { return a + b; }",
                    has_placeholders=False,
                    extension=".js",
                    modified_time=datetime.utcnow(),
                )
            ],
            project_root=str(tmp_path),
        )

    def test_discover_task_tests_javascript(
        self, analyzer: WorkAnalyzer, tmp_path: Path
    ) -> None:
        """Test discovery of JavaScript test files."""
        # Create source file
        src_dir = tmp_path / "src"
        src_dir.mkdir()
        src_file = src_dir / "calculator.js"
        src_file.write_text("function add() {}")

        # Create test file
        test_file = src_dir / "calculator.test.js"
        test_file.write_text("test('adds', () => {});")

        source_files = [
            SourceFile(
                path=str(src_file),
                relative_path="src/calculator.js",
                size_bytes=100,
                content="function add() {}",
                has_placeholders=False,
                extension=".js",
                modified_time=datetime.utcnow(),
            )
        ]

        test_files = analyzer._discover_task_tests(source_files, tmp_path)

        assert len(test_files) == 1
        assert "src/calculator.test.js" in test_files[0]

    def test_discover_task_tests_python(
        self, analyzer: WorkAnalyzer, tmp_path: Path
    ) -> None:
        """Test discovery of Python test files."""
        # Create source file
        src_file = tmp_path / "calculator.py"
        src_file.write_text("def add(a, b): return a + b")

        # Create test file
        tests_dir = tmp_path / "tests"
        tests_dir.mkdir()
        test_file = tests_dir / "test_calculator.py"
        test_file.write_text("def test_add(): assert add(1, 2) == 3")

        source_files = [
            SourceFile(
                path=str(src_file),
                relative_path="calculator.py",
                size_bytes=100,
                content="def add(a, b): return a + b",
                has_placeholders=False,
                extension=".py",
                modified_time=datetime.utcnow(),
            )
        ]

        test_files = analyzer._discover_task_tests(source_files, tmp_path)

        assert len(test_files) == 1
        assert "tests/test_calculator.py" in test_files[0]

    def test_build_test_command_nodejs(
        self, analyzer: WorkAnalyzer, tmp_path: Path
    ) -> None:
        """Test building test command for Node.js."""
        language = "nodejs"
        test_files = ["src/calculator.test.js"]

        command = analyzer._build_test_command(language, test_files, tmp_path)

        assert command == "npx jest src/calculator.test.js"

    def test_build_test_command_python(
        self, analyzer: WorkAnalyzer, tmp_path: Path
    ) -> None:
        """Test building test command for Python."""
        language = "python"
        test_files = ["tests/test_calculator.py"]

        command = analyzer._build_test_command(language, test_files, tmp_path)

        assert command == "pytest tests/test_calculator.py"

    def test_parse_test_failure_missing_nodejs_dependency(
        self, analyzer: WorkAnalyzer
    ) -> None:
        """Test parsing missing Node.js dependency error."""
        error_output = """
        Error: Cannot find module 'identity-obj-proxy'
        Require stack:
        - /path/to/jest.config.js
        """
        language = "nodejs"

        issues = analyzer._parse_test_failure(error_output, language)

        assert len(issues) == 1
        assert "identity-obj-proxy" in issues[0].issue
        assert issues[0].severity.value == "critical"
        assert "npm install --save-dev identity-obj-proxy" in issues[0].remediation

    def test_parse_test_failure_missing_python_dependency(
        self, analyzer: WorkAnalyzer
    ) -> None:
        """Test parsing missing Python dependency error."""
        error_output = """
        ModuleNotFoundError: No module named 'pytest-cov'
        """
        language = "python"

        issues = analyzer._parse_test_failure(error_output, language)

        assert len(issues) == 1
        assert "pytest-cov" in issues[0].issue
        assert issues[0].severity.value == "critical"
        assert "pip install pytest-cov" in issues[0].remediation

    def test_parse_test_failure_generic(self, analyzer: WorkAnalyzer) -> None:
        """Test parsing generic test failure."""
        error_output = """
        FAIL src/calculator.test.js
          ✕ adds numbers (5 ms)

        ● adds numbers

          expect(received).toBe(expected) // Object.is equality

          Expected: 3
          Received: 4
        """
        language = "nodejs"

        issues = analyzer._parse_test_failure(error_output, language)

        assert len(issues) == 1
        assert "Tests failed" in issues[0].issue
        assert issues[0].severity.value == "critical"

    def test_validate_runtime_no_test_runner(
        self, analyzer: WorkAnalyzer, mock_task: Mock, tmp_path: Path
    ) -> None:
        """Test runtime validation skips when no test runner detected."""
        evidence = WorkEvidence(
            source_files=[],
            project_root=str(tmp_path),  # No package.json or pyproject.toml
        )

        result = analyzer._validate_runtime(mock_task, evidence)

        assert result.passed is True  # Skipped, not failed

    def test_validate_runtime_no_tests_found(
        self, analyzer: WorkAnalyzer, mock_task: Mock, tmp_path: Path
    ) -> None:
        """Test runtime validation skips when no tests found for task."""
        # Create package.json (project type detected)
        (tmp_path / "package.json").write_text('{"name": "test"}')

        # But no test files for this task
        evidence = WorkEvidence(
            source_files=[
                SourceFile(
                    path=str(tmp_path / "src" / "calculator.js"),
                    relative_path="src/calculator.js",
                    size_bytes=100,
                    content="function add() {}",
                    has_placeholders=False,
                    extension=".js",
                    modified_time=datetime.utcnow(),
                )
            ],
            project_root=str(tmp_path),
        )

        result = analyzer._validate_runtime(mock_task, evidence)

        assert result.passed is True  # Skipped, not failed

    @pytest.mark.parametrize(
        ("name", "is_test"),
        [
            ("test_acceptance.py", True),
            ("acceptance_test.py", True),
            ("conftest.py", False),
            ("contest.py", False),
            ("cart.test.ts", True),
            ("cart.spec.jsx", True),
            ("latest.js", False),
            ("__tests__/cart.js", True),
        ],
    )
    def test_a_test_among_the_changed_files_is_run(
        self, analyzer: WorkAnalyzer, tmp_path: Path, name: str, is_test: bool
    ) -> None:
        """A test need not be named after a source file."""
        changed = self._file(tmp_path, name)

        found = analyzer._discover_task_tests([changed], tmp_path)

        assert found == ([name] if is_test else [])

    @pytest.mark.parametrize(
        ("source", "test", "goes_with_it"),
        [
            ("calc.py", "test_calc.py", True),
            ("calc.py", "calc_test.py", True),
            ("calc.py", "tests/test_calc.py", True),
            ("calc.py", "implementation/tests/calc_test.py", True),
            ("app/models/user.py", "app/models/user_test.py", True),
            ("app/models/user.py", "app/models/tests/test_user.py", True),
            ("app/models/user.py", "tests/models/test_user.py", True),
            ("app/models/user.py", "tests/app/models/test_user.py", True),
            ("app/models/user.py", "tests/unit/models/test_user.py", True),
            ("app/models/user.py", "tests/views/test_user.py", False),
            ("app/models/user.py", "app/views/test_user.py", False),
            ("src/cart.tsx", "src/cart.spec.tsx", True),
            ("src/cart.ts", "src/__tests__/cart.test.js", True),
            ("src/cart.ts", "src/__tests__/cart.ts", True),
            ("src/cart.ts", "__tests__/cart.test.ts", True),
            ("app/shop/page.tsx", "app/admin/page.test.tsx", False),
            ("calc.py", "tests/calc.test.js", False),
            ("calc.py", "node_modules/x/test_calc.py", False),
            ("calc.py", "tests/test_calculator.py", False),
            ("src/test_client.ts", "src/test_client.test.ts", True),
            ("src/client.ts", "src/test_client.test.ts", False),
        ],
    )
    def test_which_tests_go_with_a_file(
        self,
        analyzer: WorkAnalyzer,
        tmp_path: Path,
        source: str,
        test: str,
        goes_with_it: bool,
    ) -> None:
        """Same name, same language, and in the place that matches."""
        self._file(tmp_path, test)

        found = analyzer._discover_task_tests([self._file(tmp_path, source)], tmp_path)

        assert found == ([test] if goes_with_it else [])

    @pytest.mark.parametrize("failing", ["pytest", "npx jest", None])
    def test_both_halves_of_a_project_are_tested(
        self, mock_task: Mock, tmp_path: Path, failing: str | None
    ) -> None:
        """One language's passing tests do not speak for the other's."""
        (tmp_path / "package.json").write_text('{"scripts": {"test": "jest"}}')
        (tmp_path / "pyproject.toml").write_text("[project]")
        changed = [self._file(tmp_path, n) for n in ("test_api.py", "cart.test.ts")]
        run = Mock(
            side_effect=lambda command, *_: CheckResult(
                command, int(command.startswith(failing or "-")), 1.0, "said"
            )
        )

        result = WorkAnalyzer(Mock(), run=run)._validate_runtime(
            mock_task, WorkEvidence(source_files=changed, project_root=str(tmp_path))
        )

        assert [call.args[0] for call in run.call_args_list] == [
            "pytest test_api.py",
            "npx jest cart.test.ts",
        ]
        assert (result.passed, len(result.issues)) == (
            failing is None,
            int(failing is not None),
        )

    def test_python_tests_need_no_packaging_file(
        self, mock_task: Mock, tmp_path: Path
    ) -> None:
        """The tests themselves say that there is something to run."""
        changed = [self._file(tmp_path, "test_api.py")]
        analyzer, run = self._tests_that()

        result = analyzer._validate_runtime(
            mock_task, WorkEvidence(source_files=changed, project_root=str(tmp_path))
        )

        assert (result.executed, run.call_count) == (True, 1)

    def test_javascript_tests_need_a_package(
        self, mock_task: Mock, tmp_path: Path
    ) -> None:
        """Without one, nothing says which runner they are for."""
        changed = [self._file(tmp_path, "cart.test.ts")]
        analyzer, run = self._tests_that()

        result = analyzer._validate_runtime(
            mock_task, WorkEvidence(source_files=changed, project_root=str(tmp_path))
        )

        assert (result.executed, run.call_count) == (False, 0)

    @staticmethod
    def _file(root: Path, name: str) -> SourceFile:
        """A file on the disk, as the reviewer has read it."""
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("x")
        return SourceFile(
            path=str(root / name),
            relative_path=name,
            size_bytes=1,
            content="x",
            has_placeholders=False,
            extension=Path(name).suffix,
            modified_time=datetime(2026, 12, 26),
        )

    @staticmethod
    def _tests_that(**ending: Any) -> tuple[WorkAnalyzer, Mock]:
        """A reviewer whose tests end as told, and the stand-in that ran them."""
        run = Mock(
            return_value=CheckResult(
                **{"command": "", "exit_code": 0, "seconds": 1, "output_tail": ""}
                | ending
            )
        )
        return WorkAnalyzer(Mock(), run=run), run

    def test_validate_runtime_tests_pass(
        self, mock_task: Mock, nodejs_evidence: WorkEvidence
    ) -> None:
        """The card's tests are run in the project, and they decide."""
        analyzer, run = self._tests_that(output_tail="PASS")

        result = analyzer._validate_runtime(mock_task, nodejs_evidence)

        command, folder = run.call_args.args[:2]
        assert ("npx jest" in command, str(folder)) == (
            True,
            nodejs_evidence.project_root,
        )
        assert (result.passed, result.executed, result.issues) == (True, True, [])

    def test_validate_runtime_tests_fail_missing_dependency(
        self, mock_task: Mock, nodejs_evidence: WorkEvidence
    ) -> None:
        """A missing package is named, with the command that installs it."""
        analyzer, _ = self._tests_that(
            exit_code=1,
            output_tail="(node:123) Warning: deprecated API usage\n"
            "Error: Cannot find module 'identity-obj-proxy'\n"
            "Require stack:\n- jest.config.js",
        )

        result = analyzer._validate_runtime(mock_task, nodejs_evidence)

        assert (result.passed, result.executed, len(result.issues)) == (False, True, 1)
        assert "identity-obj-proxy" in result.issues[0].issue
        assert "npm install --save-dev identity-obj-proxy" in (
            result.issues[0].remediation
        )
        assert "identity-obj-proxy" in result.ai_reasoning

    def test_the_end_of_a_long_failure_is_the_evidence(
        self, mock_task: Mock, nodejs_evidence: WorkEvidence
    ) -> None:
        """A runner sums up at the end; warnings come first."""
        analyzer, _ = self._tests_that(
            exit_code=1, output_tail="warning\n" * 500 + "1 failed: adds"
        )

        [issue] = analyzer._validate_runtime(mock_task, nodejs_evidence).issues

        assert issue.evidence.endswith("1 failed: adds") and len(issue.evidence) <= 500

    def test_validate_runtime_timeout(
        self, mock_task: Mock, nodejs_evidence: WorkEvidence
    ) -> None:
        """Tests that never end have failed."""
        analyzer, _ = self._tests_that(exit_code=-1, timed_out=True)

        result = analyzer._validate_runtime(mock_task, nodejs_evidence)

        assert (result.passed, result.executed) == (False, True)
        assert "timed out" in result.issues[0].issue.lower()

    def test_discover_tests_in_separate_directory(
        self, analyzer: WorkAnalyzer, tmp_path: Path
    ) -> None:
        """Test discovery of tests in separate tests/ directory."""
        # Create source file
        src_dir = tmp_path / "app"
        src_dir.mkdir()
        src_file = src_dir / "calculator.py"
        src_file.write_text("def add(a, b): return a + b")

        # Create test in separate tests/ directory
        tests_dir = tmp_path / "tests"
        tests_dir.mkdir()
        test_file = tests_dir / "test_calculator.py"
        test_file.write_text("def test_add(): assert add(1, 2) == 3")

        source_files = [
            SourceFile(
                path=str(src_file),
                relative_path="app/calculator.py",
                size_bytes=100,
                content="def add(a, b): return a + b",
                has_placeholders=False,
                extension=".py",
                modified_time=datetime.utcnow(),
            )
        ]

        test_files = analyzer._discover_task_tests(source_files, tmp_path)

        assert len(test_files) == 1
        assert "tests/test_calculator.py" in test_files[0]

    def test_discover_tests_mirrored_structure(
        self, analyzer: WorkAnalyzer, tmp_path: Path
    ) -> None:
        """Test discovery with mirrored directory structure."""
        # Create source file in app/models/
        src_dir = tmp_path / "app" / "models"
        src_dir.mkdir(parents=True)
        src_file = src_dir / "user.py"
        src_file.write_text("class User: pass")

        # Create test in tests/models/ (mirrored structure)
        test_dir = tmp_path / "tests" / "models"
        test_dir.mkdir(parents=True)
        test_file = test_dir / "test_user.py"
        test_file.write_text("def test_user_creation(): pass")

        source_files = [
            SourceFile(
                path=str(src_file),
                relative_path="app/models/user.py",
                size_bytes=100,
                content="class User: pass",
                has_placeholders=False,
                extension=".py",
                modified_time=datetime.utcnow(),
            )
        ]

        test_files = analyzer._discover_task_tests(source_files, tmp_path)

        assert len(test_files) == 1
        assert "tests/models/test_user.py" in test_files[0]

    def test_discover_react_tests_in_tests_subdir(
        self, analyzer: WorkAnalyzer, tmp_path: Path
    ) -> None:
        """Test discovery of React tests in __tests__/ subdirectory."""
        # Create source component
        src_dir = tmp_path / "src" / "components"
        src_dir.mkdir(parents=True)
        src_file = src_dir / "Calculator.tsx"
        src_file.write_text("export const Calculator = () => <div>Calc</div>")

        # Create test in __tests__/ subdirectory
        test_dir = src_dir / "__tests__"
        test_dir.mkdir()
        test_file = test_dir / "Calculator.test.tsx"
        test_file.write_text("test('renders', () => {})")

        source_files = [
            SourceFile(
                path=str(src_file),
                relative_path="src/components/Calculator.tsx",
                size_bytes=100,
                content="export const Calculator = () => <div>Calc</div>",
                has_placeholders=False,
                extension=".tsx",
                modified_time=datetime.utcnow(),
            )
        ]

        test_files = analyzer._discover_task_tests(source_files, tmp_path)

        assert len(test_files) == 1
        assert "src/components/__tests__/Calculator.test.tsx" in test_files[0]
