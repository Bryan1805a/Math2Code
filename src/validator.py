import ast
from dataclasses import dataclass


@dataclass
class ValidationResult:
    is_valid: bool
    error: str | None = None


# Check whether a string is syntactically valid Python without executing it.
def validate_python_syntax(code: str) -> ValidationResult:
    if not code or not code.strip():
        return ValidationResult(is_valid=False, error="Generated code is empty.")

    try:
        ast.parse(code)
        return ValidationResult(is_valid=True)
    except SyntaxError as exc:
        return ValidationResult(
            is_valid=False,
            error=f"SyntaxError at line {exc.lineno}: {exc.msg}",
        )