# Contributing to jax-spin

Thank you for your interest in contributing to jax-spin! This document provides guidelines and instructions for contributing.

## Development Setup

### Prerequisites

- Python 3.10 or later
- [uv](https://github.com/astral-sh/uv) for package management

### Setting Up Your Development Environment

1. Clone the repository:
```bash
git clone https://github.com/fmottes/jax-spin.git
cd jax-spin
```

2. Install dependencies with development tools:
```bash
uv sync --all-extras
```

3. Install pre-commit hooks (optional but recommended):
```bash
uv run pre-commit install
```

## Development Workflow

### Code Style

We use `ruff` for linting and formatting:

```bash
# Check code style
uv run ruff check src/ tests/

# Auto-fix issues
uv run ruff check --fix src/ tests/

# Format code
uv run ruff format src/ tests/
```

### Type Checking

We use `mypy` for static type checking:

```bash
uv run mypy src/
```

### Running Tests

```bash
# Run all tests
uv run pytest

# Run with coverage
uv run pytest --cov=jax_spin --cov-report=html

# Run specific test file
uv run pytest tests/test_models.py

# Run specific test
uv run pytest tests/test_models.py::TestIsingModel::test_energy
```

### Documentation

Documentation is built with MkDocs:

```bash
# Serve documentation locally
uv run mkdocs serve

# Build documentation
uv run mkdocs build
```

## Contribution Guidelines

### Reporting Issues

- Use the GitHub issue tracker
- Include a clear description and reproduction steps
- Provide code examples when relevant
- Specify your Python version and environment

### Pull Requests

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Make your changes following our code style
4. Add tests for new functionality
5. Ensure all tests pass: `uv run pytest`
6. Update documentation if needed
7. Commit with clear messages
8. Push to your fork
9. Open a pull request

### Code Standards

- **Type hints**: All functions must have type annotations
- **Docstrings**: Use NumPy-style docstrings for all public APIs
- **Tests**: Aim for high test coverage (>80%)
- **Comments**: Explain *why*, not *what* (code should be self-explanatory)
- **Naming**: Use descriptive names
  - Variables: `snake_case`
  - Functions: `snake_case`
  - Classes: `PascalCase`
  - Constants: `UPPER_SNAKE_CASE`
  - **Exception**: Physics/ML notation is allowed (e.g., `J`, `h`, `X` for matrices)

### Scientific Code Considerations

This is a scientific computing library. Some conventions differ from typical Python:

- **Mathematical notation**: We use standard physics notation (e.g., `J` for couplings, `h` for fields, `X` for data matrices)
- **JAX conventions**: Follow JAX best practices for functional programming
- **Numerical stability**: Consider edge cases and numerical precision
- **Performance**: Use JAX's JIT compilation where appropriate

## Adding New Features

### Adding a New Inference Method

1. Implement in `src/jax_spin/inference/`
2. Add to `__all__` in the module's `__init__.py`
3. Add comprehensive tests in `tests/test_inference_*.py`
4. Document with examples in docstring
5. Add to API documentation in `docs/api/`
6. Add tutorial/example if appropriate

### Adding a New Sampler

1. Implement in `src/jax_spin/sampling/`
2. Follow the same pattern as existing samplers
3. Add tests comparing with known distributions
4. Document thoroughly

## Testing Guidelines

- **Unit tests**: Test individual functions in isolation
- **Integration tests**: Test workflows end-to-end
- **Property tests**: Test mathematical properties (e.g., symmetry, conservation laws)
- **Numerical tests**: Use appropriate tolerances for floating-point comparisons
- **Fixtures**: Use pytest fixtures for common test data

Example test structure:
```python
class TestMyFeature:
    """Tests for my new feature."""

    @pytest.fixture
    def sample_data(self):
        """Generate test data."""
        # Setup code
        return data

    def test_basic_functionality(self, sample_data):
        """Test basic behavior."""
        # Test code
        assert result == expected

    def test_edge_cases(self):
        """Test edge cases and error handling."""
        with pytest.raises(ValueError):
            # Test error condition
            pass
```

## Documentation Guidelines

### Docstring Format

Use NumPy-style docstrings:

```python
def my_function(param1: int, param2: str = "default") -> bool:
    """Short one-line summary.

    Longer description if needed. Can span multiple paragraphs.

    Parameters
    ----------
    param1 : int
        Description of param1.
    param2 : str, optional
        Description of param2. Default is "default".

    Returns
    -------
    bool
        Description of return value.

    Examples
    --------
    >>> result = my_function(42, "test")
    >>> print(result)
    True

    Notes
    -----
    Any additional notes or implementation details.

    References
    ----------
    .. [1] Author et al. (Year) - Paper title
    """
    # Implementation
    return True
```

### Writing Good Examples

- Use realistic but simple examples
- Show common use cases
- Include expected output
- Keep examples self-contained

## Questions?

Feel free to open an issue or discussion if you have questions about contributing!

## License

By contributing, you agree that your contributions will be licensed under the Apache License 2.0.
