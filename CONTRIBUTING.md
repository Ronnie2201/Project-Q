# Contributing to Project-X

Thank you for your interest in contributing to Project-X! We appreciate your time and effort.

## Code Style

- Follow **PEP8** guidelines for Python code.
- Use type hints for function signatures.
- Maintain consistent naming conventions.
- Write clear, descriptive commit messages.
- Limit line length to 88 characters.
- Use black for code formatting (optional but recommended).

## Branching and Commits

- Use feature branches named `feature/<short-description>`.
- Use bugfix branches named `bugfix/<short-description>`.
- Commit messages should follow this format:

      <type>(<scope>): <subject>

  - type: feat, fix, docs, style, refactor, test, chore
  - scope: component or file affected
  - subject: short description (max 50 characters)

  Example:

      feat(backend): add new prediction endpoint

## Pull Request Process

1. Fork the repository and create your branch.
2. Make your changes with tests included.
3. Ensure all tests pass locally.
4. Push your branch and open a Pull Request (PR) against `main`.
5. PR title should be concise and descriptive.
6. Include a detailed description of changes.
7. Link related issues if applicable.
8. Wait for code reviews and address feedback promptly.

## Testing Requirements

- Write unit and integration tests for new features.
- Tests should cover edge cases and error handling.
- Use `pytest` framework.
- Run tests before submitting PR:

      pytest --cov=.

- Ensure new code does not decrease coverage.

## Reporting Issues and Security Vulnerabilities

- Use the GitHub issue tracker for bugs and feature requests.
- For security vulnerabilities, please email security@project-x.org directly.

## Contact

If you have questions, reach out via GitHub Discussions or open an issue.

Thank you for helping make Project-X better!
