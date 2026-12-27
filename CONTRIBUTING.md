# Contributing to Outbox-RAG

Thank you for your interest in contributing to **Outbox-RAG**! Whether you are fixing a bug, improving documentation, optimizing retrieval, or proposing a new feature, contributions are welcome.

## Ways to Contribute

- **Report Bugs:** Open an issue using the Bug Report template with reproduction steps and logs.
- **Suggest Features:** Open an issue using the Feature Request template or start a thread in [Discussions](https://github.com/theeaashish/Outbox-RAG/discussions).
- **Improve Docs:** Clarify architecture notes, API docs, or setup instructions.
- **Submit Code:** Fix open issues, add tests, or improve worker resilience and retrieval quality.

## Local Setup

1. Fork the repository and clone your fork.
2. Install dependencies and start PostgreSQL (`pgvector`) + Redis:
   ```bash
   make env
   make sync
   make docker-up
   make migrate
   ```
3. Configure `.env` with your `GOOGLE_API_KEY`, `STORAGE_BACKEND=local`, and `CURSOR_SIGNING_KEY`.
4. Start the API (`make dev`), Celery worker, and Celery Beat scheduler as described in [README.md](README.md).

## Pull Request Checklist

Before submitting a PR, please run the quality gates:

```bash
make format     # Format with Ruff
make check      # Lint with Ruff + static type check with BasedPyright
make test-cov   # Run Pytest test suite
make verify     # Full pre-commit verification
```

- Keep PRs focused on a single concern with a clear description.
- Include tests for bug fixes and new behavior.
- Update documentation (`README.md` or `docs/`) when changing API contracts or configuration.
- Never commit secrets, API keys, or `.env` files.

## Companion Frontend

Looking for the Next.js UI? Visit [Outbox-RAG-Frontend](https://github.com/theeaashish/Outbox-RAG-Frontend).

## Code of Conduct

All contributors are expected to follow our [Code of Conduct](CODE_OF_CONDUCT.md).
