# Contributing to Outbox-RAG

Thank you for your interest in contributing to **Outbox-RAG**! Whether you are fixing a bug, improving documentation, optimizing retrieval, or proposing a new feature, contributions are welcome.

## Ways to Contribute

- **Report Bugs:** Open an issue using the Bug Report template with reproduction steps and logs.
- **Suggest Features:** Open an issue using the Feature Request template or start a thread in [Discussions](https://github.com/theeaashish/Outbox-RAG/discussions).
- **Improve Docs:** Clarify architecture notes, API docs, or setup instructions.
- **Submit Code:** Fix open issues, add tests, or improve worker resilience and retrieval quality.

## Local setup

1. Fork the repository and clone your fork. Open a terminal in the project folder.
2. Follow the [local setup guide](README.md#local-setup) to configure `.env`, start PostgreSQL and Redis, and run the migrations. Use a development database for integration tests.
3. Start the API, worker, and scheduler. [Try the PDF walkthrough](README.md#ask-your-first-question) to check that uploads, search, and chat work together.

The local setup uses separate database and Redis containers. The `make docker-up` command runs the production Compose stack and expects an external PostgreSQL database.

## Before opening a pull request

Run the checks from the repository folder.

```bash
make format     # Format Python code with Ruff
make verify     # Check formatting, lint, types, and tests
make test-cov   # Optional coverage report
```

- Keep PRs focused on a single concern with a clear description.
- Include tests for bug fixes and new behavior.
- Update documentation (`README.md` or `docs/`) when changing API contracts or configuration.
- Keep API keys, `.env` files, and local uploads out of Git.

## Companion Frontend

Looking for the Next.js UI? Visit [Outbox-RAG-Frontend](https://github.com/theeaashish/Outbox-RAG-Frontend).

## Code of Conduct

All contributors are expected to follow our [Code of Conduct](CODE_OF_CONDUCT.md).
