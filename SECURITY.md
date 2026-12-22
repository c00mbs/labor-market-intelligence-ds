# Security Policy

## Scope
This project runs entirely on fictional, template-generated data with the
Python standard library. It makes no network calls, holds no credentials,
and stores no personal data.

## Reporting a vulnerability
Please open a private security advisory on the repository (or contact the
maintainer directly) rather than filing a public issue with exploit details.
Include a minimal reproduction and the Python version used.

## Design choices that matter for security
- **No third-party runtime dependencies** — the supply-chain surface is the
  Python standard library alone.
- **Input validation with quarantine** — malformed postings are rejected
  with a recorded reason (`lmi.ingest`), never executed or silently trusted.
- **No `eval`/`exec`, no pickle, no shelling out** anywhere in `src/`.
- **Deterministic outputs** — fixed seeds make unexpected behavior diffable.
- Fake-posting detection output is advisory: a probability plus named flags
  for human review, never an automated accusation against a real employer.

## Supported versions
The latest release on the default branch is supported.
