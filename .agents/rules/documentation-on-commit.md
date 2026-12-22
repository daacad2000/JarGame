---
description: Always update docs/AI_TRAINING_LOG.md before committing or pushing to GitHub.
---

# Documentation on Commit / Push Rule

- Before every `git commit` or `git push` in `JarGame`, update [docs/AI_TRAINING_LOG.md](docs/AI_TRAINING_LOG.md) with:
  1. Date and short summary of what changed (code, weights, or Colab notebook).
  2. Verification / benchmark results (e.g., `dart analyze`, parity checks, paired X/O win rates).
  3. Updated status of completed and upcoming steps in the **Future Steps** checklist.
- Include the updated `docs/AI_TRAINING_LOG.md` in the same commit as the changes it documents.
