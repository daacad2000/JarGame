---
description: Require full technical + plain-language documentation updates before every git commit or push.
---

# Documentation on Commit / Push Rule

Before **every `git commit` or `git push`** in `JarGame`:

1. Update [docs/AI_TRAINING_LOG.md](docs/AI_TRAINING_LOG.md) so it stays **PDF-ready** and complete, including:
   - **Machines & Capabilities Used** (local workstation / Google Colab hardware, CPU/GPU, RAM, versions) if anything changed.
   - **Technical Specifications** (architecture, search depth, features, file sizes, weights).
   - **Win / Loss / Draw & Benchmark Results** (exact game counts, paired X/O scores, throughput/timing).
   - **Plain-Language Activity Log** table — always add a row explaining the new work in normal, non-technical language.
   - **Future Steps (Roadmap)** — check off completed items and add newly planned steps.
2. Include the updated `docs/AI_TRAINING_LOG.md` in the same commit as the changes it documents.
3. Keep the documentation clearly structured for later export to PDF.
