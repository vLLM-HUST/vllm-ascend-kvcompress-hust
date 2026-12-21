# Git commit conventions

English | [简体中文](git-commit.zh.md) | [Documentation](../README.md)

## Subject and body

Keep each commit focused on one logical change. Use an imperative subject, preferably within 72 characters. Choose a descriptive scope such as `perf(triattention): batch TP score reduction` or `docs(benchmark): clarify judge inputs`. A project-style prefix such as `[Perf][Ascend]` is also acceptable.

For nontrivial changes, leave a blank line after the subject. Explain the previous behavior, the change, correctness checks and relevant limitations. Link related issues or reviews. For a performance claim, state the workload, both arms and regressions, and link to immutable [evaluation evidence](../usage/benchmark-originals.md). For a release, name the version and link to the candidate checks.

## Before committing

Review `git status` and `git diff --cached`, preserve existing work and run the [relevant checks](../../CONTRIBUTING.md) plus `git diff --check`. Exclude generated artifacts, prompts, logs, credentials and `dev/`. Use the maintainer-specified identity or repository-local Git configuration. Obtain authorization before amending, pushing or publishing.
