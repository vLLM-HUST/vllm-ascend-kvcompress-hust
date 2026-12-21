# Ownership and licensing

English | [简体中文](ownership-and-licensing.zh.md) | [Documentation](../README.md)

HUST CGCL maintains this independent Extension Manager plugin. See the [project overview](../../README.md) for the team and [package metadata](../../pyproject.toml) for authors and maintainers.

## Attribution

- The project uses [Apache-2.0](../../LICENSE). Preserve [NOTICE](../../NOTICE), which identifies the TriAttention reference snapshot and the source of the GDN output kernel. The latter also carries the [Flash Linear Attention MIT notice](../../LICENSES/flash-linear-attention-MIT.txt).
- [AoH](https://github.com/ernie-research/AoH) provides the effective-rank classification approach. Record the upstream revision when comparing implementations.
- [Judge definitions](../../scripts/benchmark/pujiang_standard/graders.py) retain prompt provenance and CC BY 4.0 attribution. Refer to each dataset's own terms for access and redistribution.

## What ships

The wheel includes the plugin, manifest and license materials. The source distribution additionally selects documentation, examples, scripts, requirements and tests via [MANIFEST.in](../../MANIFEST.in). Built-in calibration text is part of the generator source.

Four tracked `.pt` files under [artifacts](../../artifacts/) are development or historical inputs. They include two older Qwen2.5-Coder files and two v3 files for Qwen2.5 and Qwen3.5. The directory is excluded from builds. Do not infer distribution rights or deployment suitability from inclusion in Git.

Keep weights, tokenizer files, user corpora, generated statistics and AoH tables, raw prompts, logs and profiles out of release artifacts. For any separately distributed derivative, verify upstream permissions and record model and tokenizer revisions, input source, generator commit, settings and checksums. See [benchmark originals](../usage/benchmark-originals.md) for measured evidence.
