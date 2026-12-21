# Packaging and release

English | [简体中文](packaging-and-release.zh.md) | [Documentation](../README.md)

## Package contract

Check that [pyproject.toml](../../pyproject.toml), [the import package](../../src/vllm_ascend_kvcompress/__init__.py) and [the extension manifest](../../src/vllm_ascend_kvcompress/manifests/vllm-hust-extension-v0.3.json) agree on the plugin version. The manifest's `0.3-experimental` identifies its schema.

| Interface | Identifier |
| --- | --- |
| Distribution | `vllm-ascend-kvcompress-hust` |
| Python import | `vllm_ascend_kvcompress` |
| Extension Manager | `org.vllm-hust.ascend-kvcompress` |
| General plugin | `ascend_kvcompress` |
| Calibration CLI | `vllm-ascend-kvcompress-calibrate` |

## Build an isolated candidate

Start from a clean candidate checkout and a packaging environment with uv and Twine. Use a new output directory so older distributions cannot enter the check.

```bash
mkdir -p dist
BUILD_DIR=$(mktemp -d dist/candidate.XXXXXXXX) || exit 1
uv build --no-sources --out-dir "$BUILD_DIR"
python -m twine check "$BUILD_DIR"/*.whl "$BUILD_DIR"/*.tar.gz
python -m zipfile -l "$BUILD_DIR"/*.whl
tar -tzf "$BUILD_DIR"/*.tar.gz
sha256sum "$BUILD_DIR"/*.whl "$BUILD_DIR"/*.tar.gz
```

Inspect the actual archives against [distribution boundaries](ownership-and-licensing.md). Verify entry points, manifest, `LICENSE`, `NOTICE` and third-party notices. Check for local documents, raw inputs, weights, calibration files, logs, secrets and `dev/`. The sdist includes matching documents recursively. Check that any procedures advertised for the sdist have their required data files.

## Validate and publish

1. Install the exact wheel with `--no-deps` in a separate matched host without the checkout on `PYTHONPATH`. Verify plugin discovery, [activation and rollback](../usage/configuration.md), including Manager validation, configuration, enable, check, disable and forget.
2. Run [contribution checks](../../CONTRIBUTING.md), NPU numerical smoke tests and the declared serving scenarios. Freeze source and host revisions, device layout, model, method artifact hashes and workload settings. Select the [evaluation](../benchmark/README.md) and acceptance metrics in advance. Retain failures and regressions under the [evidence policy](../usage/benchmark-originals.md).
3. Check the package index for the exact version. Never replace a published version. Rebuild and revalidate after changes. Commit, push and publish only as authorized, following the [commit guide](git-commit.md). Keep tokens out of arguments, logs and files in the repository.
