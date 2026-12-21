# Contributing

English | [简体中文](CONTRIBUTING.zh.md)

Keep changes focused. Preserve existing work in sibling HUST repositories and reject unsupported runtime combinations explicitly.

## Development setup

Use the [pinned environment](docs/development/environment-installation.md) for an editable install with test tools. Run the commands below from the repository root. Keep the accelerator host stack intact.

## Architecture

- Keep host integration under `host/` and shared request, cache and transaction logic under `runtime/`. Keep method-specific options, artifacts, validation and execution under `methods/<method>/`.
- Register a factory returning `CompressionBackend`. It declares the runtime specification and constructs the worker's `KVCompressionMethod`. Override the backend's provider and scheduler factories for custom lifecycles. Keep method-name branches out of the common provider.
- The provider reads `provider` and `method` and passes the `method_config` JSON object to the backend. Each method validates the options it consumes. See [method architecture](docs/design/methods.md) and [source guide](docs/development/source-reading.md).

## Required checks

Full tests require [verified benchmark originals](docs/usage/benchmark-originals.md) and `VLLM_HUST_BENCHMARK_ORIGINALS`. The frozen evaluation tests also use the sibling protocol checkout described in [standard evaluation](docs/benchmark/pujiang-standard.md). Report missing prerequisites and skipped checks. Some [installed-host tests](tests/test_current_host_contract.py) import Ascend operators that query the NPU architecture even with automatic device loading disabled. They require a working driver and visible devices.

```bash
scripts/set_env.sh run b0 -- env VLLM_PLUGINS='' TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q
scripts/set_env.sh run b0 -- ruff check .
scripts/set_env.sh run b0 -- ruff format --check .
scripts/set_env.sh run b0 -- python -m compileall -q src tests
git diff --check
```

Test changed runtime paths on idle assigned devices. Choose an [evaluation](docs/benchmark/README.md) before measuring performance, report regressions and confirm service processes release their devices. Follow the [commit guide](docs/development/git-commit.md).

## Documentation

Update the English and Chinese pages together. Put operational steps in `usage/`, API contracts in `design/`, developer workflows in `development/` and reproducible protocols in `benchmark/`. Link to existing explanations, example JSON and lock files. When behavior changes, check defaults, examples, commands and links from the [documentation map](docs/README.md), including anchors in both languages.

Keep temporary reports and generated artifacts in ignored local storage such as `dev/`. Follow the [evidence policy](docs/usage/benchmark-originals.md) for measured results.
