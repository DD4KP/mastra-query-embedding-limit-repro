# [BUG] Semantic recall query chunking ignores the embedder maxInputTokens limit

Candidate: `MEMORY-RECALL-QUERY-EMBEDDER-LIMIT-001`.

This project uses only exact-version public npm dependencies. It does not require a Mastra monorepo checkout, an internal package, API keys, or another reproduction project.

## Install and run

Use Node 22.19.0 and pnpm 11.21.0 (the validation runtime). From this directory:

```sh
pnpm install --frozen-lockfile --ignore-scripts
pnpm test
pnpm run envinfo
```

The test asserts the expected/correct behavior. On an affected version, `pnpm test` exits 1 on the behavior-specific assertion after the controls have executed. An installation/import error is not a reproduction.

The pinned public package versions are listed in `package.json` and the exact dependency graph is locked in `pnpm-lock.yaml`. The recorded environment is in [envinfo.txt](envinfo.txt), and the validated runtime output is in [validated-output.txt](validated-output.txt).

Install scripts are explicitly skipped: these reproductions use scripted model/embedding responses and do not load the optional ONNX model runtime or image-processing bindings. The actual local Lance database uses its packaged native library.

The workspace file explicitly permits the exact Mastra dependency releases used here when a local minimum-release-age policy would otherwise reject today's stable release. All dependencies remain pinned by the lockfile; the general age policy is not disabled.

Read `repro.test.ts` for the expected assertion and observed JSON. The paid model boundary is served by a real local HTTP endpoint for Agent cases; the persistence/vector stores and Mastra execution use their real public APIs. The input-limit case counts tokens with the real local `cl100k_base` tokenizer and a deterministic embedder, not a paid provider.
