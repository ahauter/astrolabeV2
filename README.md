# astrolabev2

A Zig workspace for source analysis and scraping.

- `z` analyzes Go, Zig, and C source files.
- `z-scrape` downloads source trees from GitHub for a language and license.
- `z-validate` compares analyzer diagnostics with the Go toolchain when available.

## Build and test

Requires Zig `0.17.1`.

```sh
zig build
zig build test
```

Installed binaries are written to `zig-out/bin/`. Tree-sitter itself and the Go, Zig, and C grammars are built through `build.zig`; the tree-sitter core and Zig wrapper are vendored under `third_party/tree_sitter` so the build does not depend on its upstream build script.

## Analyzer

```sh
zig-out/bin/z [options] [path ...]
zig-out/bin/z --lang=go --json src/main.zig
zig-out/bin/z --manifest=paths.txt --checks=all --fail-on-diagnostics
```

Run `zig-out/bin/z --help` for all options. The repository includes small fixtures under `test_files/`.

## Scraper

```sh
export GITHUB_TOKEN=...        # GH_TOKEN is also accepted

# Legacy positional form
zig-out/bin/z-scrape ./scraped go

# Equivalent explicit form
zig-out/bin/z-scrape \
  --out ./scraped \
  --language go \
  --license mit \
  --include .go,.mod,.sum,.py \
  --workers 4 \
  --max-pages 10
```

The scraper searches GitHub repositories, fetches branches and commits, walks recursive trees, and downloads blobs whose paths end in one of the configured suffixes. Files are written under:

```text
<out-dir>/<repo-name>/<tree-sha>/<repository-relative-path>
```

Progress is stored in `<out-dir>/state.json`. A tree SHA is recorded only after all selected files in that tree have been written successfully. Interrupted or partially failed trees remain incomplete and are retried on the next run; completed trees are skipped. State is saved atomically after each completed tree.

`--workers` bounds concurrent repositories and HTTP requests. Rate-limit responses (`429`, and `403` responses with exhausted rate-limit headers) are coordinated through one shared gate; transient network and `5xx` failures use bounded retries with backoff.

### State and credentials

- Tokens are read only from `GITHUB_TOKEN` or `GH_TOKEN` and are never written to state.
- Existing legacy state files are readable, including the old `Id`/`Commits` repository fields and `allowed_paths`. The scraper ignores legacy `api_key` values and writes the versioned schema that uses `tree_shas`.
- Within a run, values historically stored as `Commits` are tree SHAs, not commit SHAs; the directory layout and resume behavior preserve that meaning.
- Files are written through temporary files and atomic renames. API paths containing absolute paths, `..`, backslashes, or NUL bytes are rejected.
- Truncated GitHub trees are not recorded as complete.

## Validation

```sh
zig build validate -- --module=.
```

The differential validator expects the Go toolchain to be installed. It compares `z` diagnostics against `go vet` and `go build` for the selected module or corpus.
