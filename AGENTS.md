# AGENTS.md

## Working rules

1. **Developer requests are authoritative.** `SPEC.md`, `README.md`, and other docs are flexible guidance. If a developer request conflicts with the spec or README, follow the developer and explicitly flag the conflict instead of deferring to the docs.
2. **Data-model gate.** The developer must specify all data structures, configs, and constants before implementation; you are required to refuse to proceed if not provided with adequate data specs. Declare them at module scope or struct level; function-local constants are allowed, but do not declare ad hoc structs or configs inside functions or invent them from `SPEC.md`. If a change needs a new or modified data structure, config, or module constant, stop and ask the developer to specify it.
3. **Docs never override rule 2.** Even when `SPEC.md` defines representations, schemas, configs, or constants, that is not authorization to implement them without developer specification.

## Build, test, and run

- Requires Zig 0.17.1 (uses current `std.process.Init` / `std.Io` APIs; avoid older Zig std patterns).
- `zig build` installs `zig-out/bin/{z,z-scrape,z-validate}`.
- `zig build test` is the only automated verification entrypoint. It runs:
  - the `z` library tests via `src/root.zig` (imports every module's tests),
  - `src/main.zig` tests,
  - `src/scrape/main.zig` tests.
  `validate/` has no unit tests. Tests are colocated `test` blocks in source; there is no per-test build option.
- Run CLI steps with passthrough args: `zig build run -- ...`, `zig build scrape -- ...`, `zig build validate -- --module=.`.
- `zig build` links libc and builds tree-sitter plus the Go/Zig/C grammars from `build.zig`; tree-sitter core/wrapper are vendored in `third_party/tree_sitter` (WASM disabled). Do not modify vendored code for app fixes.

## Repository shape

- `README.md` covers user-facing behavior; `SPEC.md` is a future design spec (analyzer contracts, MCP, model pretraining). Only the analyzer, scraper, and Go differential validator exist today—do not assume MCP/model code from `SPEC.md` exists.
- Analyzer pipeline (`src/analyze.zig`): tree-sitter parse → language frontend → Bonsai AST → CFG → DFG → checks. CFG and DFG are always built; `Result.deinit` owns all allocations.
- Supported languages are only Go, Zig, and C. Ignore `test_files/test.{js,py,rs}`; they have no analyzer support.
- `src/ast/bonsai.zig` is a flat post-order tape; nodes carry kind/data only, with structure implied by kind and tape order (no parent/child links). Node spans live in a separate optional tape (`src/ast/span.zig`) indexed by node ID; synthetic DFG nodes map back to AST origins for diagnostic spans.
- `src/frontend/tree_sitter.zig` holds shared kind/operator tables and the Go lowering; `zig_frontend.zig` and `c_frontend.zig` implement language-specific lowering on top of those tables.
- `src/cfg/` stores blocks/edges in flat arrays with function ranges; `src/dfg/` is an SSA-lite post-order tape using implicit operand-stack bits, explicit operands, and variadic operand sizes.
- `src/report.zig` emits JSON with schema `z.analysis.v1`; keep that stable unless intentionally versioning it.

## `z` CLI gotchas

- Default checks for all languages are unreachable code + unused locals. `--unused` means those two; `--checks=` accepts `unreachable`, `unused`/`unused-local(s)`, `unused-parameter(s)`, `unused-value(s)`, `all`.
- `--no-spans` requires empty checks (e.g. `--checks=`), otherwise analysis returns `SpansRequired`.
- With no paths, `z` defaults to a file under `data/go/ollama/...` (ignored local corpus, not part of the package). Pass paths explicitly in clean checkouts.
- `--manifest` trims lines and skips blank lines and `#` comments. `--json` wraps multiple inputs in an array; single input is one object. `--jsonl` is one object per input. Parse errors still produce a result with `parse_error=true`.

## Validator (`z-validate`)

- Requires a Go toolchain; it compares only `unreachable` and `unused_local` diagnostics against `go vet -unreachable` and `go build -gcflags=all=-e`.
- Offline by default: sets `GOPROXY=off` and `GOFLAGS=-mod=readonly`. Use `--network` to permit module downloads.
- `--corpus` finds `go.mod` files; `--max-modules` defaults to 1, `--max-files` 0 means unlimited. `--strict` exits 1 on any mismatch; `--verbose` prints FP/FN lists.

## Scraper (`z-scrape`)

- Requires non-empty `GITHUB_TOKEN` or `GH_TOKEN`; never persist credentials to `state.json`.
- `state.json` is schema v2 (`tree_shas`). Keep backward compatibility with legacy Go state (`Id`, `Commits`, `allowed_paths`, ignored `api_key`) and its tests (`src/scrape/state.zig`).
- Default suffix filter is `.go,.mod,.sum,.py`. A tree SHA is recorded only after all selected files in that tree are atomically written; preserve this resume semantics.
- Scraper tests use mocked HTTP; no token or network is needed for `zig build test`.
