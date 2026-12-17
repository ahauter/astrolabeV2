# Astrolabe Structural Analysis and Pretraining Specification

Status: **Draft for review**
Scope: analyzer representation, MCP surface, structural pretraining, and the two-level code encoder.

This document describes the intended system. It does not prescribe implementation files yet.

## 1. Goal

Build a code analysis system whose primary outputs are:

1. Exact structural program facts exposed through MCP:
   - ASTs
   - CFG and DFG graphs
   - function definitions and call sites
   - static call stacks / call chains
   - concurrency contexts, concurrency events, task segments, and event ordering constraints
   - structural and system-level side-effect annotations

2. A small BERT-style structural encoder trained to detect:
   - repeated or near-repeated logic
   - risky behavior and possible vulnerabilities
   - structural patterns and anomalies
   - token/statement-level issues with function-level context

The token encoder learns from AST input only. CFG, DFG, call/concurrency relationships, and side-effect annotations are **supervision targets and MCP outputs**, not token-encoder inputs. A flattened call/concurrency context is an input to the function-level encoder; the raw graph structures are never fed directly into the token encoder.

## 2. Non-goals and boundaries

- The auxiliary graph and concurrency-event decoders are **pretraining-only**. They are not part of inference, MCP, or the product architecture.
- MCP serves graphs and contexts produced by the analyzer, not graphs hallucinated or reconstructed by the model.
- Exact compiler diagnostic parity is not a primary goal. Go/Zig compiler behavior is a useful reference for validating CFG/reachability facts.
- Runtime call stacks and runtime traces are not product inputs initially. Call stacks and concurrency contexts are static paths/structures derived by the analyzer. Runtime traces may be collected separately as dataset labels/validation samples, not as runtime dependencies.
- Concurrency scheduling is not assumed to have a single canonical total order. Concurrency ordering targets are partial orders/happens-before constraints unless a target is explicitly a sampled or fully synchronized execution.
- Shadowing is not a core target unless it is explicitly needed as a structural label or MCP query.
- `panic` and `goto` are in scope because they affect CFG correctness and target quality.

## 3. System overview

```text
SOURCE CODE
    │
    ▼
ANALYZER
    ├─ AST / Bonsai
    ├─ CFG
    ├─ DFG
    ├─ function definitions and call sites
    ├─ side-effect annotations
    ├─ static call stacks
    └─ concurrency events / task contexts / happens-before constraints
             │
             ├──────────────► MCP tools (exact analyzer facts)
             │
             ▼
MODEL INPUT / TARGETS

AST tokens + side-effect flags
    │
    ▼
Token encoder → token states H
    │
    ├─ attention pooling by function → base function vectors f
    │
    └─ function vectors arranged as flattened bounded concurrency context
       (single call stack is the common special case)
                │
                ▼
       Function-level encoder → contextual frame states G
                │
                ▼
       Prediction fusion: H + G
                │
                ├─ token/span-level predictions
                ├─ function-level predictions
                └─ call/context predictions

AUXILIARY PRETRAINING ONLY

H + G (target function)
    │
    ├──► Parallel CFG/DFG graph decoder
    │       ├─ CFG node labels, edges, effect vectors
    │       └─ DFG value labels, edges, effect vectors
    │
    └──► Concurrency event/order decoder/head
            ├─ event nodes, task assignment, effects
            ├─ happens-before edges
            └─ parallel/unordered relations
```

## 4. Analyzer representation contracts

### 4.1 AST / Bonsai input

The normalized Bonsai AST remains the common, language-neutral syntax representation.

Each AST node contributes one model token with:

- node kind
- operator/literal type or normalized identifier/value token
- depth
- child/role position
- owning function ID (or global scope)
- source span and AST node ID
- side-effect bitset (zero when none)

#### DFS flattening

Each AST is flattened using a deterministic left-to-right depth-first order.

To make the sequence structure-preserving, the serialization must include one of:

- explicit open/close or subtree-end markers, or
- enough structural metadata (kind/arity plus depth/role embeddings) to make the traversal unambiguous.

The recommended representation is pre-order DFS with explicit structural delimiters and depth/child-role embeddings.

Every token must map back to:

```text
token position → AST node ID → source span → owning function ID
```

#### Function ownership

- Function subtrees are contiguous under a source-order DFS.
- Every function has a stable per-file function ID.
- Tokens belong to their innermost function by default.
- For nested functions, closures, and lambdas, the representation may also record the enclosing function stack. The pooling policy for nested functions must be explicit.
- Top-level/global tokens are assigned to a `GLOBAL` bucket rather than an arbitrary function.

#### Canonicalization

The model representation should separate structure from raw naming where possible:

- node kind and role tokens are vocabulary tokens
- operators are operator tokens
- literals are represented by literal kind, optionally with values
- identifiers can be normalized to local/parameter/global/member roles for structural pretraining, with raw names available in MCP/source views

Canonicalization must preserve enough information for repeated-logic detection while preventing memorization of project-specific names.

#### Sequence boundaries

The token encoder may process one function at a time or pack multiple functions with masks. Regardless of batching, function ownership masks must exist for every token so that per-function attention pooling is exact.

Concrete batching and sequence-length policy are open for review.

### 4.2 Side-effect annotations

Side effects are part of the AST input representation and must also match CFG/DFG targets.

There is one canonical effect schema shared by AST, CFG, DFG, and MCP.

#### Taxonomy

Effects are modeled along resource and operation axes, with cross-cutting modifiers.

Proposed resource/operation groups:

| Resource | Operations |
|---|---|
| memory | allocate, reallocate, free, read, write |
| file | open, read, write, close, delete, rename, stat |
| network | connect, listen, accept, send, receive, close, dns |
| synchronization | lock, unlock, atomic-load, atomic-store, atomic-rmw, wait, signal |
| thread | spawn, join, detach, yield |
| channel/queue | send, receive, select |
| process | fork, exec, exit, signal, env, cwd |
| other | console/io, syscall, ffi, clock/time, random |

Cross-cutting flags:

- `may_block`
- `may_fail`
- `may_terminate`
- `unknown_external`

A compact bitset is used per AST node for model input and compact target vectors. Detailed records may be stored in a side table for provenance/resource pairing.

#### Direct vs inferred effects

- **Direct effects:** syntax-local facts attached to relevant AST nodes, e.g. a direct call to `malloc`, `fopen`, `Lock`, `go`, or an atomic operation.
- **Inferred effects:** transitive or interprocedural effects derived from function summaries and call resolution. These are a later layer and must retain provenance.

Do not mix inferred effects into the initial direct target labels without provenance.

#### Propagation contract

The same effects must be derivable across representations:

1. **AST node**
   - carries direct effects for its construct/API mapping

2. **DFG value**
   - inherits effects from its AST origin (`dfg.origin`) and op kind
   - call values carry the effects of the call
   - store/atomic/etc. values carry their appropriate operation effects

3. **CFG block**
   - effect set is the deterministic aggregation (union) of direct effects on member AST nodes
   - function summaries are deterministic unions over blocks/calls, with separate direct versus transitive provenance

4. **Decoder target**
   - every emitted CFG/DFG node has an effect vector aligned with the analyzer-derived reference effect vector

There must be no independent hand-labeling of effects for target generation.

#### Language-specific annotation

Direct effects require per-language API/construct mapping tables:

- **Go:** allocation (`make`/`new`), file/network I/O, `sync`, `sync/atomic`, goroutine spawn, channel send/receive, `time`, `os` process/env, panic.
- **Zig:** allocator methods, filesystem/network APIs, atomics, threads, synchronization primitives, process APIs.
- **C:** allocation/reallocation/free, stdio/file APIs, sockets, pthreads, mutexes, atomics, syscalls, FFI/asm.

Flags are language-neutral facts; risk interpretation is language-aware (for example, Go GC changes what “missing free” means).

## 5. Function, call-stack, and concurrency model

### 5.1 Function table

Each function record contains:

- stable function ID (per file/module)
- language
- name and qualified name (or synthetic name for lambdas)
- function kind: function, method, closure, lambda, nested function
- definition AST node and source span
- parameter/return signature metadata
- CFG function range and DFG function range
- owning type/class/module and enclosing function, if any
- direct effect bitset/summary and optional inferred summary

### 5.2 Call-site table

Each call site contains:

- call-site ID
- caller function ID
- callee expression/calleeAST node
- argument values/references
- source span
- call kind: direct, method, interface/possible, callback, external, unknown
- resolved target function IDs and resolution confidence/provenance

Resolution phases:

1. Same-file direct resolution.
2. Module/package/import resolution across files.
3. Conservative handling of indirect calls, function pointers, interfaces, and callbacks.

Unresolved calls remain explicit unknowns; they are not silently dropped or guessed.

### 5.3 Static call stacks

A static call stack is the single-task special case of a concurrency context. It is an ordered chain of frames from a root/caller toward a current function:

```text
frame 0 (root) → frame 1 → ... → target frame
```

Each frame includes:

- function ID
- pooled function vector (model input)
- stack depth/index
- call-site ID in the caller that leads to this frame
- call-edge kind and resolution certainty
- recursion/cycle marker if the function already appears earlier in the stack
- optional argument/return summary

Flattening a call stack produces a canonical frame sequence with explicit frame boundaries and metadata embeddings. It never includes arbitrary sibling functions from the file.

Stack construction rules to define:

- max stack depth
- max stacks per function
- sampling strategy from callers/entry points
- recursion cutoff/back-edge marking
- handling of multiple callers and indirect call targets
- deterministic ordering and deduplication

A function with no resolved callers uses a single-frame stack unless configured otherwise.

**Review question:** whether the target function is always the last/deepest frame, or whether stacks may pass through the target to callees. The proposed default is a root-to-target stack ending at the target frame.

### 5.4 Concurrency events and ordering constraints

Parallel, threaded, callback, and async/await code cannot be represented by one call chain alone. The analyzer must extract bounded concurrency contexts containing task segments, events, and ordering constraints.

#### Task segments

A task segment represents one synchronous execution context (thread, goroutine, async task, callback invocation, or analogous unit):

- task/segment ID (local to the context)
- parent task ID and entry edge: sync call, async call, spawn, callback, resume
- entry/spawn/call site
- task kind: sync, async, spawned, callback, event-loop task
- frames belonging to the task

#### Concurrency events

Events are explicit structural nodes anchored to source positions:

```text
ConcurrencyEvent {
  id
  task_id
  event_type: spawn | start | await | resume | send | receive |
              lock | unlock | join | detach | complete
  function_id
  ast_origin / source span
  target_task_id?
  sync_object / channel / mutex / primitive?
  effect flags
  certainty: definite | possible | unknown
}
```

Language mappings:

- **Go:** `go` statement, goroutine start, channel send/receive/select, `sync.WaitGroup`, mutexes, atomics, context cancellation.
- **Zig:** thread spawn/join/detach, mutex/condition/atomic operations, event-loop/task primitives where available.
- **C:** `pthread_create/join`, fork, mutex/condition/atomic operations, callback registration/invocation; library-specific threading marked unknown where unresolved.
- Future languages map promises/async-await/futures/event loops/task groups onto the same event model.

#### Ordering constraints

Static logical ordering is represented as a partial order / happens-before DAG, not one fixed total event sequence.

Event ordering edge kinds:

- `program_order` within one task
- `spawn_to_start`
- `completion_to_continue` (join/await)
- `send_to_receive`
- `lock_to_unlock`
- `await_to_resume`
- `registration_to_callback`
- `complete_to_join` / `complete_to_await_resume`

For pairs that are not ordered by happens-before, record:

- `parallel` / `unordered` if known independent
- `unknown` if static resolution is insufficient

Nondeterministic scheduling means independent concurrent events may appear in many valid linearizations. A single total sequence is not ground truth for concurrent code.

#### Event-order dataset sources

Three label sources are supported:

1. **Static analyzer constraints (primary):** automatically derived happens-before events and edges; no manual labeling for the structural partial order.
2. **Runtime traces (secondary):** instrumented executions produce observed schedules, used as samples/validation, not canonical truth. Multiple runs may produce different valid linearizations.
3. **Synthetic concurrent programs:** controlled spawn/join/channel/lock patterns with known partial orders and scheduled traces.

Manual labeling is reserved for validating ambiguous language/runtime semantics, library synchronization behavior, and small benchmark sets. Manual labels should annotate constraints or ambiguity, not arbitrary total schedules.

### 5.5 Flattened bounded concurrency context

A function-level model input is a **flattened bounded concurrency context**, not arbitrary functions from a file.

A context includes:

- the target task’s call stack
- spawn/async/callback ancestry from parent tasks
- relevant frames around the spawn/call site in the parent
- directly synchronizing peer tasks, sampled when bounded
- concurrency events and relation tokens for cross-task edges

#### Flattening

Flattening uses explicit task-segment boundaries, frame boundaries, events, and relation tokens. Example:

```text
<CTX_START>
<SEG id=0 parent=none kind=task>
  <FRAME f=main>
  <FRAME f=serve>
  <EVENT kind=spawn target_seg=1 fn=handleConn site=42 effects=thread_spawn>
</SEG>
<SEG id=1 parent=0 kind=spawn edge=spawn>
  <FRAME f=handleConn depth=0>
  <FRAME f=processRequest depth=1 target>
</SEG>
<REL kind=spawn src_seg=0 dst_seg=1 site=42>
<CTX_END>
```

Frame/event sequence metadata includes:

- function vector
- task ID and parent task ID
- task-segment embedding
- within-task depth/position and cross-task/spawn depth
- edge-to-parent kind
- call-site/spawn-site metadata
- recursion/cycle marker
- event kind and effect flags
- relation tokens tying cross-task events together

#### Bounds

Contexts must be bounded:

- max tasks/segments per context
- max frames per task and total frames/events
- max depth/spawn depth
- sample sibling tasks instead of including all
- recursion/repetition cutoffs
- deterministic canonical serialization for analyzer/MCP

#### Ordering and permutation semantics

- Within-task program order is semantic.
- Parent/ancestry and causal/synchronization relations are semantic.
- Sibling concurrent task segments are unordered with respect to each other; their serialization order is arbitrary.
- Concurrent sibling order may be permuted for training augmentation/consistency objectives.
- Non-concurrent/sequential reordering must remain distinguishable and can be used as a negative control.

Global flattened positions must not be the only positional signal for sibling tasks, otherwise permutation consistency conflicts with positional encoding. Use within-task position, depth, task/segment role, and relation embeddings as the primary structural positions.

## 6. Model architecture

### 6.1 Token encoder

- Small bidirectional BERT-style transformer.
- Input: flattened AST tokens plus side-effect feature embeddings.
- Input embedding is the sum/projection of:
  - node kind/value/operator embedding
  - depth and child-role embedding
  - position embedding
  - language/representation metadata
  - side-effect bitset projection
- Output: token states `H`.

Side-effect flags are input features, not added as one separate token per flag.

### 6.2 Attention pooling by function

For each function, mask its owned token states and apply learned attention pooling:

```text
f_function = masked_attention_pool(H, function_mask)
```

The pooling query can be learned and may be conditioned on function metadata. Mean/max pooling can be baselines.

Nested-function pooling policy must be specified before training.

### 6.3 Function-level encoder

Input is a **flattened bounded concurrency context** built from pooled function vectors and structural metadata, not arbitrary functions sampled from a file.

A single synchronous call stack is the common single-task case. Multi-task contexts include task segments, concurrency events, and cross-task relation tokens.

The function-level encoder is a transformer over the flattened context with:

- frame and event token embeddings
- task/segment and parent-relation embeddings
- within-task position/depth and spawn-depth embeddings
- call-site, spawn-site, and edge-kind metadata
- relation-token embeddings for cross-task synchronization
- function pool vectors
- optional module/language metadata

Structural positions (within-task position, depth, task role) are primary; global flattened index is not the only positional signal because sibling tasks may be permuted.

Output: contextual state `G_i` for each frame/event, including target function frame `t`.

For the target function at frame `t`, `G_t` is its call/concurrency-context representation.

### 6.4 Prediction fusion

Predictions use **both** token states and function-level states:

```text
prediction_representation(token i in function t)
    = fuse(H_i, G_t)
```

Fusion options:

- projection and concatenation
- FiLM / adaptive normalization of token states by function state
- token states cross-attending to the function state
- function state prepended as a memory token

Function-level heads may pool the fused token representations and/or combine with `G_t`.

This applies to both token/span-level outputs and function-level outputs. Function-level encoding alone is never the only prediction signal.

### 6.5 Auxiliary parallel graph decoder (pretraining only)

The decoder exists only during pretraining. It is discarded or unused at inference and is not callable through MCP.

It is **non-autoregressive/batch-decoded**:

- all CFG/DFG node queries and edges are predicted in parallel for a batch
- no serialized graph token generation order
- variable-size outputs are handled with masks and optionally learned query slots
- padding is excluded from all losses

#### Conditioning

Decoder queries cross-attend to:

- token states `H` for the function
- the function-level state `G` for its target frame position in the call/concurrency context

#### Query space

Prefer AST-anchored queries:

- CFG queries anchored to statement/control AST nodes/blocks
- DFG queries anchored to expression/identifier AST origins
- extra synthetic query slots for values/blocks without a clean origin (`phi`, implicit parameter, external, missing)

Alternative: learned query bank with bipartite matching. This is more complex and should only be used if anchored queries cannot represent the target.

#### Outputs

For each graph node query:

- node class/kind
- AST origin/anchor
- effect bitset (multi-label)

For each candidate query pair:

- edge existence
- edge kind/type

CFG edge kinds include jump, true/false branch, back edge, break, continue, return, exception, goto.

DFG edges include def-use, operand, phi-input, and call operand links.

#### Target alignment and losses

- Node kind cross-entropy.
- Origin/anchor alignment loss or pointer loss.
- Edge existence binary cross-entropy/weighted loss and edge-kind cross-entropy.
- Effect bitset multi-label BCE.
- Optional consistency loss/check requiring emitted graph-node effects to match deterministic analyzer-derived effects for that AST anchor/aggregation.
- Edge imbalance must be handled with sampling/weighting; report precision/AP/F1 rather than accuracy alone.

CFG and DFG can use a shared decoder with task-prefix embeddings or separate lightweight heads. The query space and side-effect schema are shared.

### 6.6 Auxiliary concurrency-event decoder/head (pretraining only)

Concurrency event/order prediction is an auxiliary pretraining target and is not used at inference or through MCP.

Preferred formulation is a **parallel event-graph decoder/head**:

- event queries anchored to concurrency events/task frames
- outputs: event type, task ID/role, function/AST anchor, effect vector
- pairwise outputs: happens-before / ordering edge kind, `parallel/unordered`, `unknown`

This fits the batch/non-autoregressive decoder and represents nondeterministic concurrency without choosing one fake total order.

A sequence-emitting event decoder is an optional secondary objective:

- targets are sampled valid linearizations of a partial order, or deterministic event orders from fully synchronized/simple cases
- loss must accept valid alternate orders (partial-order validity or set/matching loss), not exact sequence matching against an arbitrary schedule
- sequence generation must not be used as the primary concurrency target

## 7. Pretraining objectives

### 7.1 Token/AST objectives

- masked AST token/kind/value prediction (baseline)
- optional structural corruption of AST subtrees
- optional masked side-effect prediction (mask effect bits and predict them)

### 7.2 Graph decoder objectives

- CFG/DFG node kind, edge, and effect reconstruction in parallel
- effect consistency between emitted graph nodes and AST-derived reference effects
- CFG and DFG as separate task modes

This is auxiliary pretraining only; evaluation uses reconstruction metrics, but downstream representations are what matter.

### 7.3 Concurrency event-order objectives

Concurrency event and ordering targets supplement the single-function graph targets.

Primary objective:

- predict event nodes (type, task, function/span anchor, effect bits)
- predict happens-before/ordering edges between event queries
- predict `parallel/unordered` or `unknown` where no definite ordering exists

This is trained with the parallel event decoder/head and is pretraining-only.

Secondary/optional objective:

- emit a valid event sequence from sampled valid linearizations of the partial order
- only use cases with semantically determined order or order-validity/matching losses
- never train against one arbitrary schedule as if it were the only correct answer

Dataset labels come from:

- analyzer-derived concurrency events and static happens-before constraints (primary)
- runtime traces from instrumented/synthetic programs as sampled observed schedules (secondary, not canonical truth)
- synthetic programs with controlled synchronization and known valid partial orders
- manual validation only for ambiguous runtime/library semantics and benchmark curation

Ordering evaluation uses constraint recovery and violation rate, not exact schedule accuracy.

### 7.4 Function-level objectives

The function-level encoder is pretrained on flattened bounded concurrency contexts (single synchronous call stacks are the common case).

#### A. Masked concurrency-context / property prediction

Mask:

- individual frames
- contiguous substacks or task segments
- caller prefix or callee suffix frames
- concurrency events/relations in the context
- AST subtrees within a frame while retaining partial frame content

Predict:

- function structural summaries (CFG/DFG statistics/pattern descriptors)
- side-effect bitsets/effect summaries
- function kind, arity, call metadata
- call targets/relationships where available
- optional full-function latent representations

Property prediction is the stable baseline and avoids embedding collapse.

#### B. JEPA / EMA latent prediction

- Online path: masked concurrency context and/or partially masked AST frames
- Target path: EMA of token encoder + pooling + function-level encoder on the complete context
- Predictor: predicts target frame latents at masked positions from visible frames/tasks, depth, and call/spawn context
- Stop-gradient on target latents
- Loss: normalized smooth L1 or cosine distance
- EMA decay schedule and anti-collapse monitoring/regularization

Prefer masking only parts of a frame or using meaningful caller/callee/spawn context so the target is not underdetermined. Predicting an entire unseen function solely from unrelated functions is not a valid default objective.

#### C. Contrastive repeated-logic objective

- Two augmented views of the same function/concurrency context as positives
- Different functions as negatives
- Contextual frame vector and/or context-normalized function vector used for similarity
- InfoNCE or soft-label contrastive loss
- Helps function-level retrieval/clone detection across files, where a single concurrency-context encoder cannot compare functions across unrelated contexts directly

Suggested training order:

1. auxiliary function property heads
2. masked concurrency-context JEPA with partial observability
3. concurrent-task order consistency
4. contrastive repeated-logic objective
5. joint fine-tuning with prediction heads

### 7.5 Concurrent task-order consistency

Concurrent sibling task segments have no semantic serialization order. Use permutation consistency as a pretraining objective/round.

#### Permute

- only independent sibling task segments/subtrees within the same parallel/spawn scope
- remap segment IDs and relation tokens consistently
- preserve all causal, parent/child, synchronization, and program-order relations
- do not permute frames within a task, synchronous/await causal chains, or ancestors

#### Invariance/equivariance loss

- Encode the original context (EMA/stop-gradient target) and one or more permuted contexts (online encoder).
- Target frame representation should be invariant:

```text
G_target(permuted context) ≈ G_target(original context)
```

- Stronger frame-equivariance objective: every matched frame-instance embedding maps to its corresponding embedding in the permuted context, matched by stable frame-instance ID rather than sequence position.
- Use normalized cosine/smooth-L1 latent loss against the EMA target; optional predictor and anti-collapse regularization.
- Auxiliary property/effect predictions for the same frame should agree across permutations.

#### Guardrails

- Positional encoding must use within-task position/depth/task-role/relation embeddings rather than relying on global flattened indices for sibling tasks.
- Keep a negative-control objective: reordering non-concurrent/sequential frames must affect the representation or violate predicted ordering/relation targets.
- Combine with mask/JEPA/property objectives and monitor feature variance/rank to prevent constant embeddings.
- Apply as a staged augmentation/round after basic call-stack/function semantics are trained; sibling serialization order is arbitrary, not semantic.

## 8. MCP surface

MCP tools use exact analyzer data only. The decoder does not participate.

Proposed tools/queries:

- `find_function(name/location)`
- `get_function_info(function_id)`
- `get_cfg(function_id)`
- `get_dfg(function_id)`
- `get_callers(function_id)` / `get_callees(function_id)`
- `get_call_stacks(function_id, max_depth, max_stacks)`
- `get_concurrency_context(function_id, bounds)`
- `get_concurrency_events(function_id / context_id)`
- `get_event_order_constraints(context_id)` / `get_event_order(context_id)`
- `get_side_effects(function_id / node_id)`
- `find_functions_with_effects(filters)`
- `find_structural_patterns(query)`
- `get_neighborhood(function_id, ...)`

MCP response requirements:

- stable IDs and source spans
- explicit truncation/pagination
- graph nodes/edges with provenance, especially for effects and indirect calls
- bounded token/size output
- direct analyzer results for CFG/DFG/call stacks/concurrency events/effects
- explicit certainty/provenance for indirect calls and concurrency edges
- latency budgets that require linear extraction and indexed CFG-block/function lookups

## 9. Data, labels, and evaluation

### Data pipeline

- Extract from scraped repositories.
- Split train/validation/test by repository and, where possible, by time, not by random function.
- Deduplicate near-identical files/functions.
- Balance languages, function sizes, and graph shapes.
- Use canonical AST tokens and normalized identifiers.
- Generate labels from:
  - compiler/vet diagnostics as weak labels
  - CFG/DFG/effect targets
  - structural summaries
  - concurrency events and static happens-before/ordering constraints
  - runtime traces / synthetic concurrent programs as sampled schedules (not canonical total orders)
  - synthetic mutations and invariants
  - repeated-logic pairs
  - vulnerability/issue datasets where available and reliable

### Evaluation

Representation/pretraining:

- CFG/DFG node/edge/effect reconstruction precision, recall, AP, F1
- effect consistency rate
- concurrency event type/task/anchor accuracy
- happens-before edge precision/recall/AP/F1, constraint coverage, and violation rate
- `parallel/unordered/unknown` relation classification
- order consistency across multiple sampled schedules/permutations
- masked concurrency-context/frame prediction accuracy
- function retrieval/clone metrics
- feature variance/effective rank/kNN collapse checks
- linear probe / fine-tuning on:
  - repeated logic
  - side-effect classification
  - risky-pattern/vulnerability classification
  - function-level structural queries

Ablations:

- AST only vs AST + side-effect flags
- CFG target only vs DFG target only vs both
- decoder pretraining on/off
- function-level encoder with/without call-stack/concurrency context
- JEPA vs property prediction vs contrastive
- concurrent event-order objective on/off
- permutation-consistency loss on/off and with/without negative-control order sensitivity
- token-level vs fused token+function predictions
- call-stack/concurrency-context depth, bounds, and masking policies

MCP:

- exactness against analyzer
- bounded output and query latency
- behavior on unresolved calls, recursion, malformed paths

## 10. Implementation priorities

1. **CFG/DFG/function structural contracts and AST tokenization**
   - deterministic DFS token serializer
   - function ownership and token→AST→span mapping
   - side-effect taxonomy and direct AST annotations
   - deterministic CFG/DFG/function effect propagation

2. **Indexed extraction**
   - CFG-block → AST-block lookup table/index
   - eliminate repeated full-AST scans in unreachable analysis
   - function/call-site tables with stable IDs
   - linear target generation for batch datasets

3. **Call-stack and concurrency-context construction**
   - direct call resolution first
   - call graph and stack sampling/flattening rules
   - concurrency event extraction: spawn/async/await/join/channel/lock/callback
   - task segments, parent/entry edges, relation tokens
   - static happens-before/ordering constraints and `parallel/unknown` labels
   - recursion/indirect-call handling and bounded context sampling
   - exact MCP call-stack/concurrency-event queries

4. **Graph/concurrency target extraction and decoder baseline**
   - CFG/DFG node/edge/effect target datasets
   - AST-anchored query schema
   - parallel decoder node/edge/effect heads
   - consistency checks against analyzer-derived effects
   - parallel concurrency event/order head with happens-before/parallel/unknown targets
   - optional sequence-emission objective only with valid linearization/order-validity loss

5. **Two-level encoder baseline**
   - token encoder + per-function attention pooling
   - concurrency-context function-level encoder
   - token + function fusion prediction heads

6. **Function-level pretraining**
   - property prediction heads
   - masked concurrency-context JEPA/EMA latent prediction
   - concurrent task-order permutation consistency
   - contrastive repeated-logic training

7. **MCP and evaluation harness**
   - exact graph/concurrency queries, bounded output, latency checks
   - held-out repository evaluation, order/constraint metrics, and ablations

8. **Selective correctness hardening**
   - `panic` as non-returning flow
   - `goto` label/target handling
   - CFG granularity policy
   - shadowing only if explicitly included as a target/query

## 11. Review checklist / open decisions

1. **Call-stack and concurrency-context definition**
   - Confirm root-to-target stack with target as final frame.
   - Decide whether callee continuations are sampled separately or included after the target frame.
   - Decide max depth, number of stacks/contexts per function, and recursion policy.
   - Define which concurrent sibling tasks are included/sampled around a target task.

2. **Token encoder input batching**
   - One function per sequence vs multiple packed functions with function masks.
   - Confirm sequence length budget and chunking/overlap policy.

3. **DFS serialization**
   - Explicit close/subtree-end tokens vs depth/role-only representation.
   - Identifier normalization and whether raw names are ever model input.

4. **Side-effect taxonomy**
   - Finalize exact bitset/operation names.
   - Confirm direct-only initial targets and when inferred/transitive effects become targets.
   - Define language-specific API mapping tables and unknown-external policy.

5. **CFG target granularity**
   - Statement/control-node CFG relations vs explicit basic-block query slots.
   - How block boundaries/membership are predicted and reconstructed.

6. **DFG synthetic elements**
   - Query slot policy for `phi`, implicit parameters, external/missing values.
   - Whether DFG values or AST expression origins are the primary target unit.

7. **Function-level input details**
   - How much call-site metadata/token information a frame carries beyond its pooled function vector.
   - Whether function metadata is a prefix token, a frame feature, or both.

8. **JEPA target**
   - Target is EMA contextual frame state vs pooled full-function state vs both.
   - Mask scope: frame/task-segment-only, partial AST-in-frame, or both.
   - Anti-collapse regularization choice and target normalization.

9. **Decoder conditioning**
   - Cross-attend to token states only, or token states plus target frame state `G_t`.
   - Shared CFG/DFG decoder vs separate task heads.
   - Shared vs separate concurrency-event/order head.

10. **MCP scope**
    - Exact tool names/transport/schema and output size/latency targets.
    - Whether model-assisted search tools are separate from exact analyzer tools.

11. **Concurrency event taxonomy and static ordering**
    - Finalize event types and language mappings (spawn/await/join/channel/lock/callback/etc.).
    - Define which happens-before edges are definite vs possible/unknown.
    - Decide how library/runtime primitives are modeled and when unresolved concurrency gets `unknown_external`.

12. **Concurrency permutation policy**
    - Define eligible permutation groups and whether synchronization edges allow serialization reordering.
    - Define frame-instance matching for recursion/multiple occurrences.
    - Define negative-control sequential reorder tasks and permutation consistency loss weighting.

13. **Event-order decoder target**
    - Confirm parallel partial-order event graph as primary and sequence emission as optional.
    - Define order-validity/matching loss if sequence emission is used.
    - Define static constraints vs runtime-trace sampling dataset policy and manual-label validation scope.

14. **Concurrency context bounds and positional encoding**
    - Finalize default bounds for tasks/segments/frames/events and sibling sampling.
    - Confirm within-task position/depth/task-role/relation positional scheme.
    - Decide how context serialization classifies tasks as ancestor, sibling, or synchronizing peer.

15. **Concurrency MCP surface**
    - Finalize `get_concurrency_context`, `get_concurrency_events`, and `get_event_order_constraints` schemas and limits.
    - Decide whether MCP returns only static constraints or optionally attached sampled runtime-trace annotations.

## 12. Related work, differentiation, and A/B hypotheses

This section maps each major spec component to the closest supporting research, states how this spec differs, and defines a controlled A/B test to confirm the design choice adds value.

The literature comparison is intentionally not a claim of full novelty. Code-representation and vulnerability-detection research is broad and fast-moving; a broader survey should be done before publication or a major resource commitment.

### 12.1 Key references by spec area

#### AST representation and structural encoding

- **CodeBERT** — BERT-style masked pretraining on source code and natural language.  
  https://arxiv.org/abs/2002.08155
- **GraphCodeBERT** — data-flow-aware code representation and graph-guided attention.  
  https://arxiv.org/abs/2009.08366
- **AST-T5** — AST-aware segmentation and AST subtree corruption for encoder-decoder pretraining.  
  https://arxiv.org/abs/2401.03003
- **StructCoder** — structure-aware encoder and decoder with auxiliary AST-path and DFG-edge prediction.  
  https://arxiv.org/abs/2206.05239
- **DISCO** — local AST type context and program-contrast pretraining for similarity/vulnerability tasks.  
  https://aclanthology.org/2022.acl-long.436/
- **Tree-Transformer** — tree-structured attention and pooling for program node/tree representations.  
  https://arxiv.org/abs/2208.08643
- **HELoC** — hierarchical contrastive AST representation learning.  
  https://doi.org/10.1145/3524610.3527896

**What matches:** structural code models, AST-aware pretraining, hierarchical pooling, and contrastive representation learning.

**How this spec differs:**

- The token encoder consumes AST only, flattened by left-to-right DFS, with explicit structure/position metadata.
- System side-effect flags are embedded on AST tokens as input features.
- Attention pooling creates function vectors, and the function-level encoder consumes flattened call/concurrency contexts rather than arbitrary file-neighbor functions.
- Token states and function-level states are fused for predictions; function-level encoding alone is not the prediction path.

#### Source-only CFG/DFG prediction and graph supervision

- **PDBERT** (ICSE 2024) — predicts statement-level control dependencies and token-level data dependencies from source only, alongside MLM.  
  https://arxiv.org/abs/2402.00657
- **FAIR** — CFG/DFG flow-type prediction on compiler IR, including edge-type prediction.  
  https://arxiv.org/abs/2309.04828
- **GraphCodeBERT** — uses DFG as input and trains edge-prediction/node-alignment objectives.  
  https://arxiv.org/abs/2009.08366
- **StructCoder** — decoder-side auxiliary DFG-edge prediction and AST-path prediction.  
  https://arxiv.org/abs/2206.05239
- **Probing code models** — “Unveiling Code Pre-Trained Models” evaluates AST/CDG/DDG/CFG reconstruction and finds CFG semantics especially hard to capture.  
  https://arxiv.org/abs/2212.10017

**What matches:** source-only prediction of control/data structure, edge-type targets, decoder-side data-flow supervision, and the value of explicit graph targets.

**How this spec differs:**

- CFG and DFG are token-encoder-external targets and MCP outputs, never token-encoder inputs.
- The decoder is non-autoregressive/parallel batch-decoded with AST-anchored queries and explicit node, edge, and effect outputs.
- Graph targets include side-effect bitsets that must match deterministic AST/CFG/DFG propagation.
- Graph targets are conditioned on both token states and function-level call/concurrency context.

**Closest baseline to beat:** PDBERT-style source-only dependency prediction using pairwise dependency heads without a node/edge graph decoder. This is the key baseline for HF-2 and HF-3.

#### Vulnerability and structural issue detection

- **Devign** — graph neural network combining AST/CFG/DFG semantics for function-level vulnerability detection.  
  https://proceedings.neurips.cc/paper_files/paper/2019/file/49265d2447bc3bbfe9e76306ce40a31f-Paper.pdf
- **LineVul** — function-level BERT prediction with line-level localization.  
  https://doi.org/10.1145/3524842.3528452
- **DeepDFA** — dataflow-analysis-inspired abstract embeddings and graph propagation over CFGs.  
  https://arxiv.org/abs/2212.08108
- **MV-PTM** — multi-view AST/CFG/DFG structure-aware representations with contrastive learning.  
  https://arxiv.org/abs/2208.05227
- **Line-level semantic structure learning** — structure-aware line-level vulnerability detection.  
  https://arxiv.org/abs/2407.18877

**What matches:** function-level vulnerability/pattern detection, token/line-level localization, structural graph features, and dataflow-inspired representations.

**How this spec differs:**

- It combines AST token states and call/concurrency-context function states for predictions.
- It pretrains with parallel graph targets and concurrency-event targets, then evaluates downstream structural/vulnerability/pattern tasks.
- It treats exact compiler diagnostics as weak validation signals rather than ground truth.

#### Side effects, resources, and API misuse

- **Poacher Flow** — vulnerability graph with resource-management and data-processing edges.  
  https://arxiv.org/abs/2304.11072
- **AFGNN** — API Flow Graph with data/control/sequence edges, self-supervised pretraining for API misuse/resource-usage patterns.  
  https://doi.org/10.1145/3793302.3793372
- **LAMeD** — LLM-generated allocation/deallocation annotations for memory-leak detection.  
  https://doi.org/10.1145/3756681.3756999
- **APIMU4C** — C API-misuse benchmark including allocation/release and other causal API misuse cases.  
  https://github.com/tomgu1991/APIMU4C
- **MUBench** — curated API-misuse benchmark for Java (missing/superfluous calls, preconditions, cleanup).  
  https://github.com/stg-tud/MUBench

**What matches:** resource lifecycle, allocation/release, API misuse, synchronization/resource effect patterns, and graph edges representing resource behavior.

**How this spec differs:**

- Side effects are represented as a shared AST/CFG/DFG bitset/annotation schema, not only graph edges.
- AST side-effect bits are model input features; CFG/DFG targets must reproduce matching effect annotations.
- Effects have a deterministic propagation contract from AST origins to DFG values and CFG blocks/functions.
- Direct vs inferred/transitive effects are separated for provenance and staged supervision.

**Research gap:** No close paper was found that combines AST-level side-effect flag input, function/call-stack encoding, and parallel graph targets that must exactly match propagated effect annotations. This is a candidate novel contribution, but requires careful A/B validation.

#### Function-level/hierarchical representation and repeated logic

- **HELoC** — hierarchical contrastive AST learning for clone detection.  
  https://doi.org/10.1145/3524610.3527896
- **SCodeR** — soft-labeled contrastive function-level code representation.  
  https://arxiv.org/abs/2210.09597
- **ContraCode** — contrastive functionally similar code representation robust to source edits.  
  https://aclanthology.org/2021.emnlp-main.482/
- **AST-T5 / Tree-Transformer / Hierarchy Transformer (HiT)** — structural/hierarchical code representations.  
  https://doi.org/10.1109/ICPC58990.2023.00030
- **PDBERT / DeepDFA / LineVul** — function-level structural supervision and localization.

**What matches:** function-level pooling, contrastive clone/repetition learning, hierarchical representations, and token-to-function aggregation.

**How this spec differs:**

- The function-level input is a flattened bounded call/concurrency context, not functions sampled from a file.
- Function representations are contextualized by callers/callees/async tasks, then fused with token states for prediction.
- JEPA/EMA latent prediction and concurrent sibling permutation consistency are added as objectives.
- Cross-file repeated logic requires contrastive retrieval/indexing, not just a sequence encoder.

#### Concurrency, async behavior, and event ordering

- **GoBench / GoKer** — real-world Go concurrency bugs, bug kernels, and taxonomy of blocking/non-blocking concurrency bugs.  
  https://dl.acm.org/doi/10.1109/CGO51591.2021.9370317
- **“Understanding Real-World Concurrency Bugs in Go”** — Go concurrency bug study and dataset.  
  https://github.com/system-pclub/go-concurrency-bugs
- **Weave-Bench / concurrent Go execution traces** — 130 concurrent Go programs with scheduler-event traces across multiple runs; treats next-event prediction as distribution estimation rather than a single ground-truth sequence.  
  https://huggingface.co/datasets/an-sub-acc-2026/weave-bench  
  https://arxiv.org/abs/2606.17508
- **DR.FIX** — Go data-race skeletons extracted from an industrial codebase.  
  https://github.com/uber-research/drfix
- **I-JEPA** — joint-embedding predictive architecture with EMA target and latent-space prediction.  
  https://github.com/facebookresearch/ijepa

**What matches:** concurrency events, spawn/join/channel/lock patterns, observed runtime interleavings, and latent-space self-supervised prediction.

**How this spec differs:**

- Concurrency ordering is primarily a static happens-before partial order with explicit `parallel/unordered/unknown` relations, not one schedule.
- A parallel event-graph decoder predicts event nodes and ordering edges; sequence emission is optional and must use sampled valid linearizations/order-validity loss.
- Function-level contexts are flattened task trees with explicit event/relation tokens.
- Concurrent sibling permutation consistency is a pretraining objective; non-concurrent reorder is a negative control.
- Runtime traces are optional dataset samples/validation, not runtime product dependencies.
- No exact prior paper found for call-stack/concurrency-context JEPA with permutation-consistency pretraining; this is another candidate contribution.

### 12.2 A/B experiment matrix

Each row isolates one design choice. Controls and treatments should use matched model size, token budget, data, optimizer, and training compute wherever possible. Run at least 3 seeds; report mean ± standard deviation and confidence intervals. Evaluate on held-out repositories/time splits, with a frozen untouched test set.

| ID | Hypothesis | Control | Treatment | Primary metrics | Guardrails / interpretation |
|---|---|---|---|---|---|
| HF-1 | Side-effect flags as AST input help structural/risk representations | AST tokens without effect features | AST tokens + effect feature projection | side-effect probe F1, risky-pattern F1/AP, repeated-logic retrieval | Mask effects at test; check improvement is not solely direct label copying |
| HF-2 | Graph decoder pretraining improves downstream structure/vulnerability tasks | MLM/token objectives only | + parallel CFG/DFG + effect decoder | downstream linear probe, fine-tuned F1/AP, graph reconstruction | Same total training budget; report decoder-only reconstruction separately |
| HF-3 | Parallel graph decoder beats PDBERT-style pairwise dependency head | PDBERT-style pairwise control/data dependency heads | AST-anchored parallel graph decoder with nodes/edges/effects | CFG/DFG edge AP/F1, effect F1, consistency rate, downstream tasks | Compare matched parameter/FLOP budgets; ablate node queries vs edge heads |
| HF-4 | Source-only graph targets outperform graph-as-input at equivalent input budget | GraphCodeBERT-style DFG input/edge masking | AST-only input + graph-target decoder | same downstream tasks + model size | Report inference input difference and deployment impact |
| HF-5 | Function-level call/concurrency context improves predictions over file-neighbor context | Function encoder over file-ordered functions | Function encoder over flattened call/concurrency contexts | function-level risk/pattern, localization, call-context probes | Keep same number of function slots/FLOPs; test no-call-context control |
| HF-6 | Function+token fusion beats token-only and function-only predictions | token-only head / function-only head | fused `H + G` head | token/line localization + function-level tasks | Parameter-matched fusion; report both granularities |
| HF-7 | Function-level JEPA/EMA improves over property heads alone | property-head pretraining only | property heads + JEPA/EMA latent prediction | linear probe, retrieval, masked-context accuracy | Monitor feature variance/rank and collapse; same masking budget |
| HF-8 | Concurrent sibling permutation consistency improves order invariance without losing real order sensitivity | no permutation objective | permutation consistency target/equivariance loss | target-frame invariance, matched-frame equivariance, negative-control sequential order sensitivity | Reject if model collapses or becomes insensitive to true program order |
| HF-9 | Concurrency event-order target improves concurrency patterns | no concurrency-event target | parallel happens-before/relation decoder | event edge AP/F1, violation rate, concurrency pattern probe | Evaluate only on contexts with static constraints; avoid single-schedule exactness |
| HF-10 | Optional sequence emission helps only on deterministic cases | parallel partial-order head only | + sequence head with valid-linearization loss | order-validity, constraint violation, deterministic subset accuracy | Reject if it merely learns arbitrary scheduler tie-breaking |
| HF-11 | Call-stack depth/concurrency context scale helps | shallow/single-task contexts | bounded multi-task contexts | downstream and concurrency probes | Compare latency/memory and diminishing returns |
| HF-12 | Direct side-effect annotations are clearer than inferred summaries as initial targets | inferred/transitive effects included from start | direct-only first, inferred later | effect consistency, precision/recall, downstream | Separate provenance; do not compare mismatched label definitions |

**A/B protocol notes:**

- Freeze dataset version, normalization, tokenizer, and target schemas before comparisons.
- Deduplicate near-identical functions and split by repository/time; never split clones/commits across train/test.
- For language-specific claims (C, Go, Zig), report per-language results separately.
- Report both graph/effect reconstruction and downstream performance; do not accept a pretraining gain only on its own target metric.
- Include negative/shortcut controls: shuffled targets, masked effects, invalid ordering, no-context baselines, and parameter/compute-matched variants.
- Record wall time, peak memory, and extraction cost for each arm.

### 12.3 Differentiation summary

The closest published pieces are:

- **PDBERT** for source-only CFG/DFG-style dependency prediction.
- **StructCoder/AST-T5** for structural auxiliary targets and AST-aware encoder-decoder pretraining.
- **GraphCodeBERT/DeepDFA/MV-PTM** for graph/dataflow-aware code representations and vulnerability detection.
- **HELoC/SCodeR/ContraCode** for hierarchical/function-level and contrastive repeated-logic representation.
- **GoBench/Weave-Bench** for concurrency bugs and nondeterministic scheduler traces.

The proposed combination—AST-only token encoder with side-effect features, call/concurrency-context function encoder, token+function prediction fusion, parallel CFG/DFG/effect decoder, concurrency event-order partial-order targets, and permutation-consistent function pretraining—is not represented by one known paper. That is the practical research gap and the reason for the A/B matrix above.

## 13. Dataset candidates

Datasets should be selected per task and checked for licenses, availability, label quality, deduplication, and language coverage. Do not assume a benchmark is suitable for training merely because it is popular; several widely used vulnerability/clone datasets have known duplication or label-noise issues.

### 13.1 Vulnerability and structural issue datasets

| Dataset | Languages / focus | Scale / labels | Strengths | Caveats / intended use |
|---|---|---|---|---|
| **PrimeVul** | C/C++ function-level vulnerabilities | 6,968 vulnerable + 228,800 benign functions; 140 CWEs; deduplicated, chronological splits | Higher-quality labeling, project/time splits, realistic evaluation; good primary benchmark | C/C++ only; function-level; use repo/time split |
| **SecVulEval** | C/C++ statement-level vulnerabilities with context | 25,440 function samples; 5,867 CVEs; 10,998 vulnerable functions; statement labels/context | Finer-grained localization, context metadata, deduplication | Newer benchmark; verify license and exact split policy |
| **Big-Vul** | C/C++ real-world vulnerable functions | ~3.7k vulnerable functions from 348 projects; CVE/CWE metadata | Large historical corpus; weak labels for pretraining | High duplication/label-noise concerns; use dedup and do not use as sole evaluation |
| **DiverseVul** | C/C++ vulnerable functions with CWE | ~18.9k vulnerable functions | Broader projects and CWE coverage | Weak labeling; dedup before use |
| **MegaVul** | C/C++ vulnerabilities with metadata | ~8.2k vulnerable functions; deduplicated | Metadata, newer benchmark | Check temporal split and label provenance |
| **ReVeal** | C/C++ Chromium/Debian functions | ~1.7k vulnerable functions | Historical baseline | Imbalanced; duplication; use for comparison not sole truth |
| **Devign** | C/C++ FFmpeg/QEMU functions | ~12.5k vulnerable functions; balanced | Well-known graph-vulnerability baseline | Label noise and leakage concerns; use with caution |
| **SVEN** | C/C++ manually labeled vulnerable functions | ~417 vulnerable functions | High-confidence small benchmark | Too small for pretraining; good validation slice |

### 13.2 Repeated-logic / clone datasets

| Dataset | Languages / focus | Scale / labels | Strengths | Caveats / intended use |
|---|---|---|---|---|
| **BigCloneBench** | Java function-level clone pairs | ~8.9M true clone pairs + false pairs; multiple clone types | Large, function-level, established | Not designed for ML; known ML suitability/leakage concerns; use dedup/evaluation splits |
| **POJ-104** | C/C++ solutions to 104 programming problems | 64/16/24 train/dev/test problems; ~32k/8k/12k functions | Function-level functional similarity; easy retrieval protocol | Class labels are problem IDs, not clone pairs; same-problem leakage risk |
| **SemanticCloneBench** | Java, C, C#, Python semantic clones | 4,000 validated clone pairs (1,000/language) | Curated semantic clones, multiple languages | Smaller; domain-limited; good validation benchmark |
| **Custom same-repo clone extraction** | Go/Zig/C (from scraped repos) | Unlabeled; normalized AST/DFG similarity + synthetic mutations | Matches target languages and structure | Requires dedup/label validation and repo/time splits |

### 13.3 Concurrency and async datasets

| Dataset | Languages / focus | Scale / labels | Strengths | Caveats / intended use |
|---|---|---|---|---|
| **GoBench / GoKer** | Go concurrency bug suite and kernels | 82 real bugs; 103 kernels | Real Go concurrency patterns and bug taxonomy (blocking/non-blocking, channels, mutexes, atomics) | Small; Go-only; labels are bug-centric, not full event partial orders |
| **Go concurrency bug study dataset** | Real Go applications | 171 analyzed concurrency bugs across 6 projects | Real bug reports and patterns | Bug metadata not structured event traces; use for pattern/labels |
| **Weave-Bench** | Concurrent Go execution traces | 130 programs (hand-crafted, generated, 66 real GoKer kernels); multiple traces | Scheduler events, multiple runs, nondeterminism/distribution targets | Emerging/Go-only; scheduler events not source-level partial orders; use as trace/schedule supervision or validation |
| **DR.FIX data-race skeletons** | Go | Data-race skeletons from Uber Go codebase | Realistic race patterns/slices | Specialized; check license/availability |
| **Custom concurrency event dataset** | Go/Zig/C | Static concurrency events + partial orders + synthetic programs + sampled traces | Directly matches AST/CFG/DFG/concurrency schema | Must construct; labels derived from analyzer/synthetic/traces rather than manual total-order annotation |

Concurrency event-order labels should primarily come from static happens-before constraints and synthetic programs, not manual total-order labeling. Runtime traces can provide sampled schedules and validation.

### 13.4 Side-effect / resource-misuse datasets

| Dataset | Languages / focus | Scale / labels | Strengths | Caveats / intended use |
|---|---|---|---|---|
| **APIMU4C** | C API misuse / resource lifecycle | 2,172 synthetic cases (Juliet/ITC-derived) + 100 real cases (OpenSSL, Curl, Httpd) | Causal API misuse, allocation/release patterns, labeled cases | Modified/synthetic test cases; use as controlled validation and pattern benchmark |
| **MUBench / MUBench dataset** | Java API misuse | 89 misuses from 33 projects + survey cases | Curated, detailed misuse metadata (missing call, cleanup, preconditions) | Small; Java-only; good validation benchmark |
| **Juliet Test Suite / NIST SARD** | C/C++/Java synthetic vulnerabilities | Large suite with CWE labels; includes memory leak, double-free, use-after-free cases | Controlled effect/lifecycle cases; broad CWE coverage | Synthetic style; not realistic project distribution; use for targeted unit/validation tests |
| **MemFix memory benchmarks** | C memory lifecycle | Juliet subset + Coreutils + model programs from real fixes | Memory leak/double-free/use-after-free patterns | Check availability/licensing; targeted effect validation |

### 13.5 Unlabeled corpus

The scraped repository corpus (managed by the scraper, subject to license compliance) remains the primary unlabeled pretraining corpus:

- Use repository-level splits and content hashes for deduplication.
- Store per-file/per-function language and license metadata where available.
- Balance Go, Zig, and C and record unresolved parsing/semantic failures.
- Generate analyzer-derived CFG/DFG/effect/concurrency targets directly rather than relying only on external labels.

### 13.6 Recommended first dataset stack

For the first A/B round:

1. **Unlabeled scraped Go/Zig/C corpus** for pretraining and target generation.
2. **GoBench/GoKer** for concurrency pattern and bug-oriented evaluation.
3. **Weave-Bench** (or a locally generated trace subset) for concurrency event/order validation, not as canonical total-order truth.
4. **APIMU4C + Juliet/SARD slices** for side-effect/resource lifecycle validation.
5. **PrimeVul and SecVulEval** for held-out vulnerability/localization evaluation.
6. **SemanticCloneBench + a deduplicated POJ-104/BigCloneBench slice** for repeated-logic retrieval/clone evaluation.
7. **Custom synthetic concurrency programs** for controlled partial-order and permutation-consistency A/B tests.
