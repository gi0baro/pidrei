# Upstream sync

How PiDrei ports a range of upstream Pi commits, and the translation rules for
the regions where PiDrei deliberately differs from Pi. Read it in full before
starting a sync. The engineering rules in `AGENTS.md` apply throughout.

## What a sync is

Pi releases; PiDrei ports the delta between the last ported commit and the
new release. Upstream commits are the porting unit, worked **in upstream
order**, and **Pi's tests are the spec**. Each portable commit lands as one
faithful PiDrei change: production code and test mirrors together.

A sync has three phases:

1. **Sweep.** Classify the range, size it, find the design-level work, and
   list the decisions that need a ruling. Group the commits into units.
   Report the plan and wait for the decisions before porting anything.
2. **Port.** Execute the units in order, reporting after each one.
3. **Close-out.** Regenerate the catalog, bump the versions and the
   upstream ref, write the CHANGELOG, and run the verification gate.

Everything stays uncommitted for review throughout.

## Prerequisites

- A Pi checkout (`PI_ROOT`, default `~/Downloads/code/pi`; override with
  `make upstream-diff PI_ROOT=...`), checked out at the target commit.
- **Ref convention.** The ported ref is the commit *one past* the release
  tag (Pi's "Add [Unreleased] section for next cycle"), so `git describe`
  reads `vX.Y.Z-1-g<sha>`.
- The current ported ref is in `.last_upstream_ref`, mirrored in
  `packages/pidrei/pidrei/upstream.py`.

## 1. Sweep

### Run the classifier until its report is clean

```
make upstream-diff        # exit 2 => UNMAPPED paths need table entries
```

`scripts/upstream_diff.py` lists every commit in the range and classifies each
changed file:

- **portable**: a mechanical mapping (kebab-case → snake_case, `.ts` →
  `.py`, Pi's nested test directories flatten into `tests/`; mirrored example
  extensions map too, with non-code assets keeping their names). The tables
  below override it. A portable file listed in `DIVERGED` also prints
  `⚠ diverged [recipe-id]`: hunks inside that region follow the recipe in
  §7, and hunks elsewhere in the file port normally.
- **dropped**: documented non-ports (§6), each with its reason.
- **noise**: lockfiles, changelogs, CI, test-runner configs, READMEs, Pi's
  internal design docs. A `package.json` of a ported package is noise plus a
  summary line; check those commits for new runtime dependencies (usually
  JS-only). Pi's `LICENSE` is noise too, but a change to its copyright line
  is mirrored at close-out (§4).
- **merges** are skipped: every commit a merge brings in is listed
  individually.

The tables (all in `scripts/upstream_diff.py`):

| Table | Holds |
|---|---|
| `PREFIX_MAP` | upstream directory → PiDrei directory |
| `RENAMES` | hand-verified name divergences, one per entry |
| `TEST_HOMES` | Pi test files whose PiDrei coverage is consolidated, partial, or a recorded **PARITY GAP** (ported production code with no mirror; backfill when a commit touches it) |
| `DROPPED_PREFIXES`, `DROPPED_BASENAME_RE`, `LIVE_API_AI_TESTS` | non-ported paths, with a reason |
| `NOISE_PREFIXES`, `NOISE_BASENAMES` | paths with nothing to port |
| `DIVERGED` | upstream files containing a diverged region, with the recipe id |

Triage every `[MISSING — rename?]` marker before porting anything:

1. Grep PiDrei for the *snake_cased test names* (`it("does the thing")` →
   `test_does_the_thing`), not for phrases or file names: many Pi test files
   were consolidated into module-organized ones.
2. Consolidated → a `TEST_HOMES` "covered by ..." entry. Genuinely absent
   with ported production code → a `TEST_HOMES` PARITY GAP entry, or a
   backfill if the range touches it. Deliberately unported →
   `DROPPED_PREFIXES`. True rename → `RENAMES`.
3. `[MISSING]` on a file *added earlier in the same range* heals itself as
   you port in order; no entry needed.
4. `[not in curated docs subset]`: PiDrei ships a curated subset of Pi's
   docs. Leave it unless the doc became relevant.

Re-run until the classifier exits 0.

### Size the work and find the decisions

Read the range; for large ranges read every commit touching ported code.
Separate:

- **mechanical** commits, which port side-by-side;
- **design-level** series, where the Pi change depends on single-thread
  assumptions (shared mutable state, synchronous listeners, ordering by
  event-loop turn) or adds a new subsystem;
- **new upstream packages or subsystems**, which need a feasibility look
  before anything else;
- **candidates to drop or defer**, each with a reason.

Every judgement call becomes a numbered decision for the maintainer to rule
on. Design-level series get a proposed translation, written as a recipe
(§7) once ruled. Then group the commits into units: related commits
together, upstream order preserved within and across units, a design-level
series in a unit of its own.

Report the plan before executing: the unit list, the design items, and
everything you intend to drop or defer, so the maintainer can veto it. The
sweep's plan and rulings are working notes kept outside the repository.
Rules that outlive the sync land in this document.

## 2. Port

For each unit, commit by commit:

1. `git -C $PI_ROOT show <sha>`: read the whole diff, tests included. The
   tests tell you what the production change actually means.
2. Land the production change in the mapped PiDrei files. Mirror structure
   and comments, and keep model-visible strings byte-identical. Hunks in a
   diverged region follow its recipe.
3. Land the test changes in their homes. New Pi test files get same-named
   mirrors, which also heals the classifier. Cases touching an unmirrored
   PARITY GAP file: port the *delta* somewhere sensible if it specifies new
   behaviour, otherwise leave the gap entry.
4. Run the touched test files (`timeout 60 uv run pytest -q <files>`).
5. Move on. The full suite runs at close-out.

After each unit: lint, report what landed and every judgement call, and wait
for review.

Judgement calls with precedent:

- **Observable JavaScript semantics are mirrored deliberately**, not
  translated into the Python idiom:
  - `||` (any falsy value) and `??` (only `null`/`undefined`) stay distinct:
    `or` chains for the first, explicit `is None` checks for the second.
  - Truthiness quirks are preserved where behaviour depends on them (an empty
    string or `0` is falsy, an empty object is truthy).
  - `undefined` (key absent) and `null` (key present, `None`) stay distinct
    wherever Pi distinguishes them. Pi's JSON output drops `undefined` and
    keeps `null`, and settings and wire dicts track key presence.

  Leave a comment where the mirrored form would look like a mistake to a
  Python reader.
- **Port the final state of a series.** When commits in the range rewrite
  the same strings or code, land the end state, not each step.
- A commit and its revert in the same range cancel; skip both.
- Commits marked "WIP" or "PoC" upstream that shipped in the release **are
  ported**: released tests are the spec.
- Fixture-only upstream changes (offline by default, test isolation) often
  describe hygiene PiDrei already has. Verify, adapt comments, move on.
- JS-only surface with no consumer in the product (a per-request `fetch`
  injection, bundler or runtime packaging) may be recorded as a documented
  deviation instead of ported. Say so in the report; the maintainer can veto
  it.
- **npm**: PiDrei installs packages from git and local paths only.
  npm-flavoured changes map onto the git path or are dropped with a note.
- **Windows** and **Android** (Termux) branches in a diff are dropped
  silently, with their test cases.
- A diff outside a dropped path that only makes sense with dropped surface
  (e.g. consumers of a non-ported subsystem): port the product half, drop the
  rest with a one-line note.
- **Catalog commits** (`packages/ai/catalog/`): port the generator change
  into the matching module of `packages/ai/scripts/catalog/`.
  The catalog is regenerated once at close-out, so tests asserting catalog
  contents fail until then; note them, don't chase them.
- **Cross-commit dependencies.** A commit can build on another one placed in
  a later unit, or on one silently skipped earlier. Before porting a commit,
  check where the symbols its context lines use came from
  (`git -C $PI_ROOT log -S<symbol>`), and diff an earlier commit's hunks
  against PiDrei when a later commit builds on it.
- When a unit exposes something the rulings don't cover, stop and ask.

## 3. Writing test mirrors

The `AGENTS.md` test rules apply. Sharp edges specific to mirroring Pi:

- **`vi.mock` becomes a module or attribute swap.** Rebind the class the
  code under test imports (e.g. an adapter's client class) inside a context
  manager that restores it, or use `monkeypatch`. Copy the nearest sibling:
  `test_bedrock_endpoint_resolution.py`, `test_anthropic_sse_parsing.py`,
  the `test_openai_completions.py` FakeClient, `test_google_stream.py`,
  `oauth_helpers.py`.
- **JS microtask timing does not transfer.** A Pi test that reads a shared
  object mid-iteration (e.g. `partial.stopReason` off a start event) races
  here. Either sample at push time (a recording-stream subclass) or gate the
  producer on an Event the consumer sets; `test_openai_responses.py` has
  both.
- **Pi's stubs are invoked synchronously in call order.** Spawning twice and
  then indexing `invocations[0]` is a coin flip. Spawn, wait for the first
  invocation, then spawn the next.
- **`vi.useFakeTimers()`** maps onto the clock seams and `FakeTimers`
  (`AGENTS.md`), never real sleeps.
- **`toMatchObject` is a subset check.** Mirror it with an `_assert_matches`
  helper (see `test_google_vertex_api_key_resolution.py`). An `==` mirror
  breaks on the next catalog regen.
- **`register_native_provider` spawns a detached full refresh.** A test that
  then races a provider-scoped refresh must first drain it with an unscoped
  `await runtime.refresh(ModelsRefreshOptions(allow_network=False))`; only an
  unscoped refresh clears the request flag. Bound the waits so a recurrence
  fails fast.
- Pi tests that only exercise JS-specific behaviour (prototype keys, getter
  reassignment, `undefined` vs missing where PiDrei has no such distinction)
  are not mirrored; note them in the mirror's docstring.
- A mirror needing a relaxation (a builder instead of a mutated message, an
  `await` on a call that is async here) carries a one-line note naming the
  recipe or reason.

## 4. Close-out

In order:

1. **Catalog regen**: `make models-data`, then rerun `packages/ai/tests`.
   The regen-dependent failures noted during the port must clear. One run
   covers chat, image and classifier models. models.dev can have moved past
   the catalog Pi's release was built from (a default model or an
   allowlisted id that is gone or renamed): check Pi's default branch for a
   fix first; if there is none, follow models.dev with a `Deviation:`
   comment at the id, adapt the mirrored test with a note, and add a
   CHANGELOG line. The comment goes when Pi catches up.
   A hunk that only works with regenerated data (a default model id not in
   the committed catalog, a runtime check that reads a new catalog field) is
   held back from its unit and ported here, after the regen, with its tests
   and docs lines, so every unit is green.
2. **Versions**: the published packages (`packages/{utils,http,ai,agent,tui,codemode,mcp,pidrei}/pyproject.toml`)
   move to `<pi version>.0`: their `version` *and* their exact cross-pins.
3. **Upstream ref**: set `UPSTREAM_VERSION` in
   `packages/pidrei/pidrei/upstream.py` to the Pi version, then
   `make upstream-bump REF=<one-past-tag sha>`. The bump is ancestry-checked
   and rewrites `.last_upstream_ref` and `UPSTREAM_REF`. When the range
   changed the copyright line of Pi's `LICENSE`, replace the Pi line of
   PiDrei's `LICENSE` and of the eight `packages/*/LICENSE` copies the same
   way, keeping its `(Pi, <url>)` suffix: each PiDrei release carries the
   notice of the Pi release it ports (ruled for 1.7.0).
4. **CHANGELOG** (`packages/pidrei/pidrei/CHANGELOG.md`): a new
   `## [X.Y.Z.0] - <date>` section opening with
   `Tracks [Pi X.Y.Z](https://github.com/earendil-works/pi/releases/tag/vX.Y.Z).`
   Then user-facing prose grouped Added / Changed / Removed / Fixed, and
   **Not ported** for upstream features left out. Write it from Pi's
   changelog for the range, checking each entry against what actually
   landed. Dependency bumps are one line. Check that
   `uv run python scripts/release_notes.py X.Y.Z.0` extracts it.
5. **Diverged regions**: every recipe ruled during the sync is written into
   §7, and its files get `DIVERGED` entries.
6. **Verification gate**, all of it:
   - `make upstream-diff`: exit 0, "0 commits to port".
   - `make lint`. The complexity limit is set out of reach on purpose
     (mirrored ladders stay as long as pi's); no `# noqa: C901`.
   - `make audit`: 0 findings.
   - The full suite, in slices (`AGENTS.md`), under `timeout 60`.
   - **Never block the runtime**: eyeball every new production I/O site,
     then run the blocking-fs detector per slice
     (`PIDREI_FS_DETECT=1 timeout 60 uv run pytest -q <slice>`) and compare
     the shipped-code sites against the previous release. The port must add
     no runtime-worker fs sites driven by production code. To compare
     reliably, run the detector on the previous release in a scratch
     `git worktree`; sync that worktree's venv with the main repo's
     free-threaded interpreter (`uv sync --python $(readlink -f .venv/bin/python)`),
     or every test fails with "GIL detected". Reading the report:
     - The detector attributes an import-time site to whichever test
       imports the module first, so counts shift with test order.
     - A site reached through a spawned coroutine can show as
       "driven by production code" even when a test drives it.
     - Python's own reads (imports, traceback/linecache) and the trust store
       `ssl` loads for a default context are not PiDrei's I/O; the detector
       does not report them.
   - `make release-check` fails **only** on the missing `vX.Y.Z.0` tag.
7. **Report and stop.** Lead with the verification state, list what landed,
   and surface every judgement call: deviations, drops, deferrals, parity
   gaps. The maintainer reviews, commits, watches CI on both platforms,
   tags, and publishes.

### When the suite hangs

No hang is expected; treat one as a fresh bug. Rerun once (exit 124 means
the timeout fired). If it recurs, capture before anything else: the
`-v` ordering to name the test, `py-spy dump`, per-thread CPU from
`/proc/<pid>/task/*/stat`. Then deselect the victim to unblock the port and
report the capture. Don't chase it mid-port.

## 5. Dependency bumps

TonIO, httpunk, punkreq and pydantic-monty releases are ported as their own
small change, usually a `.N` PiDrei release:

1. Bump the pins in every `pyproject.toml` that names the dependency
   (TonIO: all eight packages; httpunk and punkreq: `pidrei-http` only),
   then `uv sync --all-packages`.
2. For httpunk/punkreq, diff the two tags for the names PiDrei uses. PiDrei
   imports httpunk in exactly one place, `pidrei_http/http.py`
   (`Backend`, `H1Connection`, `H1Server`), and sees its exceptions only
   through punkreq's mapper (`map_httpunk_exception`). Network failures are
   classified by punkreq's exception classes, which `describe_transport_error`
   in the same file names (recipe `network-error-class`): check those classes
   and what the mapper raises them for, not the message texts. The flow
   tests stub the network; the
   real coverage is `packages/http/tests/test_callback_server.py`,
   `packages/ai/tests/test_oauth_callback_server.py`, the loopback cases
   in `test_websocket_connect.py`, and the MCP HTTP tests
   (`packages/mcp/tests/test_streamable_http.py`, `test_oauth.py`, and
   `packages/pidrei/tests/test_mcp_oauth_refresh.py`,
   `test_agent_session_mcp_oauth.py`). Run those first. When
   in doubt, run them on the old pins too (`uv pip install httpunk==X
   punkreq==Y`, `uv run --no-sync pytest ...`, then
   `uv sync --all-packages`).
3. For TonIO, recheck the TonIO contract section of `AGENTS.md` against the
   release.
4. For pydantic-monty (pinned in `pidrei-codemode` only), run the codemode
   suites, then recheck what PiDrei tells the model about the interpreter
   against the new release: run one script per unsupported construct and
   per importable module, with and without the type check. The list of
   modules and the details go into `docs/codemode.md`. The `codemode` tool
   description (`extensions/codemode/tool.py`) is a short list of what to
   avoid and stays broad: an entry leaves it only when the construct works
   in full under the default type check, never to describe partial support.
5. The full suite in slices, `make lint`, `make audit`, the blocking-fs
   detector (same sites as before), `make release-check`.
6. A one-line CHANGELOG entry in the current untagged section, or a new
   `.N` section.

## 6. What is not ported

Each has entries in the classifier's dropped tables, with the reason.

- **Windows**: TonIO is POSIX-only.
- **Android** (Termux): not a PiDrei platform; the free-threaded native
  dependencies have no Android builds.
- **Pi's experimental stack**: the durable harness runtime, Chord, the
  experimental coding agent (`coding-agent/src/experimental`,
  `cli/experimental`, `mini/`, facet plugins), session backends,
  benchmarks, and the apps built on it (`apps/`: Pi Roam and its Mac and
  Windows apps; Pi 1.12.0 removed p2, in the tree since Pi 1.5.1). It is an
  unfinished rewrite the product does not run on;
  porting it would track churn on a moving target. Not porting it is a
  deferral, not a saving.
  - Pi 1.2.0 deleted its experimental server stack and the
    `client`/`protocol`/`server` packages; PiDrei's unpublished transport
    ports of them (CBOR codec, framing, unix socket transports) went with
    them. Pi 1.0.0 removed the harness helper layer from `pi-agent-core`;
    the parts the product used live in `pidrei` (`core/messages.py`,
    `core/message_wire.py`, `core/tools/edit_diff.py`,
    `core/tools/truncate.py`, `utils/mime.py`).
  - **Reopen** when Pi's product (`AgentSession` or the default interactive
    mode) starts running on the harness, or when upstream declares session
    format 4 stable. The port is then one end-state unit (never
    commit-by-commit), preceded by a design pass for its single-thread
    assumptions.
- **RPC mode as a mode**: it is not run or audited, but its code is kept and
  kept correct; contract changes propagate to it.
- **Self-update** machinery, installer-managed updates, and Node/Bun
  packaging, including what only exists because Pi updates itself (the
  restart hint when the install changed on disk while a session runs).
- **Telemetry** of any kind (the `no-telemetry` recipe), and with it Pi's
  first-time setup: since Pi 1.6.1 the dialog only asks the analytics
  opt-in, so PiDrei has none. Upstream hunks to it, to
  `shouldRunFirstTimeSetup`/`showFirstTimeSetup` and to their wiring are
  skipped.
- **Radius**: provider, presence and session sharing, and the adapters only
  it uses: `pi-messages`, `pi-decision` (Pi 1.6.1) and `pi-image` (Pi 1.7.0).
  `types.py` keeps their API literals. Code Pi shares between such an
  adapter and a ported one still ports (`json-request.ts`'s
  `postJsonRequest`, which the classifiers use); what only the adapters call
  (`parsePiUsage`) does not. Also the one-time Pi to Radius intro of
  Pi 1.9.1 (`easter-egg-radius.ts`, `/radius`, the `radiusIntroShown`
  setting and its accessors; switched off by `RADIUS_INTRO_ENABLED` since
  Pi 1.10.0): hunks to them and to their wiring in
  `interactive-mode.ts`, `settings-manager.ts` and `settings-schema.ts` are
  skipped. So is what Pi 1.11.0 added for it alone: the in-app catcher of an
  OAuth redirect (`AuthInteraction.catchRedirect`), `ModelsStoreEntry.source`,
  and the Radius half of `core/billing.ts` (the credit pool label and the
  billing warning; `get_billing_label` keeps the subscription label).
  `authorizationCodeFromRedirect()`, which Pi added beside the catcher, is
  ported since 1.12.0: the Google AI Ultra sign-in reads a pasted address
  with it. Also `verificationUriComplete` on the `device_code` login event
  (Pi 1.12.0, ruled): only the Radius login sets it and only Pi Roam reads
  it. It ports with the first ported login that sets it or the first
  coding-agent hunk that reads it.
- **Provider-recommended default models** (Pi 1.11.0, `1b602e5b` and
  `1fdd6b30`: `Provider.getDefaultModelId` and its forwards, and the startup
  model selection rebuilt on it, with its scoped refresh and its warnings, the
  deferred selection after `/login`, and `--help` and `--list-models` moved
  into the runtime factory). Radius is the option's only built-in user.
  `find_initial_model` keeps its shape. If a PiDrei provider or an extension
  author needs it, the two commits port together.
- **The llama.cpp extension**, and its consumers (llama.cpp classify).
- **The 3D easter eggs** (`armin-3d`/`easter-egg-3d`: the 3D Armin of
  `/arminsayshi` and the 3D pi logo) and the animated header logo
  (`pi-logo-animation`): deferred. `/arminsayshi` stays 2D.
- **Native helpers** (`tui/native`, darwin clipboard file paths): code that
  calls them gets a `None` answer.
- Live-API tests, Pi's eval harness, storage backends, manual probe scripts,
  Pi's TypeScript SDK examples and npm/wasm example extensions.
- **MCP's conformance suite** (`test/mcp-conformance/`) and pi's MCP
  examples: pidrei's client mirrors pi's, which passes the suite.
- **MCP's `PipeTransport`** (stdio over a program the caller started): its
  only consumer is Pi Roam's MCP plugin (p2 before Pi 1.12.0). The line
  framing it shares with the stdio transport (`transports/lines.ts`) is
  ported.
- **Code Pi moves into a package so Pi Roam can share it** is still ported,
  to the same place: PiDrei's packages mirror Pi's. Only what nothing but
  Pi Roam uses is dropped.
- **Preferred partner providers** (Pi 1.5.1: Radius and OpenRouter listed
  first in `/login` and `/logout`, marked and drawn in brand colours). The
  provider lists keep the order they had before it. Since Pi 1.12.0 the
  ordering lives in `pi-ai` (`providers/preferred.ts`), dropped there too.
- **Captured package command output** (Pi 1.6.0, `b513b64d`: the package
  manager's `commandOutput` option, the no-prompt git environment, the
  captured error tail and credentials hint, the `Installing <source>...`
  announcement). Pi ran git with inherited stdio and drew its output over the
  TUI; PiDrei's `_run_command` captures every git command in every mode, so
  that cannot happen. Hunks to `runCommandCaptured`, to the option or to its
  wiring in `resource-loader.ts` and `main.ts` are skipped. The no-prompt git
  environment (`GIT_TERMINAL_PROMPT`, and `GIT_SSH_COMMAND` since Pi 1.11.0)
  lands on the update check's two `ls-remote` reads only.
- **Pi's stdout flush before an exit** (Pi 1.6.0, `utils/flush-stdout.ts`):
  see the **Exit** bullet of `tui-island`.

## 7. Diverged regions

Regions where PiDrei deliberately differs from Pi's shape. Most exist so
that it is sound on a multi-threaded runtime (`spec/concurrency.md` explains
that design); others because Python lacks something Pi relies on (an SDK, a
native grapheme segmenter, JavaScript in codemode) or because PiDrei chose a
different behaviour. The `DIVERGED` table flags the upstream
files that contain them. When a flagged hunk lands *inside* the region,
apply the recipe instead of porting side by side, and extend the recipe here
if the diff exposed a case it doesn't cover. Hunks elsewhere in the same
file port normally. Pattern-shaped recipes (`cancel-token`) have no
`DIVERGED` entry and apply wherever the pattern appears.

### `cancel-token` (pattern-shaped)

Pi threads `AbortSignal` everywhere and uses it as the cancellation
*mechanism*. PiDrei keeps `cancel: CancelToken | None` only as the
Pi-visible *surface*; scopes are the mechanism.

- Upstream threads a signal into new work → own that work in a scope and
  wire the token at the edge (`cancel.on_cancel(...)` cancels the scope and
  settles the owner's wait condition). Reach for the existing
  implementations first: `EventStream.spawn_producer` and
  `pidrei_utils.cancel.run_cancellable`.
- Keep `.cancelled` / `raise_if_cancelled()` checks **only** at Pi-observable
  decision points, where Pi itself checks `signal.aborted` and behaviour
  branches on it. Never add polling checks inside scope-owned work: a
  cancelled `await` already raises.
- `None` tokens flow through `NEVER_CANCELLED` and cost nothing; don't
  special-case them.
- Mirrored signatures keep the token parameter where Pi has the signal.
- An operation under `run_cancellable` that hands back something to close
  (an open response) can finish as the cancel fires: the caller gets the
  abort and nobody receives the value. Such a call goes through
  `pidrei_http.http.ResponseHandover`: `await run_cancellable(
  handover.take(fetch), cancel)`, then `handover.claim()`, or
  `handover.abandon()` on the way out. Whichever side is left holding the
  response closes it. Never add a `run_cancellable` that returns an open
  response directly.

### `line-pieces` (pattern-shaped)

Pi's stream readers (since 1.6.1) scan only the new text and append the
unterminated rest to a pending string, which V8 does without copying. In
CPython `x += rest` on an attribute or a closure variable copies the whole
string, so a side-by-side port stays quadratic in the line's length.

- A reader keeps its unterminated line as a list of pieces and joins it once,
  when its terminator arrives; never `+=` onto an attribute or closure string.
  Where a size is checked, a running count goes with the pieces (never a
  re-measure of the joined line).
- Readers on it: the provider SSE decoder (`pidrei_ai/utils/sse.py`,
  `SseDecoder`), the MCP Streamable HTTP event reader
  (`transports/streamable_http.py`, `consume_sse_stream`) and stdio framing
  (`transports/lines.py`), the TUI bracketed paste (`stdin_buffer.py`, with
  Pi's `pasteTail`), the RPC line decoder (`modes/rpc/jsonl.py`), and the
  session loader and header reader (`core/session_manager.py`).
- A Pi hunk to one of these readers ports its behaviour onto the pieces; a
  new Pi reader of the same shape lands on the pattern. Unlike `cancel-token`,
  the Pi files of the readers 1.6.1 rewrote (all of the above but stdio
  framing) are flagged in `DIVERGED`, so a hunk there surfaces the recipe.

### `dispatch-observe` (`agent/src/agent.ts`)

Pi emits agent events by iterating listeners inline on its single thread.
PiDrei serializes observation on a per-run dispatcher coroutine
(`Agent._dispatch_events`, fed by `_process_events` through `_PendingEvent`
tickets in `pidrei_agent/agent.py`), which also carries the debug-gated stall
meter (`PIDREI_DISPATCH_STALL_LOG`).

- Changes to *what* is emitted, event payloads, or listener order port 1:1:
  the reducer and the listener loop mirror Pi's semantics ("listeners
  settled" when `await emit(...)` returns).
- Changes to *how* Pi delivers events (inline iteration, promise handling,
  listener error propagation) land in the dispatcher machinery: listener
  errors travel back through `_PendingEvent` and re-raise at the emitter.
- `Agent.observe(event)` (PiDrei-only) puts an observe-only ticket on the
  same dispatcher: no reducer, same listener stream (used by nested tool
  events, see `nested-calls-channel`).
- Keep the stall meter's hooks around the observation loop.

### `agent-mailbox` (`agent/src/agent.ts`)

Pi keeps the agent's queue and lifecycle state as loose fields (two
`PendingMessageQueue`s, an `activeRun` record, "already processing" guards).
PiDrei folds them into `_AgentMailbox` (`pidrei_agent/agent.py`): a standing
consumer coroutine per Agent that owns the queues and run admission. Every
operation is a synchronous closure job on the mailbox channel, run in FIFO
order. The consumer starts at construction and exits when the Agent is
garbage-collected (dropping the last sender closes the channel).

- **One signature divergence**: Pi's sync `hasQueuedMessages()` is awaited
  in PiDrei. An upstream call site or test gains an `await` plus a one-line
  note. Every queue *mutator* keeps Pi's sync signature: `steer`,
  `followUp` and the clears are fire-and-forget posts. This is enough
  because every observer also goes through the channel, so FIFO puts any
  later drain or query behind the mutation. Don't upgrade a mutator to an
  awaited call.
- **Queue diffs** (`PendingMessageQueue`, drain modes, clear/has-items) land
  in `_PendingMessages`. It is confined to the mailbox consumer, so Pi's list
  logic ports verbatim with no lock. `mode` is the one published field.
- **Lifecycle diffs** (`activeRun`, `waitForIdle`, `abort`, `signal`,
  admission errors):
  - Admission is a mailbox job: `claim()` raises Pi's "Agent is already
    processing." verbatim, so concurrent `prompt()` calls admit exactly one
    run, in channel order.
  - The admit job spawns `_run_lifecycle` detached, and the lifecycle ends
    by posting `_finish_run`: release the slot, *then* set `done`. Keep that
    order; it is what makes an admission sent after `done` win by FIFO.
  - `mailbox.current` is the published run record. `signal`, `abort`,
    `wait_for_idle` and the entry points' guards read it with no lock;
    `abort` fires the record's cancel token directly.
  - A cancelled `prompt()` awaiter fires the token and unwinds without
    waiting for the run; idleness is `wait_for_idle()`'s job.
- **New entry points that start a run**: an early caller-specific check
  against `mailbox.current` (Pi's error message, best-effort), then the
  admit job as the authoritative gate.
- Mailbox jobs never await (a job waiting on the mailbox would deadlock
  itself), and posted jobs must not raise.

### `state-epochs` (`agent/src/agent.ts`, `coding-agent/src/core/agent-session.ts`)

Pi's `agent.state.messages` is a live array that callers push onto and
assign. PiDrei publishes it as a **tuple that is only ever rebound**.

- **Writes**: `state.messages = xs` ports as-is (the setter stores
  `tuple(xs)`); `state.messages.push(x)` becomes
  `state.messages = [*state.messages, x]`; `splice`/`slice`-and-assign
  become a rebind. The agent's `_reduce` publishes `(*old, message)`.
- **Reads**: pin one read when a block reads the list more than once, and
  never assume a value read before an await is still current: mid-run
  writers (`prepare_request`, `finish_turn` via
  `_refresh_finalized_context`) rebind it.
- **Identity maps** (`WeakMap`/`WeakSet` keyed by message object) land in the
  session's run-scoped `id()`-keyed tables (`_entry_ids_by_message`,
  `_message_replacements`), which hold strong references, are written where
  upstream writes, and are cleared at the end of each prompt-loop iteration.
  Lookups that miss fall back to upstream's positional walk. Never use
  weakrefs or finalizers for these.
- **The tool loadout** (`_applyToolLoadout`) publishes
  `(tools, hidden_declarations)` as one frozen `_ToolLoadoutEpoch` under
  `_tool_loadout_guard` (an RLock held in sync code only, also around the
  tool registry rebind); readers pin one epoch. `_direct_call_error` (Pi
  1.11.0, `_directCallError`) is not such a reader: it builds its loadout at
  the call, as Pi does, in one hold of the guard over the active tools, the
  registry and the callbacks.
- **The base prompt options** (`_baseSystemPromptOptions`) are a published
  value too. Where Pi sets a field on the live object for its readers
  (1.10.0: the model, in `_currentBaseSystemPromptOptions()`), the readers
  take a copy with that field (`_current_base_system_prompt_options(base)`);
  a check-out keeps the value it read as its `source`.
- Mirrored tests that push onto `agent.state.messages` get the one-line
  rebind translation plus a comment naming this recipe.

### `freeze-at-seam` (`ai/src/types.ts`, the streaming adapters, `ai/src/utils/event-stream.ts`, consumer code)

Pi's messages are live mutable objects shared by reference. PiDrei's
message, content-block and usage types (`pidrei_ai/types.py`) are **frozen
dataclasses**. Producers build through the mutable mirrors in
`pidrei_ai/builders.py` (same field names, plus `freeze()`), and
`AssistantMessageEventStream.push()` freezes every event's message payload
at publication, so each pushed event carries an independent snapshot.

- **`types.ts` field changes**: a new or renamed message, content-block or
  usage field lands in the frozen type *and* its builder
  (`AssistantMessageBuilder`, `TextContentBuilder`,
  `ThinkingContentBuilder`, `ToolCallBuilder`, `UsageBuilder`,
  `UsageCostBuilder`), including the builder's `freeze()`, and in the session
  serde. Non-message types (options, compat, events, `Model`) stay plain.
- **Adapter diffs**: mutation lines (`block.text +=`, `output.usage.x = …`,
  `content.append`, `calculate_cost(model, output.usage)`) port verbatim,
  because the builders duck-type the field names. Only *construction* sites
  differ: where Pi constructs the streamed partial or its blocks, PiDrei
  constructs the `*Builder`. Complete values that are never mutated after
  construction (request-side conversion, final reconstruction) use the
  frozen types directly.
- **`event-stream.ts` diffs**: PiDrei's `push()` override is the seam.
  Delivery mechanics land under it (in `EventStream.push`); anything
  touching published payloads goes through the freeze. `stream.partial` is
  the producer-private builder.
- **Consumer diffs** (any package): code that *mutates* a message after
  publication (session edits, compaction, extension handlers, UI
  decoration) becomes constructing a new value (`dataclasses.replace`).
  Where Pi relies on the mutation being visible through the shared
  reference, decide explicitly what PiDrei does and document it (precedent:
  interactive mode's `message_end` abort decoration is a display-only copy;
  the persisted message keeps the provider's error text).
- **Tests** that drive producer internals construct builders (precedents in
  `test_openai_responses.py`, `test_registry.py`). Tests that shape a
  scenario by mutating a constructed message switch to `replace(...)` with a
  one-line note (precedent: `test_openai_completions_reasoning_details.py`).
- **Response timing** lands at the seam too: `AssistantMessageEventStream`
  records its start (`clock.now_ms()` and `clock.monotonic()`) when created,
  and `_time()` gives the final message (`done`, `error`, or the result
  passed to `end()`) its `duration_ms`. A builder gets the field before
  `freeze()`; a frozen message is replaced. Pi's conditions carry over: no
  timing once the stream is done, when the message already has a duration,
  or when its `timestamp` predates the stream (a forwarded deferred result).
  A Pi diff to when a response is timed lands in `_time()`, never in an
  adapter.
- **Never** reintroduce a mutable message type or `getattr` probing for
  builders in consumer code.

### `config-epochs` (`settings-manager.ts`, `auth-storage.ts`, both `models-store.ts`, `runtime-credentials.ts`, `model-runtime.ts`, `agent-session-runtime.ts`, `ai/src/models.ts`)

Pi's config services are shared mutable objects, safe on one thread.
PiDrei's publish **immutable snapshots swapped atomically**: readers pin one
attribute read and take no lock; writers copy, mutate privately, and rebind
under the service's writer lock. Public APIs are unchanged.

- **`settings-manager.ts` setters**: Pi's setter body
  (`this.globalSettings.x = v; markModified; save`) becomes
  `self._set_global("x", v)` for a single key,
  `self._set_global_nested(field, key, v)` for one nested key, or an
  `update(settings)` closure passed to `_update_global_settings` for
  multi-key or conditional logic. The closure runs Pi's mutation lines
  verbatim on a private deep copy (precedent: `set_model_thinking_level`).
  Never mutate the published settings dicts outside those helpers. Getters
  port 1:1; a getter returning several values from one group pins one
  settings read (precedent: `get_retry_settings`).
- **Read caches** (`auth-storage.ts`, coding-agent `models-store.ts`): the
  `(data, revision)` pair is one frozen `_AuthFileSnapshot` /
  `_ModelsFileSnapshot`, rebound whole; readers pin it before comparing
  revisions.
- **In-memory stores**: `_entries` is swapped on write, never mutated in
  place.
- **`ai/src/models.ts`**: the provider map is swapped on write and read
  lock-free. `_apply_auth` takes the caller-pinned provider;
  `get_auth_for_provider` is the PiDrei-only pinned variant that `get_auth`
  delegates to, so an upstream diff to `getAuth` lands in its body.
  createProvider's merged catalog is one published `(all, chat)` pair; the
  lists are never mutated after publication.
- **`model-runtime.ts`**: the composition inputs (config, extension
  providers, native providers, virtual models, composition errors) publish
  as one `_CompositionEpoch` via `_publish_composition()` under
  `_composition_guard`. Reader diffs land against a pinned
  `composition = self._composition`; request auth resolves provider, auth
  and headers from one pin. A new mutable composition input becomes an
  epoch field (inner dicts replaced, never mutated).
- **A retired model runtime** (Pi 1.11.0, `ModelRuntime.dispose()`): Pi's
  `lifetime` controller is one `CancelToken`. Every path that can refresh an
  OAuth token (`get_auth`, `_get_model_auth`, `refresh`) combines the
  caller's token with it and calls the combination's `cleanup()` in a
  `finally`; a new such path does the same.
  - `retire()`, which Pi does not have, is the synchronous half of
    `dispose()`: cancel first, then pin the credential writes in progress,
    one Event each. In that order a refresh that saw "not cancelled" is in
    the pin, and any other sends no token request.
  - `AgentSessionRuntime._apply()` cannot await, so it calls `retire()`. It
    sets the session, retires the old runtime and records its writes, then
    sets the services (Pi retires last): what the cancel aborts already finds
    the new session current, and a `dispose()` on another thread that reads
    the new services finds the old runtime's writes recorded. The writes are
    one tuple rebound under a thread lock, those already set dropped.
- **Scoped refresh** (Pi 1.11.0, `filteredCatalog`): `_filter_catalog` takes
  the catalog as an argument. Every snapshot write reads `get_models()`
  *before* it takes `_availability_guard`, because the read can run extension
  code (`modify_models`, a native provider's `get_models`) and that guard is
  a plain lock. The scoped publish in `refresh()` also bumps
  `_availability_refresh_seq`: in Pi the publish and the bump of the checks
  after it are one synchronous run, while here the checks start later and an
  older full pass could put the old models back in between.
- Multi-reads across awaits in consumers (agent-session compaction/retry
  reads, SDK header-transform timing) are **Pi's own shape** and port 1:1.
  Don't "fix" them into pinned reads; that would change observable
  mid-operation settings semantics.

### `nested-calls-channel` (`core/nested-tool-calls.ts`, `core/agent-session.ts`, `tools/tool-definition-wrapper.ts`, `agent/src/agent-loop.ts`, `agent/src/agent.ts`)

Pi records a tool's nested calls (`ctx.executeTool`) in a per-session runner
holding a `scopes` map, a mutable recorder per parent that nested calls write
into, and a `takeRecord()` that the session's `message_start` listener uses
to mutate `nestedCalls`/`usage` onto the tool-result message. On TonIO the
nested calls run in parallel, the parent can finish while some are still
writing, and the tool-result message is frozen at publication. PiDrei ports
the *promise*: the message carries a bounded snapshot of the nested calls
as of when the parent finished, `unfinished` for what was still running, and
nested usage summed into the parent's usage. It does this with a
producer/consumer channel and no shared mutable record
(`core/nested_tool_calls.py`).

- **One feed per top-level tool call.** The tool wrapper
  (`tool_definition_wrapper.py`) is the owner when its context carries no
  inherited scope. It opens a `NestedCallFeed` (unbounded channel plus a
  close guard) and builds the call's context through
  `ToolContextFactory(tool_call_id, cancel, scope)`. The `NestedCallScope`
  (`parent_id`, `feed`, `holds_queue`, a guarded counter for `<parent>/<n>`
  ids) rides in the context. Pi's `scopes` map, `takeRecord` and `clear()`
  have no counterpart.
- **Producers** send `NestedCallStarted` before a nested call runs and
  `NestedCallFinished` after. They never touch a record. A send after the
  owner closed the feed is a no-op: close and "open? then send" are one
  step under the feed's guard.
- **Consumer**: when `execute` returns, the owner drains the feed and
  `fold_nested_calls` folds the messages in order:
  - `NESTED_CALL_LIMITS` (256 calls, 8 KiB per call, 32 KiB total, 500
    error characters) are applied in `started` order, so the same calls drop
    as in Pi.
  - A `started` without a `finished` is `unfinished`; `complete` means not
    truncated and nothing unfinished.
  - Usage is summed from `finished`.
  - If `execute` raises with calls recorded, the wrapper returns the error
    result the loop would build, so the record survives; a raise with no
    nested calls propagates unchanged.
- **Onto the message**: the fold rides on `AgentToolResult` (PiDrei-only
  `nested_calls`/`nested_usage`). The loop moves it off the result into a
  frozen `_NestedCallsRecord` before the hooks and `tool_execution_end`
  (they see the tool's own usage, as in Pi), and
  `_create_tool_result_message` combines the usage (`combine_usage` in
  `pidrei_ai/utils/usage.py`) and sets `nested_calls`.
- **Depth**: Pi's record is flat at the top, with caps applied across the
  tree. A nested tool runs through a bound copy (`with_nested_scope`) whose
  execute carries the inherited scope; the wrapper sees it and acts as
  producer, never owner.
- **Cancellation** follows the tree by scope: each nested call is awaited in
  its caller's coroutine.
- **Events**: every level's `tool_execution_start/update/end` (with
  `parent_tool_call_id` set to the immediate parent) goes through
  `await agent.observe(event)` (see `dispatch-observe`). The dispatcher's
  close and observe's "open? then send" are one step under `events_guard`;
  an observe with no run, or after the close, is dropped. Never emit nested
  events from the nested call's coroutine directly.
- **Exclusive queue**: Pi's `queueTail` promise chain is a FIFO mutex, so it
  is a TonIO `sync.Lock` held with `async with` around the tool call; a call
  cancelled while it waits leaves the queue. (Not an Event-tail chain: the
  place in line is taken after an await, and a chain strands on a cancelled
  waiter.) `holds_queue` rides in the scope, so a nested call inside an
  exclusive call never re-queues.
- The runner exists from session construction; Pi creates it lazily, which
  would race between parallel tools.
- **Unchanged from Pi**: ids, event payloads, caps, error truncation,
  `run_tool_call`, hook plumbing with the parent id, the sequential decision.
- **Deviation to keep**: the record is taken when `execute` returns, one
  step before Pi's `message_start`. A call still unwinding during the
  `tool_result` hooks is `unfinished` here, where Pi may report it
  `ok`/`error`.
- **Tests**: Pi's `nested-tool-calls.test.ts` drives the recorder directly;
  the mirror drives the fold with the same message sequence. Runner tests
  port through the wrapper.

### `session-run-lifecycle` (`coding-agent/src/core/agent-session.ts`: `prompt`, `sendCustomMessage`, `_startRun`, the idle-path writers, the end of a run)

Pi decides whether a run is active and acts on the answer in one synchronous
step: starting a run, queueing input into it, persisting a message while
idle, and the run's last queue check together with its end. Here the callers
run in parallel, so every such decision shares a guard with its action.

- **Claim**: a starter (`prompt()`, an idle `triggerTurn` custom message)
  claims the run with `_claim_run_locked()` (busy flag on, abort flag
  cleared) in the `_state_guard` section that found no run active and
  `_run_input_closed` unset, then runs `_start_run`. A prompt decides twice
  (`_admit_prompt`): before model/auth validation (queue or raise), and after
  it, claiming, because a run can start while auth is checked. Pi 1.8.0
  decides twice as well (`c0b022eb`), so hunks to its second decision map
  onto `_admit_prompt`.
- **Prompt preflight vs tree navigation**: in one `_state_guard` section a
  prompt finds no compaction or navigation in progress (`_compaction_cancel`,
  `_branch_summary_cancel`) and increments `_prompt_preflight_count`. A
  synchronous decrement in a `finally` releases it after `_admit_prompt`
  claimed the run, so there is no gap. Navigation decides under the same guard
  (`_raise_if_tree_navigation_blocked` counts the preflight) and sets its
  marker there; it compare-and-clears the marker under the guard before
  `session_tree` and in its `finally`, so a navigation started from a
  `session_tree` handler keeps its own.
- **Run input**: input queued into a run (steering, follow-ups,
  `triggerTurn` messages while streaming) is posted under `_state_guard`
  while `_run_input_closed` is unset. The run closes its input
  (`_close_run_input`) before its final queue check and reopens it when the
  check found input; input that finds it closed waits on the event, then
  queues or takes the idle path. Settlement clears it.
- **Admission** (`_run_admission`, a TonIO lock): the idle-path writers
  (`record_bash_result`, `_append_custom_message_when_idle`) decide and
  persist under it. `_start_run` passes through it once after the claim, so
  a writer that decided before the claim finishes before the run reads the
  transcript; it is never held across the preparation, whose handlers reach
  those writers. The end of a run clears the busy flag and flushes both
  pending queues under it.
- **Busy while starting**: messages sent during the preparation queue into
  the starting run and are flushed before its first request; an abort
  during the preparation sets the abort flag, which `_handle_agent_event`
  turns into `agent.abort()` on `agent_start`.
- **Settlement**: runs started from `agent_settled` handlers are deferred
  (`_defer_until_settled`) and dispatched again afterwards.
- **Handing the claim back**: every exit after the claim releases it, where
  pi leaves the session busy when a flush or `onStarted` throws after the
  preparation, or a flush throws while it cleans up a failed preparation.
  `_release_run` clears the flag and flushes under `_run_admission`, then
  settles (a run started) or releases idle waiters (it did not), even when a
  flush failed. `_end_run` awaits it as its own coroutine (`gather`), so a
  cancel reaching the caller meanwhile does not cut it short. A caller
  unwinding a cancel cannot await: `_abandon_run` clears the run state
  synchronously and detaches the release, after `agent.wait_for_idle()`;
  a run cancelled after it started also sets the abort flag (it settles as
  aborted) and closes the run input until the settlement.
- An upstream hunk that adds a starter or changes one of these decisions
  keeps the decision and its action in one guarded section.

### `tui-island` (`tui/src/tui.ts`, `terminal.ts`, `stdin-buffer.ts`, `tui-main-screen.ts`, `tui-alt-screen.ts`, `coding-agent/src/modes/interactive/interactive-mode.ts`, `program-status-reporter.ts`, `core/extensions/runner.ts`)

PiDrei's UI is **passive state guarded by one reentrant thread lock**
(`state_lock`, with the terminal's lifetime), with independent loops (input,
render, timers, terminal events) working on it in parallel. The concurrency
contract is in `pidrei_tui/tui.py`'s module docstring. Component code is
untouched: component diffs port 1:1. What diverges:

- **Input** (`terminal.ts`, `stdin-buffer.ts`, `tui.ts` `handleInput`):
  - A read-ahead reader (`ProcessTerminal._read_input`) parses stdin with a
    synchronous `StdinBuffer`, whose flush timeout is a deadline the reader
    expires.
  - The reader completes the Kitty/DA negotiation (the Kitty activation is
    queued as an item and applied in input order) and hands terminal replies
    to the TUI's `_consume_terminal_reply`. Everything else is queued.
  - One consumer per terminal (`_consume_input`) runs Pi's `handleInput`
    stages under the lock (`_route_input`).
  - Diffs to parsing or to `handleInput`'s stages port into
    `stdin_buffer.py` / `_route_input`; diffs to how stdin is read or
    delivered land in the reader or consumer.
  - `stop()` drops queued items and never waits on input handling.
  - A failed stdin read goes to the reader's `on_error` (the TUI's
    `report_error`), Pi's stdin `error` listener: for a dead terminal the
    crash handler goes to `_handle_terminal_lost` (see **Exit**), and it
    reports anything else as a crash. End of input stays a silent return.
- **Synchronous input**: `handle_input`/`handle_mouse` and their callbacks
  are synchronous, as in Pi. Where Pi does I/O synchronously inside a key
  handler, PiDrei spawns it and registers the handle with
  `finish_before_next_input`, so the next key waits for it.
- **Suspend signal** (Pi 1.6.0, `setSuspendSignalHandler`): the TUI
  registers no signal listener; the process's signals have one receiver, the
  `SignalDispatcher`. Interactive mode's SIGTSTP handler forwards the signal
  with `suspend_signal()`, which queues the suspend as an input item (beside
  the Kitty activation) while the TUI owns the terminal and has a handler,
  and returns False otherwise; on False the handler runs `stop_on_signal`.
  `_route_input` hands the item to the suspend handler before any other
  stage, and a stop drops one still queued with its input generation.
  `set_suspend_signal_handler()` ports as is. A hunk to Pi's listener
  bookkeeping (`updateSuspendSignalListener`, `suspendSignalListening`) has
  no counterpart; a hunk to when the TUI owns the terminal lands on
  `_owns_terminal`. A SIGTSTP while `start()` or `stop()` runs is dropped:
  `suspend_signal()` queues it only while `_render_active` is set (Pi
  suspends once `start()` returns).
- **Rendering** (`requestRender`/`doRender`, both renderers):
  - `request_render()` sends a request object on a one-slot channel; a
    render loop draws one frame per request (no throttle; `force` rides in
    the request). Pi's cost-based spacing of content frames (1.11.0,
    `daedfce4`) has no counterpart, as its 16 ms throttle has none: requests
    collapse while a frame runs, so each frame draws the latest state.
  - A frame is `_compose_frame` (tree walk and what input reads back, under
    the state lock), then `_write_frame` (diff and output, render lock
    only). Pi's `doRender` body splits across the two: reads of live state go
    in the compose half, the diff against the previous frame in the write
    half.
  - The main screen's row reuse (Pi 1.10.0): `prepareFrame()` is the compose
    half's and `commitFrame()` the write half's. The compose half reads the
    previous frame's rows, which are render-private: both halves run under
    the render lock. A setting Pi invalidates the reuse for from a setter
    (`setShowHardwareCursor()` zeroing `previousPureRows`) is not written
    from the setter, which holds the state lock only: the frame carries the
    setting it was composed with, the commit keeps it, and the compose half
    reuses no row when the current setting differs.
  - Diffs to *when* a frame is scheduled land in
    `request_render`/`_render_loop`.
  - A frame's file I/O is queued with `_defer_frame_io` and runs after the
    state lock is released, also before a frame's error propagates. Where Pi
    writes synchronously and then builds text from the outcome (the width
    crash log, 1.6.1), the error is built first and the queued write amends
    it on failure; a failed write never replaces the error.
  - Pi's `contentChanged` (1.6.0) rides in the render request like `force`:
    `request_render()` sets `content` before its send, scroll-only paths
    call `_request_view_render()`, which sets nothing, and the loop hands
    `content` to `_compose_frame`; `_set_focus_internal` requests a frame
    where Pi only sets the flag.
- **Timers**: `pidrei_utils.timers.Timeout`/`Interval` are plain primitives.
  A callback that touches UI state takes the lock itself. A callback whose
  late run (a fire racing `cancel()`) would undo newer state either
  re-checks its own state, or mutates nothing and computes from a deadline
  instead.
- **`interactive-mode.ts`**:
  - Helpers mutate in place under `with self.ui.state_lock:`. The lock is
    reentrant, so a diff inside a helper ports 1:1 inside the hold.
  - The session listener applies `_handle_event` under the lock, dropping
    events from a session that is no longer current.
  - Flows Pi runs across awaits apply each stretch between two waits in one
    hold. A new awaited step splits the hold there; PiDrei-only I/O (a Pi
    sync call that is async here) is prefetched before the hold.
  - Handlers Pi writes as `async` but that are reached from sync callbacks
    run their pre-await prefix synchronously and spawn the rest with
    `_spawn_flow`.
  - **The external editor** (Pi 1.11.0, `stopForExternalEditor`):
    `stop_for_external_editor` is async, since stopping the UI is. The stop
    stays in the key's completion, before the edit is spawned; Pi has it
    inside the edit's `try`. A stop that raises goes to the crash handler.
- **Errors** that nothing up the stack can take go to `TuiBase.report_error`
  (the installed crash handler).
- **Extensions**:
  - `ctx.ui` setters and getters are synchronous, one hold each;
    `ctx.ui.apply(fn)` groups changes.
  - Dialogs mount at call time and return a `tonio.spawn` handle for the
    answer.
  - Dialogs in the editor slot (select, confirm, input, editor, inline
    custom) form one stack, `_extension_dialogs`, guarded by `state_lock`
    (Pi 1.4.0's `extensionDialogs`). Push, remove and show-top are
    synchronous under the lock; a dialog removes itself when it settles, and
    removing the visible one shows the previous dialog or the editor. Where
    Pi's per-kind fields had first-settle claims, a dialog's settle is its
    removal from the stack.
  - Component factories are synchronous and run under the lock.
  - Factories receive `ExtensionTui` (`modes/interactive/extension_tui.py`),
    a guarded wrapper, not the TUI. A new `TUI` member that Pi extensions use
    lands there, guarded.
  - Pi's global `setTimeout`/`setInterval` in an example become
    `tui.timeout`/`tui.interval`; examples never import private modules.
  - A `pi.events` handler's error reaches the runner's listeners through
    `runtime.report_error`, which checks `_stale_message` and calls the
    listeners under `ExtensionRunner._stale_guard` (a reentrant thread lock,
    sync only: a host's listener may dispose its session, which invalidates
    the runner); `invalidate()` sets `_stale_message` under it. Lock order: that guard, then
    the UI state lock (a listener may take it); `invalidate()` is never
    reached under the state lock.
- **Program status** (OSC 7501):
  - The terminal's program status state (the held status, support, the
    pending support query) is under `ProcessTerminal._protocol_lock`, with the
    Kitty/DA negotiation. The query goes out in the startup burst before the
    DA query. The reader checks for the query's echo first, under that lock:
    it marks support and writes the held status. The reply never reaches
    input. The DA reply ends the wait for an echo. `set_program_status()`
    stores and writes under the same lock, so a status set before support is
    confirmed is written once it is.
  - `ProgramStatusReporter` (`modes/interactive/program_status_reporter.py`)
    is called both under the UI state lock (session events, dialog mounts and
    hides) and outside it (logins), so its state has its own thread lock. It
    writes to the terminal while holding that lock, so writes follow the
    order of state changes. Lock order: UI state lock, then the reporter's
    lock, then the terminal's protocol lock. The reader never calls the
    reporter.
  - The blocked status follows the dialog stack: showing the top dialog sets
    its blocked status (none when the editor is back), in the same hold, so
    removing a dialog that is not visible leaves the status alone.
  - Startup dialogs (`cli/startup_ui.py`, Pi 1.6.1) run before any reporter
    exists: `_show_startup_dialog` calls the startup terminal's
    `set_program_status` before `start()`, the terminal holds the status
    until support is confirmed, and `stop()` clears it. Their "answered
    once" claim is made in the key callback (the prefix of Pi's
    `void finish()`), which then spawns the teardown.
- **Program resume** (OSC 7577, Pi 1.7.0):
  - `ProgramResumeReporter` (`modes/interactive/program_resume_reporter.py`)
    is built like the status reporter: it is called under the UI state lock
    (session events, the session rebind) and outside it (init, shutdown, the
    resume after a suspend), so `reported` has its own thread lock, and it
    writes with `terminal.write_sync()` while holding it. `reported` is the
    command value, compared with `==`, where Pi compares its JSON. Lock
    order: UI state lock, then the reporter's lock, then the session
    manager's (the command getter reads it).
  - The command is built without filesystem I/O. Pi's `getResumeArgs()`
    checks `fs.existsSync(sessionFile)`; here `_get_resume_args()` asks
    `SessionManager.has_session_file()`, the manager's own record of having
    opened or written the file. The exit hint (`format_resume_command`) uses
    the same function, so it is synchronous. The difference to keep: a
    session file deleted from outside while the session runs still gets a
    command.
  - Pi's "first prompt written" timing holds: the session calls its
    listeners, then awaits the persist, and the next event is delivered only
    after it, so the reply's `message_start` sees the file.
  - `_main` applies `--agent-dir` and takes `OSC7577_TOKEN` out of
    `os.environ` first thing, before anything reads the agent dir or starts
    a process. `config.get_agent_dir()` reads the environment on every call;
    never cache it at import.
  - `clear()` also closes the reporter, in the same hold: later reports do
    nothing. Pi clears and unsubscribes from the session without an await in
    between; here a session event can reach the reporter after the clear and
    would report the command again.
  - A restart after a terminal handoff calls `report_again()`, as the resume
    after a suspend does: the external editor's, and an extension's
    (`ExtensionTui.start()`, which is handed the reporter). The agent keeps
    running during the handoff (Pi's `spawnSync` stops it), a report made
    then is held until the restart, and a terminal ignores a report that
    arrives far from its clock.
  - A hunk to `getResumeArgs()` or `getProgramResumeCommand()` ports into
    the synchronous functions; a new reporter call site goes beside Pi's,
    inside the hold it finds there.
- **Exit**: Pi 1.4.0's restore of terminal modes when the process exits
  without `stop()` (`9df819de`, a `process.on("exit")` handler in
  `terminal.ts`, `tui.ts`, `tui-alt-screen.ts`) is not ported. Every PiDrei
  exit with a TUI up runs `ui.stop()` or returns through `main()`; a hard
  kill leaves the terminal as it is. Hunks to that handler are dropped.
  Pi 1.6.0's `flushStdout()` is `drain_output()` before a `hard_exit`; after
  a `ui.stop()` that returns to the caller it is dropped, since the stop
  returns once the terminal's output is written.
  A lost terminal (Pi 1.8.0's `handleTerminalLost`, ruled for 1.8.0 in its
  shrunk form) is `_handle_terminal_lost`: under `_shutdown_guard` it marks
  the shutdown, arms a 5 s `Timeout` whose callback kills the tracked
  children and calls `hard_exit(129)`, and, unless a shutdown is already
  running, runs `runtime_host.dispose()` on a detached coroutine and exits
  the same way when it ends; nothing is written to the terminal. The two
  `OSError` arms of `shutdown()` call it for a dead-terminal error and fall
  through. The crash handler still chooses by errno
  (`is_dead_terminal_error`), where Pi dropped that check: a failed stdin
  read and a raw-mode failure arrive through it here. Pi's `terminal_lost`
  crash record and its notice at the next start are not ported (no crash
  log).

### `terminal-colors-loop` (`tui/src/tui.ts`, `terminal.ts`, `theme/theme-controller.ts`, `theme/theme.ts`)

Pi's `applyTerminalColors(reported)` is synchronous and called from three
places: the settled query, a late reply, and a scheme change. In PiDrei the
apply is async (`set_theme` reads theme files) and those callers are
separate coroutines, so interleaved applies could land an older report after
a newer one. Every colour report therefore goes through the TUI's
terminal-event loop.

- **TUI surface**: `query_terminal_colors(timeout_ms) -> tonio.Event` and
  `on_terminal_colors(listener)`. The sync prefix registers the query; the
  burst write (OSC 10/11/4;0–15 plus DA1) and the timeout run on their own
  coroutine. The returned Event is set by the terminal-event loop after the
  listeners handled the query's first report, or directly when the TUI is
  stopped. Startup awaits it before building the header.
- **Reader side** (`_consume_terminal_reply`): it accumulates OSC answers
  into the pending query under `_query_lock`. On the DA1 reply or the 18th
  colour it settles the query and sends the report; a reply after
  settlement is one more (late) report. A failed burst write reports an
  empty report. Nothing theme-related runs on the reader.
- **Every report** is sent under `_query_lock` to `_terminal_events` as
  `("colors", report, applied | None)`; `stop()` swaps and closes the
  channel under the same lock. The single consumer delivers colour reports
  to the `on_terminal_colors` listener and scheme reports to
  `on_terminal_color_scheme_change`, in arrival order.
- **Controller**: every theme application (settings, selections, previews,
  instance sets, both terminal listeners) runs under `_apply_lock` (a TonIO
  lock), so a terminal report never lands between a user's resolve and
  apply. No TUI lock is held across its awaits.
- **Theme globals** (`_terminal_colors`, `_terminal_colors_pending`,
  `_terminal_color_scheme`) live under `_theme_state_lock`, guarded by the
  conftest's `_terminal_colors_guard`. `Theme.colors` publishes one
  `(terminal, colors)` tuple.
- **DA1**: only the DA1 owed to the Kitty query is swallowed; later DA1
  replies reach `on_reply` so the colour query can settle on them.
- **Tests**: the colour, detection, controller and TUI query tests drive the
  reader with reply bytes and assert on what the consumer applied; the
  timeout path uses a manual clock.

### `subagent-inprocess` (`coding-agent/examples/extensions/subagent/index.ts`)

Pi's subagent example spawns a `pi` child process per task and parses its
JSONL stream. PiDrei runs each task as an **in-process `AgentSession`**
(`examples/extensions/subagent/__init__.py`, `run_single_agent`): on TonIO
the sessions run in parallel and a process buys nothing. The result-dict
contract is the seam: `messages` stay camelCase wire dicts, so mode logic,
params and rendering port side by side.

- **Fields**: `status` (`pending | running | completed | failed |
  aborted`), `errorMessage`, `stopReason` and `isError` in the details are
  pi's. `exitCode`, `stderr` and `terminationSignal` don't exist: the
  `Signal:`/`stderr:` evidence and render lines are left out, and a hunk
  keyed on them ports onto `status`/`errorMessage` or is dropped.
- **Hunks in `runSingleAgent`** or the subprocess plumbing translate by
  intent into the in-process runner:
  - A new CLI flag becomes the matching `CreateAgentSessionOptions` field or
    construction argument.
  - JSONL-parsing changes map onto the typed session events (`message_end`
    for user, assistant and tool result messages).
  - Spawn errors and failed or signalled exits are an exception from session
    setup or `session.prompt()`: one `except Exception` gives a `"failed"`
    result whose `errorMessage` keeps an error the run already reported, else
    `str(error)` (pi's `||=`). `CancelledError` passes.
  - `signal.aborted` checks are `cancel.cancelled` at the same points.
    Cancellation is `cancel.on_cancel` → a spawned `session.abort()`, under a
    guard that ignores an abort once the run has ended (pi's `exited`
    check); an aborted run returns its `"aborted"` result. An abort before
    the session claimed its run is held and issued from
    `PromptOptions.preflight_result("started")` (after the claim, before the
    first request). A missing task cwd fails the task before setup (pi's
    spawn `ENOENT`).
  - SIGTERM/SIGKILL escalation, watchdogs, temp prompt files and the pi
    binary lookup have no counterpart.
- **Failures are results**: execute returns content plus details (pi's
  `isError` comes from the `tool_result` hook reading `details.isError`),
  never raises for a failed child.
- **Divergences to keep**:
  - Subagent sessions load no extensions.
  - An unknown frontmatter `model:` fails the task.
  - `on_update` streams per delta.
  - A PiDrei-only `concurrency` parameter bounds parallel mode.
- **Updates are snapshots**: `emit_update` sends `snapshot_result()`, since
  the runner keeps appending after handing an update off.
- **Parallel updates go through one aggregator**: each subagent stores its
  slot in a `tonio.Result` and ticks a channel; a single `aggregate()`
  coroutine builds every combined view and is the only caller of
  `on_update`. Upstream hunks to `emitParallelUpdate` port into
  `emit_parallel_update`, per-child update hunks into `task_update`.
- No tests (example extensions have none); Pi's subagent project-trust
  regression and `subagent-extension.test.ts` with its child fixture are
  dropped, since they drive a child process.

### `no-telemetry` (`first-time-setup.ts`, settings-manager analytics accessors, `settings-schema.ts`, `settings-defaults.ts`)

PiDrei sends no telemetry, so it doesn't ask about it either: it has no
first-time setup, and `SettingsManager` has no
`enableAnalytics`/`trackingId` accessors. Since Pi 1.6.1 Pi's first-time
setup only asks the analytics opt-in (`f8149d1a` deleted its theme step), so
nothing of it is left to port. Upstream hunks to `first-time-setup.ts`, to
`shouldRunFirstTimeSetup`/`showFirstTimeSetup` and to their wiring
(`main.ts`, the dialog's blocked status in `startup-ui.ts`), to those
accessors, to the startup wiring that shares analytics, and their test cases
are skipped. A new upstream consumer of those settings (a privacy command, an
analytics sink) is a telemetry feature: drop it the same way.

The settings schema and defaults (`core/settings_schema.py`,
`settings_defaults.py`) have no `enableAnalytics` or `trackingId`; upstream
hunks to the analytics keys are skipped. Pi 1.7.0 removed its install ping
with `enableInstallTelemetry` and `PI_TELEMETRY` (`484da3a8`). PiDrei never
had the ping. It had kept that setting's other half, the switch for provider
attribution headers, as `enableProviderAttribution`; that went with Pi's
(ruled for 1.7.0), so a leftover key in a user's file is ignored.

**Client identity** (Pi 1.4.0, `adc5fa9f`/`04a93bad`). The mechanism ports:
`pidrei_ai/utils/identity.py` (`ClientIdentity`, the merge, the User-Agent
and attribution headers each adapter applies below provider, model and
request headers), `Agent.identity`, and `core/client_identity.py`, which
builds the session's identity with `PIDREI_ATTRIBUTION`, always, as Pi does
since 1.7.0 (there is no opt-out). The values stay PiDrei's: attribution
name `pidrei`, URL `https://github.com/gi0baro/pidrei`, categories
`["cli-agent"]`, NVIDIA billing origin `PiDrei` (the project's casing rule;
Pi's upper-case-first rule applies to any other name), User-Agent
`pidrei/<version> (<platform>; python/<version>; <arch>)`, short form
`pidrei`. The Codex originator and the xAI OAuth referrer are not
attribution and stay `pidrei`. Upstream hunks to the mechanism port 1:1;
hunks to Pi's own values do not. The client token of Pi 1.11.0
(`ClientIdentity.client`, a product name appended to the User-Agent) is not
ported: it only goes to Pi's own services.

### `config-schemas` (`coding-agent/src/core/settings-schema.ts`, `settings-defaults.ts`, `key-id-schema.ts`, `mcp-config-schema.ts`, `mcp/src/config-schema.ts`, `scripts/generate-schemas.ts`, `scripts/generate-references.ts`, `schemas/*.schema.json`, `docs/models-configuration.md`)

Pi generates JSON Schemas for `models.json`, `settings.json`,
`keybindings.json`, `mcp.json` and themes from its TypeBox schemas. PiDrei
keeps the same schemas as Python dicts (`pidrei_ai/providers/model_schema.py`,
`compat_schema.py`, `core/model_config.py`, `settings_schema.py`,
`keybindings_schema.py`, `key_id_schema.py`, `core/mcp_config_schema.py` on
`pidrei_mcp/config_schema.py`, `modes/interactive/theme/theme_schema.py`)
and renders the five artifacts into `packages/pidrei/pidrei/schemas/` with
`make config-schemas` (`packages/pidrei/scripts/generate_schemas.py`).

- **Generated, never hand-edited**: an upstream hunk to a schema module or
  to `schemas/*.json` lands in the Python module, then the artifacts are
  regenerated; a test checks they match the committed files.
- **The `models.json` reference page** (ruled for 1.4.0):
  `docs/models-configuration.md` is rendered from the same schemas by
  `packages/pidrei/scripts/generate_references.py` (`make references`;
  `test_references.py` checks the committed page is current). Hunks to Pi's
  generator port to it; hunks to Pi's page come from the schema modules and
  a regeneration, never a hand edit.
- **URLs are PiDrei's** (ruled for 1.2.0): `$id` and the `$schema` values in
  docs and built-in themes point at
  `https://raw.githubusercontent.com/gi0baro/pidrei/master/packages/pidrei/pidrei/schemas/<name>.schema.json`
  (`SCHEMA_BASE_URL`), never `pi.dev`.
- **The settings schema describes PiDrei's settings**: no `npmCommand`
  (packages install from git and local paths), no `markdown.mermaid`
  (Mermaid rendering is not ported), PiDrei's `codemode.typeCheck`, and the
  `no-telemetry` keys. New upstream settings port into
  `settings_schema.py` and `settings_defaults.py` together.
- **The `mcp.json` schema describes PiDrei** (1.8.0): `describe_namespace()`,
  the `clientName` default `pidrei`, and `clientRegistration` (its text and
  its `auto` and `cimd` options) saying that `auto` registers dynamically
  and `cimd` uses pi's document (`mcp-extension`). pidrei-mcp's maps keep
  pi's generic text, and their `required` lists are written by the composing
  object (pi's `opt()`). Run-time parsing does not use the schema: the
  validators in `pidrei_mcp/config.py` and `core/mcp_servers.py` are the
  ones pi kept, and a test checks that they agree with it.
- **Key ids at runtime**: the published key-id pattern keeps Pi's `$`, which
  is right for the ECMAScript validators editors run; Python's `$` also
  matches before a final newline, so `keybindings.json` is validated against
  the `\Z` variant (`RUNTIME_KEYBINDING_VALUE_SCHEMA`). A new pattern that
  can reject a newline gets the same pair.
- **Compat keys need a field too**: Pi derives its compat types from the
  schema; the compat classes in `pidrei_ai/types.py` (`GoogleCompat` and the
  others) are hand-written dataclasses. A key added to Pi's schema (1.11.0:
  `thinkingConfig`, `requiresToolCallId`) gets its field there as well, or
  the catalog loader drops it without an error.

### `anthropic-federation` (`ai/src/api/anthropic-messages.ts`)

Pi hands `@anthropic-ai/sdk` a workload identity federation `config` and the
SDK exchanges and caches the token. PiDrei has no SDK, so
`pidrei_ai/auth/anthropic_federation.py` ports that behaviour from the SDK
version pi pins (`lib/credentials/*`), over the `auth/oauth/http.py` seam:

- One process-wide token cache for the current `(base_url, config)`,
  swapped under a thread lock (pi keys its client on `fetch` too, which has
  no counterpart). The ai and pidrei conftests guard it.
- The SDK's refresh policy (120 s advisory, 30 s mandatory, 5 s backoff
  after a failed advisory refresh). Each exchange is a detached coroutine;
  callers join it through an Event, so a cancelled caller stops waiting
  while the exchange finishes for the others. Cache state sits behind a
  thread lock that is never held across an await.
- `_PunkreqAnthropicClient` applies the token per request. A 401 only
  invalidates the cache: pi runs the SDK with retries off, so the request
  still fails and the next one exchanges again.
- Deviations from the SDK: a 30 s exchange timeout, no 1 MiB response cap.

Hunks in `anthropic-messages.ts` that pass federation options to the SDK
client, or a bump of pi's SDK pin that changes `lib/credentials`, land in
that module and `_PunkreqAnthropicClient`, read against the SDK source at
the version pi pins. The resolver half (`providers/anthropic.ts`,
`get_anthropic_federation`, the env constants) ports 1:1.

### `session-keyed-state` (`ai/src/api/anthropic-messages.ts`, `ai/src/api/strict-tool-rejections.ts`)

Pi keeps per-session adapter state in module-level `Map`s and `Set`s keyed by
session id (Anthropic message threads; the sessions whose strict tools Claude
rejected, shared with Bedrock) and reads, compares and updates an entry in one
synchronous step. Here any worker running a `stream()` touches the same
state, so it follows the Codex adapter's session maps
(`openai_codex_responses.py`):

- Module state behind a module `threading.Lock`, never held across an await.
  A `Map`/`Set` used for its insertion order (the 10,000-session caps) is an
  insertion-ordered `dict`; pi's delete + set + evict-oldest, or `add` +
  evict-oldest, is one hold (`setdefault` where pi's `Set.add` keeps an
  existing member in place).
- Cleanup registered at import with `utils/session_resources.py`, Pi's
  `registerSessionResourceCleanup` callback body under the lock (`if
  session_id:` mirrors pi's truthiness: an empty id clears everything).
- Work Pi does inside the step that is heavy (hashing the request prefix
  serialises the conversation) runs outside the lock: pin the entry, compute,
  then claim under the lock only if the stored value is still the pinned one.
  A lost claim takes pi's path for a missing entry (a full request starting a
  new thread). The prefix hash never leaves the process and is a `hashlib`
  digest, not pi's `shortHash`.
- What is recorded is a value: the thread reply is converted from a frozen
  snapshot of the builder (`freeze-at-seam`), never the builder itself.
- Each piece of state has a `reset_*() -> bool` for the fail-loud conftest
  guards in the ai and pidrei conftests; mirrors mirror pi's `afterEach`
  `cleanupSessionResources()` as a module autouse fixture.
- **Upstream diffs**: a hunk that changes what is stored, compared or sent
  ports 1:1 inside the hold (or, for a heavy computation, between pin and
  claim). New per-session module state in any adapter lands on the same
  mechanism, with a cleanup registration and conftest guards.

### `network-error-class` (the streaming adapters, `ai/src/utils/retry.ts`, `provider-retry.ts`, `error-body.ts`, `diagnostics.ts`)

Pi learns that a request failed in the exchange itself from the error text:
its SDKs report `Connection error.`, undici a cut body as `terminated`, and
the retry patterns match those. PiDrei's transport is punkreq, whose texts are
hyper's and the OS's; several match no pattern (a body cut on HTTP/1, an
unreachable network), and they change between releases. PiDrei decides from
the class, `http.TransportError`, where the exception is still in hand:

- **The report.** `http.describe_transport_error` (the seam, the only module
  that names punkreq's classes) builds the message from the class and the
  host of the request. `provider_error_text` (`utils/error_body.py`) returns
  it for a transport error and `str(error)` otherwise; `normalize_provider_error`,
  the Anthropic error arm and `format_mistral_error` take their text from it.
- **The mark.** Each streaming adapter's error arm calls
  `append_network_error_diagnostic(output, error)` after it has set the stop
  reason and `error_message`. For a transport error on a message that stopped
  with `error` it appends a `network_error` diagnostic holding the transport's
  own error. An aborted request gets none.
- **Agent-level retry.** `is_retryable_assistant_error` accepts a message
  carrying that diagnostic, after the non-retryable patterns. The pattern
  lists are Pi's and port verbatim: nothing of PiDrei's goes through them.
- **Request-level retry.** `retry_provider_request` has an arm for
  `http.TransportError`, the SDKs' `APIConnectionError` (no status): retried
  while retries remain, after the plain backoff.
- **Upstream diffs**: a new streaming adapter gets the call in its error arm.
  A hunk to an error arm ports around it. New retry patterns port as they
  are. A hunk that makes Pi classify a network failure some other way
  (a class check on an SDK error, a new diagnostic) is weighed against this
  recipe instead of being ported beside it.
- **Tests**: `test_network_error_reporting.py` (a failed connect and a body
  cut mid-stream through two adapters), `test_http_describe_transport_error.py`,
  and the pidrei-only cases in `test_retry.py` and `test_provider_retry.py`.

### `codemode-python` (`codemode/src/runtime/prelude-source.ts`, `runtime/host.ts`, `declarations.ts`, `discovery.ts`, `source.ts`, `coding-agent/src/extensions/codemode/tool.ts`, `execute.ts`, `index.ts`, `docs/codemode.md`, the codemode tests)

Pi's codemode scripts are JavaScript, run in QuickJS compiled to wasm, one
worker per script. PiDrei's are Python, run on Monty from a pool the
extension owns. The behaviour ports; the script language, the sandbox
machinery and the text that shows JavaScript do not.

- **Behaviour changes port**, re-expressed in Python: a new global, option,
  limit, error case or result shape lands in `pidrei_codemode` and the
  extension. Script API names are snake_case with keyword options
  (`searchTools(q, { limit })` is `search_tools(q, limit=...)`,
  `generateImages(model, context, { aspectRatio, size })` is
  `generate_images(model, context, aspect_ratio=..., size=...)`); keys inside
  data keep their wire spelling (`stopReason`, `mimeType`,
  `structuredContent`). The extension's `_bind` refuses a keyword the global
  does not take, which is Pi's check for unknown option keys; Pi's checks on
  an option's value port, and `None` means the option was not given.
- **Model-visible text is PiDrei's own** here (the `AGENTS.md` exemption):
  the description, prompt snippet and guideline, the declarations, the errors
  scripts see, and `docs/codemode.md`. Keep Pi's new wording wherever it does
  not name JavaScript, QuickJS or JS syntax; translate what does (`undefined`
  is `None`, object literals are dicts, `Promise.allSettled` is
  `all_settled`, `// @options` is `# @options`). Strings outside these
  regions (the result framing, store hints, image errors, `tool_search`'s
  text) stay byte-identical.
- **Declarations**: a change to Pi's TypeScript renderer is re-expressed in
  the Python stub renderer (`pidrei_codemode/declarations.py`), and the
  stubs must still pass Monty's type checker: check a script against them.
  - Constraint tags go on the property's `# ` comment line, as Pi's on its
    `//` line. `@integer` is not rendered (the stub's `int` says it), and
    `@default` values are Python literals (`True`, `None`, dict/list reprs).
  - An object with known properties that also allows extra keys
    (`additionalProperties` true or a schema), Pi's index signature,
    renders as `TypedDict(..., extra_items=Any)` (or the extra schema's
    type); without known properties it stays `dict[str, T]`.
  - A content block typed as one compact open `TypedDict` (MCP results)
    cannot be narrowed to `ImageBlock` by a `type` check, so `image()`'s
    stub also takes `Mapping[str, Any]`; the runtime validation decides.
- **Discovery** (1.9.0, `pidrei_codemode/discovery.py` for Pi's
  `discovery.ts`): the catalog, the searches, the section's budget
  selection, the namespace budget and index form, the first-sentence and
  note lengths and the two-level output outline port 1:1. What `api()`
  writes is PiDrei's own (ruled for 1.9.0):
  - **The call** is `api(*names, query=None, namespace=None, limit=None)`.
    Names are positional and may be several; a string that names no
    namespace or tool is a search, as in Pi. `namespace` and `limit` apply
    to `query`; `namespace` alone shows the namespace. One scoped search per
    call, where Pi takes several `{ query, namespace?, limit? }` objects.
    Hints inside answers use the keyword form.
  - **The notation** is a second renderer in `discovery.py`, not the stub
    renderer (whose form is about 2.5 times as long). Every type is written
    as Python's typing writes it: an object is the dict a functional
    `TypedDict` takes (quoted keys, `NotRequired[...]`, `Literal[...]`),
    never `key?: T` or unquoted keys. A tool is its description as `#`
    lines, then `await tools.<id>(<parameters>) -> <result>`, the
    parameters as the stubs render them, one per line with a trailing
    `# note` when any has a note; parameters whose names cannot be keywords
    are the dict passed with `**`. A titled schema is declared once per
    answer (`type McpContent = {...}`). Where this says nothing the notation
    follows the stub renderer (`Never`, `dict[str, T]`, `allOf` as its one
    renderable part or `Any`).
  - A change to Pi's compact TypeScript renderer is re-expressed in this
    one; a change to what an answer contains (which tools, how much of
    them, in what order) ports as is.
  - `DiscoveryTool` is plain data with an optional stub `sample`. Hosts
    that show stub declarations (`describe_tool()`, `search_tools()`, the
    section) fill it from one `render_tools` pass; `tool_search` builds its
    catalog without one, so it renders no stubs under the loadout guard.
  - The discovery catalog is built before the script starts
    (`execute_codemode`), not on the first discovery call as in Pi: the
    discovery calls of one script run in parallel here. It is built again,
    whole, after a pending namespace stopped being pending (1.10.0). The
    catalog and the settled count read before its build are one value
    (`_BuiltCatalog`), replaced whole; a rebuild renders the script's start
    tools first, then the arrived ones, in one pass, so the start tools
    keep the stubs' type names.
  - Not ported: `offeredToolsLine()` (its only caller is durable) and the
    error for a script whose own `const`/`let` hides a global (it rewords a
    QuickJS error Python does not have).
- **Loose names** (1.9.0, ruled): Pi's sandbox calls the one tool a member
  names but for case and punctuation (`tools.Bash`, `models.Classify`).
  Here that is resolved on the host only: `_call_tool` and the `models.*`
  lookup in `runtime/host.py` (`_loose_member`), the missing-tool hint
  pointing to `api("<name>")`, and the MCP extension's loose
  `_reaches_server`. It covers `call_tool("Bash", ...)` in every
  configuration and `tools.Bash(...)` with the type check off; with the
  check on such a script is still rejected before it runs. The type check
  and the stubs are not touched for it. Namespaces written as members
  (`tools.mcp__github.get_me()`, `tools.mcp.github.get_me()`) are not
  ported, nor the dotted-chain join in the script-reach scan: no rewriting
  of the script before the check, no namespace classes in the stubs. A Pi
  test of a loose member runs through `call_tool` and with the check off;
  one of a namespace member is not mirrored.
- **Pending namespaces** (1.10.0, ruled): tools that arrive after a script
  started (recipe `pending-namespace-result` for the declaration).
  - The type check and the stubs are never loosened for them. With the
    check on, `execute_codemode` waits, before it renders the stubs, for
    each pending namespace whose name a word of the script contains
    (`named_pending_namespaces`), a minute at most and within the script's
    `timeout_ms`, which the wait counts toward. A tool that arrived is then
    checked like any other; one that did not, or a mistyped name, is
    rejected by the check. With the check off nothing waits before the
    script. This up-front wait is PiDrei's own.
  - `call_tool("…")`, `tools.<name>(...)` with the check off, and the
    lookups that name a pending namespace wait where they are called, as in
    Pi. Pi resolves a late call in its prelude and worker protocol; here it
    is `_Execution._call_tool` (`runtime/host.py`): the exact name, the one
    loose match, then a pending namespace matched segment by segment
    (`_pending_call_name`), handed to `execute_pending(name, args)`.
  - The pending namespaces are read before the callable tools, at a
    script's start and for the section: a namespace can stop being pending
    between the two reads.
  - A waiting call is cancelled with the execution's scope; Pi's race
    against the abort signal has no counterpart, and `finish()` marks the
    row cancelled. A late tool's arguments are treated as a listed tool's
    (`drop_none_optionals` on the tool rendered once it is resolved).
  - The `codemode` tool's `reaches_tools` returns `[]`, as in Pi. A hunk to
    Pi's per-call waits ports into `_ScriptPending`; one to how scripts
    spell pending tools as members is not ported (Loose names, above).
- **The description** (1.9.0, ruled): `codemode_description(type_check=...)`
  is Pi's shrunk text in Python plus PiDrei's five own lines, which stay on
  every port: the Python subset, keyword arguments only, the type-check
  paragraph (shown only when scripts are type-checked), `all_settled`, and
  `has_tool`/`call_tool`. A Pi change to its description lands in the
  paragraphs that are Pi's sentences.
- **The `codemode` section** (1.9.0): a `before_agent_start` handler of the
  extension writes or removes `sections["codemode"]`. `listed`, the direct
  tools active when the section was last written, is one frozen set rebound
  whole by the handler and read by `prepare_loadout`. The section renders
  every callable tool in one pass, in the order the stubs are rendered in
  when a script runs, so its type names are the stubs'. Left as is, with a
  comment in `create_codemode_section`: when the callable tools change
  during a run and two tools generate the same type name, a type-check
  message can show another number suffix until the next prompt.
- **JS-only machinery is dropped**: the QuickJS worker, wasm loading, the
  host/worker protocol, the `tools` proxy, promise and microtask handling,
  and the sandbox placements and deterministic runs built on them (Pi
  1.2.0: `RemoteCodemodeSandbox`, `InlineCodemodeSandbox`,
  `CodemodeSandboxBase`, the `portable`/`cloudflare` entries,
  `sandbox.start()`). The files that hold only that are `DROPPED` in the
  classifier.
  - Pi 1.3.0's worker admission (`acquireWorker()`, `onWorkerStarted()`,
    the process-wide two-worker counter and its "worker limit reached"
    error) is dropped too. It bounds Bun workers that keep running after a
    non-blocking `terminate()`. PiDrei's `stop()` SIGKILLs the Monty worker,
    so none outlives its script, and Monty's pool already bounds checkouts by
    queueing them; a cap that rejects would fail a parallel codemode call
    that waits today. Pi 1.4.0's queueing in front of it (`885a564b`: the
    wait queue, its 60 s cap, `PI_CODEMODE_MAX_WORKERS` and their docs) is
    dropped with it.
- **PiDrei-only, kept on every port**: the type check before the script runs
  (`codemode.typeCheck`, the factory's `type_check`); `all_settled`,
  `has_tool` and `call_tool`; `store(key, None)` deleting; a final expression
  line as the script's value (Monty's checker rejects top-level `return`);
  keyword-only tool calls; the 60 s execution cap; the uncatchable memory
  limit; the pool opened on `session_start` and closed on `session_shutdown`.
- **Output limits** (`MAX_OUTPUT_CHARS`, `MAX_OUTPUT_ITEMS`) are counted
  host-side in `_Execution` (`runtime/host.py`) under its guard, in `_emit`
  (`text()`/`image()`) and `_on_print`. Past a limit the script ends through
  `stop()` (worker killed, so catching the error cannot resume output) with
  a `RuntimeError`, Python's nearest to pi's `RangeError`. Monty hands
  `print()` output over in buffered chunks (about 8 KiB, mid-feed), not one
  call per `print()`, so print output counts by characters only and the item
  limit counts `text()`/`image()` calls; the error text says so.
- **Console items**: Pi's `console.*` output is `print()` here. Because Monty
  hands print output over in chunks, a run of consecutive prints becomes one
  `CodemodeTextItem(text, console=True)`, flushed before the next
  `text()`/`image()` item (`_flush_prints_locked`) and at the end.
  `_format_output` (`extensions/codemode/execute.py`) splits the item back
  into its lines in the `<console_output>` block, so the block still has one
  line per call. A Pi change to how console items are recorded lands in the
  flush; one to how they are laid out lands in `_format_output`.
- **Tests**: Pi's script cases translate to Python scripts and Python error
  strings. A JS-only case is dropped or re-specified, and the test module's
  docstring says which.

### `update-active-tools` (`coding-agent/src/extensions/tool-search/tool.ts`, `extensions/mcp/index.ts`)

Pi changes the active tools relative to the current ones in two calls,
`getActiveTools()` then `setActiveTools()`, which nothing interleaves on its
single thread. Here a parallel tool, a handler or a late tool registration
can write in between, and the second write undoes it. PiDrei does it in one
call, `update_active_tools(update)`, which runs `update(active)` under the
session's loadout guard and sets what it returns (`None` sets nothing).

- Whatever Pi computes between the read and the write to decide the new list
  (here: the candidates, the ranking, the new list) goes inside `update`,
  which must stay synchronous and quick: no I/O, no awaiting.
- What Pi does after the write (formatting the result) stays outside, fed by
  what `update` recorded.
- `ToolSearchToolOptions.tools` takes `get_all_tools` and
  `update_active_tools`, not Pi's `getAllTools`/`getActiveTools`/
  `setActiveTools`. A new upstream read-then-set of the active tools, in any
  extension, gets the same treatment.
- The MCP extension's three (`ensureDiscoveryActive`, `syncResourceTools`,
  `setExposure`) compute what they need from the extension's state before the
  call; the update itself only filters or extends `active`, and records what
  `ensureDiscoveryActive`'s warning reads afterwards. Whether `codemode` or
  `tool_search` can reach MCP tools (a tool of that name that declares
  `reaches_tools`) is read from `get_all_tools()` before the call too. The last two follow a
  registration, so their update rides on that `register_tools` call as
  `update_active` (see `mcp-extension`).

### `mcp-client` (`mcp/src/transports/*.ts`, `client.ts`, `oauth/provider.ts`, `oauth/callback.ts`, `oauth/flow.ts`, `oauth/auth-provider.ts`, `oauth/client-settings.ts`, `oauth/sign-in.ts`, `oauth/loopback.ts`, `ai/src/auth/oauth/callback-server.ts`)

Pi's MCP client leans on its single thread: listeners run inline, a `send()`
is ordered by the call, and an `AbortController` stops a request at any
point. PiDrei keeps the protocol and its observable ordering, and builds the
runtime layer from TonIO, httpunk and punkreq.

- **Delivery**: each transport has one consumer over an unbounded channel;
  message, error and close listeners are awaited one at a time in arrival
  order. Close is closing the channel: the consumer drains what is queued,
  then runs the close listeners once; a message after the close is dropped.
  A listener change upstream lands in `TransportEvents`, not per transport.
- **`send()` returns a `SendResult`** (awaitable). On the transports with
  one outgoing stream (stdio, in-memory) it takes the message's place in
  that stream when called, as pi's synchronous prefix does. Over HTTP every
  message is its own exchange and nothing orders two of them, in pi either:
  a cancellation can reach the server before the request it cancels.
  A pi `await transport.send(...)` stays an await of the result.
- **Stdio**: the framing is `transports/lines.py`'s `JsonRpcLineReader`,
  each half driven by one reader coroutine (`read_stderr` awaits the async
  `on_stderr`); the reaper calls `end()` once both pipes reached EOF. The
  close ladder runs for any server not yet closed, one already reaped
  included, and its group stays tracked until the pipes close. Once they
  have, the reaper sends the group SIGTERM whether or not `close()` ran
  (1.9.0), so a wrapper's server or a helper with pipes of its own does not
  outlive a server that exited on its own. At the close's deadline (the
  stdin grace plus the close timeout, after the SIGKILL) the transport gives
  the pipes up, where pi destroys them (1.9.1): it marks them given up
  under its lock, then closes the stdout and stderr streams from the timer
  callback. A reader parked in `receive_some()` on a closed stream raises
  `OSError`, and one that starts its next read after the close raises
  `RuntimeError`; either ends it and is not reported to the error listeners
  once the pipes were given up. The readers are never cancelled: a stream
  read is not cancellation safe.
- **No exit hook**: pi kills the groups of servers still running from a
  `process` `exit` hook installed by the transport. Nothing in PiDrei
  registers an interpreter exit hook (`AGENTS.md`): the transport only
  tracks the live groups, `kill_live_process_groups()` signals them, and
  the application calls it on the exits that leave without closing its
  transports: `hard_exit()` in `pidrei/utils/fd_io.py`, and `main()` when a
  failure escaped a mode (`pidrei/main.py`). Upstream hunks to
  `installExitHook`/`killLiveServers` land in that function; pi's host-exit
  test is not mirrored, and its Windows half (`taskkill`) is not ported.
- **The client**: its state (transport, pending requests, incoming request
  tokens) is under one thread lock, and what readers see (`connection_state`,
  the session) is one published view. A pending request is settled exactly
  once, by whichever comes first: response, timeout (a `Timeout` with a
  generation check), its cancel token, a failed send, or the close. A caller
  that stops waiting removes its entry synchronously in a `finally`. Incoming
  requests run detached; their cancel token is registered before the next
  message is handled.
- **The HTTP transport's close ends what is in flight**, where pi's aborts
  the one `AbortSignal` it hands every fetch. Every request runs under
  `run_cancellable` with a token the close fires: one still waiting for its
  response head is unwound there (its connection is discarded), and one that
  starts after the close is not sent. A response being read is stopped by
  closing it. `close()` marks the transport closed, fires the token, wakes
  reconnect waits, spawns the session `DELETE` (1 s request timeout) and the
  closing of the responses it holds, joins both, then emits close. Every
  request is also bounded by `MCP_TIMEOUT` (connect 10 s, read 300 s, no
  pool or total limit, undici's defaults), and by a whole-request
  `timeout_ms` where pi uses `AbortSignal.timeout`. Only the close cancels
  an exchange waiting for its head: a request the client gives up on
  (request tokens, timeouts) keeps its own, as in pi (on the stateless
  revision its response is closed, see below), and the auth provider's work
  is not under the token (a token refresh must not be torn).
- **The dispatch gate**: Pi hands each request's send a signal aborted once
  the request settles, and the HTTP transport checks it before every
  dispatch, the retry after an authorization refresh included. Here it is
  `send(message, *, cancel=None, headers=None)`: the client fires the pending request's
  `send_cancel` when it removes the entry (`_remove_pending_locked`), and the
  HTTP transport checks it after `_headers()` and before opening the
  exchange, raising `McpAbortError`. It never aborts an exchange already
  sent or the shared refresh; stdio and in-memory ignore it. An upstream
  signal that gates a dispatch ports this way (`cancel-token`); one that
  would tear an exchange the client gave up on does not.
- **The stateless revision (MCP 2026-07-28)**: the client knows it speaks
  it before the first stateless request is built: `_stateless` is written
  under the client lock before `server/discover` goes out and read in the
  hold that builds each request, and the request `_meta` is built once in
  `__init__`. The HTTP transport's protocol version, session id and
  stateless flag are under its lock, so a session carried by a late response
  cannot come back after the switch. `_tool_headers` (the `Mcp-Param-*`
  bindings) is one dict rebound whole by each tool listing. A subscription
  (`listen()`) is registered under the client lock in the hold that adds its
  pending entry and queues its send (pi's synchronous `onId`), so its
  acknowledgement or end always finds it, and it is dropped when that
  request settles. Its request runs on a detached coroutine, as pi does not
  await it; the acknowledgement and the end are an Event with a
  `tonio.Result` each. `listen()` closes the subscription when its caller is
  cancelled while waiting for the acknowledgement (nobody else could).
- **Cancelling a stateless HTTP request closes its response, and nothing
  else** (ruled for 1.8.0). Pi hands the request's signal to the fetch.
  Here no network wait is cancelled: `_open` stays under the close's token
  alone, and the request's token is never given to `run_cancellable`. Once
  the response is held (`_responses`), a callback on the token takes it out
  under the transport lock and spawns its close. It is registered after the
  response is held and with no lock held, so a token that fired while the
  head was on its way closes the response at registration. Whoever takes a
  response out of `_responses` closes it: its reader, the close, or the
  token. The token also fires when the request is answered, so the reader
  marks the response answered (`_answered`, same lock) before it delivers
  the answer: the token then leaves it alone and the close still reaches
  it. A read that ends on a fired token returns without reporting or
  resuming; a stateless stream is never resumed; an answer whose response
  the token took first is not delivered; `notifications/cancelled` is not
  sent. Lock order: client lock, then transport lock; the transport never
  calls the client under its lock. **Departs from pi**: nothing is torn
  before the head, so a server that sends its head only with the result (a
  plain JSON answer) runs a cancelled call to the end.
- **OAuth**: `McpOAuthProvider.state()` reads and, when none is stored,
  writes in one locked step. `OAuthCallbackServer.close()` is synchronous:
  it settles the waiters and closes the server and its connections
  (httpunk's `close()` and `close_all_connections()`), as the provider flows'
  callback server does; no graceful shutdown. Both settle their waiters from
  the page's `after_sent` (`pidrei_http/callback_server.py`), never before
  the page is written: the waiter wakes on another thread and its `close()`
  drops the connection. In the provider flows' server
  (`pidrei_ai/auth/oauth/callback_server.py`) the handler records the
  outcome under `_lock` where pi calls `finish`, and `after_sent` publishes
  it; once an outcome is recorded, the deadline, the cancel token and
  `close()` change nothing.
- **OAuth flow cancellation**: Pi hands its flow's `signal` to every request.
  Here `OAuthFlowOptions.cancel` is a `CancelToken`, and `_cancellable` wraps
  the flow's fetch so that each request runs under `run_cancellable`. Only
  the requests are torn: the provider's saves between them always complete.
  A cancelled refresh re-raises instead of falling back to a new
  authorization. A new Pi `signal` parameter on a flow step is covered by
  the wrapped fetch, not threaded separately.
- **OAuth refresh** (`oauth/auth_provider.py`): one detached refresh per
  provider, joined through an Event; `on_unauthorized` starts it at the
  call, as pi's runs up to its first await there; `settings` is async; each
  request is capped by the fetch's `timeout_ms` (`timed_fetch`). The
  cross-process lock is the application's `with_refresh_lock`.
- **Sign-in** (`oauth/sign_in.py`, `oauth/loopback.py`): pi's `signal` is
  `McpSignInOptions.cancel`. `untilAborted` is the locked refresh run
  detached, settling an Event, and the sign-in waiting on
  `Waiter.any(done, cancel.event)`. `wait_for_loopback_sign_in` is a plain
  function: its synchronous prefix registers the callback wait, so the
  caller calls it before showing the authorization URL and awaits it after;
  the pasted-URL racer starts when it is awaited. `McpSignInRedirect` is a
  camelCase TypedDict (plain data an application persists).
- **Closing the HTTP transport** sends its session `DELETE` with the token
  of the last request (`_last_token`) and never calls the auth provider, so
  a close never refreshes over the network.
- **Tests**: loopback servers are httpunk's (`tests/mcp_helpers.py`) with a
  shared client that keeps no idle connection, so teardown never waits on a
  pooled connection; fixtures are Python scripts.

### `mcp-extension` (`coding-agent/src/extensions/mcp/*.ts`)

Pi's extension keeps its servers, tool-name assignments and connection state
as fields that its handlers, connection callbacks and `/mcp` mutate between
awaits. Here those run on parallel coroutines.

- **Extension state** (server list, tool owners and definitions, sign-in
  snapshots, flags) is behind one thread lock, held for synchronous stretches
  only; the server list is a tuple rebound whole and readers pin it. Lock
  order: this lock, then the session's loadout guard; `update_active_tools`
  callbacks and the manager's menu builders never take it.
- **Tool registration**: pi's loops of `registerTool()` (a server's tools, the
  ones it dropped re-registered as hidden, the resource tools, then any
  `setActiveTools()` after them) run on one thread, so nothing sees part of
  them. Here each server update is one `pi.register_tools(definitions,
  update_active=...)` call (`_publish_tools_locked`), which the session applies
  in one hold of its loadout guard. An upstream hunk that registers tools in
  that flow adds its definitions to the batch; one that changes the active
  tools after a registration goes in `update_active`.
- **A server's `ready`** is an Event set when the connection started for it
  connected or failed. Background connects run detached (pi's `void`); the
  first-prompt wait bounds each `ready` by one deadline; a tool call's wait
  is `Waiter.any(ready, ctx.signal.event)`.
- **Pending namespaces** (1.10.0, recipe `pending-namespace-result`): the
  attempt's `ready` Event is the one declared, with a `tonio.Result` beside
  it. Whoever sets `ready` stores `_pending_failure(server)` first (the
  failed connection's first error line, the sign-in hint, or `None`), in a
  synchronous `finally`. Pi's `declarePendingReconnect` call sites without
  an Event of their own (the sign-in picked up at turn start, `/mcp login`)
  get an Event and a Result around their `reconnect()`. No extension lock
  is held at a `register_pending_namespace` call. The `mcp_servers` section
  tells what the `codemode` section listed from that section's lines, the
  connecting form (`- <namespace> (<PENDING_NOTE>)`) included.
- **A connection** publishes one frozen snapshot (state, error, tools,
  resources, instructions) under its lock; a reader of more than one field
  takes it once (`view`). Pi's shared `opening` promise is a detached open
  that callers join through an Event; `close()` also closes the client still
  connecting, wakes a retry delay, and waits for that connect to end. The client of an expired session, which pi detaches and never
  closes, is kept and closed by `close()`. `on_change` is
  async and awaited where the state changes; the extension re-checks the
  state before recording the stored-token snapshot.
- **MCP 2026-07-28 in a connection** (1.8.0): the restart-once of a stdio
  server that rejected `initialize` is locals of `_open`, applied only when
  `"protocol" not in config` (pi tells an absent `protocol` from `"auto"`).
  `_watch_tool_changes` runs detached (pi's `void`) with locals only. Pi
  hands `listen()` and the backoff the connection's shutdown signal; here
  `close()` closes the client, which ends the subscription (every client
  that stops being the connection's is closed, an expired one with the
  connection), and the backoff is a bounded `_closed_event.wait`. Time is
  `clock.monotonic`. Everything that can raise is inside its `try`, so the
  watch cannot die with an unretrieved exception.
- **Which servers `mcp_servers` leaves to the `codemode` section** (1.9.0):
  Pi's handler reads `pi.getAllTools()` again, right after the codemode
  handler built its section from its own read; nothing can register a tool
  between the two there. Here a connection registers its tools from another
  coroutine, so `_on_before_agent_start` reads the answer from the section
  the codemode handler wrote, one published string: a server is listed when
  the section has its `- <namespace>` line. No second read of the tool
  list, no lock.
- **A `direct` tool whose parameter names providers reject** (1.9.0,
  `is_mcp_input_schema_declarable`, a `fullmatch` since Python's `$` also
  matches before a final newline): it is registered with exposure
  `codemode` in the server's one `register_tools` batch;
  `_ensure_discovery_active` computes "a connected server has a demoted
  tool" from one connection view per server before `update_active_tools`,
  and `_on_before_agent_start` calls it after the wait.
- **OAuth**: the refresh and the sign-in are pidrei-mcp's (`mcp-client`).
  `oauth.py` keeps the credential store, whose refresh lock is
  `FileLock(stale=20, renew=True)` (proper-lockfile's renewal) and maps
  `LockedError` to `McpRefreshLockBusyError`; the prompt; `_render_page`;
  and PiDrei's client identity (`APP_NAME`, `PI_CLIENT_METADATA_DOCUMENTS`,
  `_pi_settings` turning `auto` into `dcr`), handed to pidrei-mcp by thin
  `create_mcp_auth_provider` / `sign_in_mcp_server` wrappers.
- **I/O**: config loading and editing, the credential store's `tokens()`/
  `remove()`, settings that resolve `!command`/`${VAR}`, transport factories
  and the log are async. Every `mcp.json` edit runs under a `FileLock` on the
  file (pi's synchronous edit cannot interleave in-process; an awaited one
  can).
- **Attempts and background actions**:
  - Each connection attempt is a fresh `object()` stored in `server.attempt`
    and compared by identity (Pi's `Symbol()`). A connection or a manager
    action whose attempt is no longer current does not publish.
  - Disabling a server stores a `closing` Event (`_close_detached`) that a
    re-enable waits for before it starts its attempt.
  - `_run_in_background` judges "replaced" against the attempt its own
    operation set, which reaches it through the `on_attempt` callback, under
    the lock that sets it. It does not judge against whatever
    `server.attempt` holds when the operation first suspends: a config save
    is awaited before the attempt is set.
  - Pi's per-session `AbortController` is a `CancelToken` (`self._session`),
    replaced at session start. Sign-ins combine it with their own token.
  - Work the session tracks (manager actions, sign-ins) registers an Event
    through `_track`/`_untrack`.
  - Shutdown cancels the token outside the extension lock, because
    cancelling runs the sign-ins' callbacks synchronously. It then joins the
    tracked Events together with the closing connections.
- **The manager** (`ui.py`) changes its view only through `tui.apply`; key
  handlers settle an Event the manage coroutine awaits.
- **The CLI** reads a pasted redirect URL with `question_terminal`
  (`utils/terminal_question.py`, shared with `pidrei auth login`), cancelled
  by the sign-in or `--timeout`; end of input gives no URL, as in pi.
- **Imports are eager**: `runtime.lazy.ts`/`cli.lazy.ts` are dropped, and the
  "MCP failed to load" reports they fed are not ported.
- **Script API names in text** (`searchTools()`, `describeNamespace()`)
  follow recipe `codemode-python`. The extension only asks a tool's
  `reaches_tools` and matches its words against server names
  (`_reaches_server`); since Pi 1.10.0 codemode's returns `[]` (its scripts
  wait through pending namespaces instead).
- **Client ID Metadata Documents stay pi's**: `CLIENT_METADATA_BASE_URL` in
  `oauth.py` (the `base_url` of `PI_CLIENT_METADATA_DOCUMENTS`) is
  `https://pi.dev/oauth`, the one place where PiDrei presents
  itself as pi (ruled for 1.0.2: PiDrei has no document of its own). A
  rename pass must not change it, nor the document paths derived from it;
  dynamic registration keeps `APP_NAME`.
- **Tests**: waits are Events (a wrapped `ExtensionAPI.register_tool`, a fake
  server released by the test at the event under test), never polling; the
  harness binds once with the UI context the case needs.

### `image-conversion` (`tui/src/components/image.ts`, `coding-agent/src/utils/image-convert.ts`)

Kitty-protocol terminals accept PNG only. Pi's `Image.render()` converts
other formats synchronously through a module-level transcoder
(`setImageTranscoder`, a 32-entry module cache), which coding-agent registers
once photon loads (`ensurePngTranscoder`). Rendering is synchronous and under
the UI lock here, and Pillow runs on the blocking pool, so the conversion is
async and `Image` owns it through its TUI.

- **`Image(tui, base64_data, mime_type, theme, options, dimensions)`**: the
  TUI comes first, as in `Editor(tui, ...)`. It reads `tui.image_conversions`
  (`ImageConversions` in `pidrei_tui/tui.py`: the converter and a 32-entry
  cache keyed by source data, with a pending marker), under the state lock.
- Without its PNG, `render()` shows the text fallback and, once, starts a
  detached coroutine: it awaits the converter, stores the PNG (or None for a
  failure) through `tui.apply`, and requests a frame. A raising converter goes
  to `tui.report_error`. An image without its PNG looks it up in the cache on
  each render, so an owner that rebuilds its images converts once.
- **The TUI**: `set_image_converter(convert)` (clears the cache, like pi's
  `setImageTranscoder`), set by interactive mode at construction;
  `set_image_conversions(...)` hands converter and cache to the next renderer
  on a mode switch; `ExtensionTui.image_conversions` forwards the read.
- **The converter** is `convert_image_to_png_base64` in
  `utils/image_process.py` (Pillow, EXIF orientation applied); pi's
  `loadPngTranscoder`/`ensurePngTranscoder` and their `onRegistered`
  re-render have no counterpart.
- **Upstream diffs**: changes to *what* `Image` draws (sizing, fallback text,
  the PNG's dimensions) port into `render()`; changes to *when or how* pi
  transcodes land in `_kitty_png`/`_convert` and `ImageConversions`. Callers
  that build an `Image` pass a TUI (`ToolExecutionComponent` its `ui`,
  extensions their factory's `tui`).
- **Divergence to keep**: the fallback shows for the frames until the
  conversion ends, where pi draws the PNG in the same frame.
- **Tests**: pi's transcoder cases run with an async converter on a fake TUI;
  each waits for the conversion's render request (an Event), never on time.

### `scrollbar-cell-shortcuts` (`tui/src/layout.ts`)

Pi's `replaceScrollbarCell` finds the bar's cell by walking the row from
column 0, four times (one cell range, three slices). That is cheap with a
native grapheme segmenter and cost a full core while scrolling here. PiDrei
keeps the walk and puts two shortcuts in front of it, both giving its exact
output:

- **A row narrower than the bar's column** keeps all its text: the row,
  padding, then the bar.
- **A row filling the screen, with the bar in the last column**, has the bar
  on its last grapheme. `measure_line_end` (`pidrei_tui/utils.py`) finds it
  from the end of the string: where the walk's `before` slice ends, and the
  escape sequences before it (for the background under the bar). It returns
  no grapheme, so the walk runs, when the row has no text, starts with its
  last grapheme, or a zero-width grapheme ends it or comes right before its
  last one.

Widths are counted run by run, as the column walkers do, which can differ
from `visible_width` when an escape sequence sits inside a grapheme cluster.
Since Pi 1.6.0 the walkers split runs of standalone characters per character
in front of the segmenter (`_graphemes_of`), with unchanged output.

- **Upstream diffs**: a change to `replaceScrollbarCell`'s output (padding,
  style, background, the cell range) lands in the walk *and* in both
  shortcuts. A change to how the walk slices lands in the walk only, then
  check the shortcuts still match it.
- **Tests**: every shortcut branch fails an existing or added `test_layout.py`
  case when broken. After a change, compare the shortcuts with the walk on
  real and fuzzed rows, byte for byte.

### `markdown-it-lexer` (`tui/src/components/markdown.ts`)

Pi's Markdown component consumes marked's token tree. PiDrei has no marked:
`pidrei_tui/components/_marked.py` runs markdown-it-py and converts its flat
token stream into marked-shaped tokens, and `markdown.py` is the 1:1 renderer
over them. The deltas against marked are listed in `_marked.py`'s docstring.
An upstream change to how marked is configured, extended or called lands in
`_marked.py`, re-expressed on markdown-it; a change to the renderer ports
side by side.

- **Line endings** are normalized (`\r\n` and a lone `\r` to `\n`) before
  the text is split into lines, as marked's `lex()` does: markdown-it's
  token maps count the lines of its own normalized text, and `raw` and the
  `space` tokens are read from those lines.
- **Lexing a streaming text** (Pi 1.9.1, `lexReusingInline`): marked's two
  passes are markdown-it's core rules, `normalize` and `block`, then
  `inline` and `linkify`, with PiDrei's conversion after them.
  `lex_reusing_inline(text, previous)` runs the block stage on the whole
  text, cuts the result into top-level blocks, and runs the inline stage and
  the conversion only for a block whose source (its lines) is not among the
  blocks of the previous lex. As in pi, the last block is never reused or
  recorded, nor any block of a text with reference-link definitions
  (`env["references"]`). Pi's third condition (marked's inline state around
  an unclosed `<a>` or `<pre>`) has no counterpart: markdown-it parses each
  block's inline text on its own. The `space` tokens are decided at every
  lex.
- **Who keeps the blocks**: pi holds the last lex's blocks in a `WeakRef`
  on every component, which CPython would free at once. Here they are an
  ordinary attribute, kept only while the text streams:
  `Markdown.set_streaming(bool)`, which pi does not have and which is off by
  default. A component that is not streaming lexes through the plain `lex()`
  and keeps nothing; turning streaming off drops what is kept. The assistant
  message component passes its `_is_streaming` at every update. Pi's
  whole-token cache (`cachedTokens`) is not ported, for the same reason.
- **Not ported**: the LaTeX block extension's `start()` scanning only up to
  the next blank line (1.9.1). It bounds a cost marked has; `_latex_block_rule`
  checks the first characters of the line before copying anything.
- **Tests**: `lex()` and `lex_reusing_inline()` must give the same render on
  every text. Pi's "renders every streamed prefix as a fresh render does"
  mirror compares them on each prefix (the streamed component goes through
  one, the fresh one through the other). After a change to either, also
  stream real documents in random chunks and compare with fresh renders.

### `schema-on-jsonschema` (`schema/src/explain.ts`, `coerce.ts`, `validator.ts`, `types.ts`, `checks.ts`, `ai/src/utils/validation.ts`)

Pi 1.5.0 validates tool arguments with pi-schema, its own JSON Schema
compiler, and pi-schema owns the text the model sees when arguments are
rejected, and how plain JSON Schema arguments are coerced. PiDrei ports
those model-visible rules into `pidrei_ai/utils/schema/` and keeps
`jsonschema` as the engine underneath. The package itself is not ported.

- **Ported 1:1**:
  - `explain.ts` → `explain.py`: the walk in pi's keyword order, union
    blame (the tag, then the branch declaring most of the value's keys, then
    the deepest first error), `listValues` truncation, and the
    `{path: "", keyword: "schema", message: "invalid"}` fallback.
  - `coerce.ts` → `coerce.py`: the three passes, copy-on-write, the
    re-entry stack and memo.
  - `validator.ts` → `validator.py` (`compile`, `Validator`,
    `CoercingValidator`) and `types.ts` → `types.py`.
  - The helper half of `checks.ts` → `checks.py`: the type checks by name,
    the enum/const/contains/unique checks, `isMultiple`, `isObject`, and
    JSON equality as pi's (`1` ≠ `true`, key order ignored). `typeName` and
    `listValues` live in `explain.py`, as in pi. `codePoints` has no port:
    a `str`'s length is its code points.
  - JavaScript's `String(number)`, `JSON.stringify` and `===` are in
    `checks.py` (`number_string`, `json_stringify`, `same_value`): messages
    say `expected >= 1`, never `1.0`.
- **The engine is `jsonschema`** (`engine.py`): the boolean check of a
  subschema is the root validator's `descend()` with that node's scope (its
  `referencing` resolver), so references resolve as in the root; the walk
  and the coercion resolve `$ref` with the scope's `lookup`. The registry is
  empty: nothing is retrieved over the network. Keywords pi's compiler
  answers differently are overridden there, each covered by a probe: a type
  name the draft does not define matches nothing; a dangling `$ref` fails
  the value at its place (`unresolved reference <ref>` in the walk);
  `multipleOf` is exact for decimals; draft 7's array `items`,
  `additionalItems` and `dependencies` apply; a number-valued keyword whose
  value is not a number is ignored; unions stop at the answer, and
  assertions run before applicators (both only change the cost: without
  them a recursive union is exponential). Formats are `FORMAT_CHECKER`
  (`formats.py`) with the `format-nongpl` extra's packages listed one by
  one, without `rfc3987-syntax`: `jsonschema` imports it whenever it is
  installed, and its grammars cost ~0.65 s at every launch. PiDrei checks
  `iri` and `iri-reference` itself (RFC 3987's IRI-to-URI mapping over
  `rfc3986-validator`), and `url` and `json-pointer-uri-fragment`.
- **Built at `compile()`**: the explainer and the coercer are built with the
  validator (pi builds them lazily), so a validator shared by parallel tool
  calls is one published value. Per-call state (the `$ref` memo, the
  re-entry stack) lives in a walk object per call. `compile()` deep-copies
  the schema, as pi's compiled checks capture it.
- **`validation.py`** is pi's `validation.ts`: one compiled validator per
  schema through the identity/JSON-key cache under its lock,
  `parse(deepcopy(arguments))`, and errors formatted as
  `  - <dotted path>: <message>`.
- **Not ported**: `compiler.ts`, the closure compilers in `checks.ts`,
  `resolver.ts`, `annotations.ts`, `shared.ts`, `formats/`, `builders.ts`,
  `typebox-static.ts`, the benches and the conformance suite with its
  fixtures (they test the compiler). PiDrei's schemas stay plain dicts
  (pi's builders are typing sugar), and the coding agent's own config
  validators keep `jsonschema`'s messages, as pi keeps TypeBox there.
- **Engine differences, documented in `engine.py`**: `pattern` runs on
  Python `re`, not ECMAScript (`\p{L}` is an error there); format
  strictness follows the Python checkers, not TypeBox's regexes.
- **TypeBox's JavaScript types** (pi 1.5.1, `af79b0c3`):
  - `bigint` is a Python `int` (`checks.is_big_int`, `TYPE_CHECKS["bigint"]`):
    TypeBox's TryBigInt converts to an `int` (`coerce._try_big_int`), the
    number keywords apply as to any number, and two `int`s are compared
    exactly in `is_multiple`. What cannot be kept is pi's distinction between
    the number `5` and `5n`: an `int` passes `bigint`, `integer` and
    `number`, an error calls it `integer`, and an `int` literal (`const`,
    `enum`) converts as a number, since JSON has no bigint literal. Mirrors
    write pi's bigint values as `int`s (pi's probe replacer writes `"12n"`,
    the mirror `12`); a pi case that relies on the distinction is
    re-specified with a float or not mirrored, and the docstring says which.
  - `undefined` stays rejected: pi checks and converts to a key present and
    set to undefined, which a Python dict cannot hold (absence is the only
    undefined). `Type.Undefined` matches no value, TryUndefined has no
    branch, and pi's present-but-undefined required property has no
    counterpart. Mirrors keep PiDrei's outcome (the probes' `REJECT`) and
    say so in the docstring.
- **Upstream diffs**: commits to the not-ported files are nothing to port. A
  hunk in the ported files lands 1:1; one that changes how pi's compiler
  answers a check lands on the `jsonschema` call that answers it here.
- **Tests**: `coerce.test.ts`, `coerce-typebox.test.ts`,
  `validation.test.ts`, `validation-probes.test.ts` and `validator.test.ts`
  (all but its JavaScript-only, `bytes`, `schemas` and `draft` cases).
  `shared.test.ts` tests `shared.ts`'s garbage collection: not mirrored.

### `tool-search-unigrams` (`codemode/src/ranking.ts`; before 1.9.0 `coding-agent/src/extensions/tool-search/tool.ts`)

Pi 1.5.0 tokenises tool-search text with `Intl.Segmenter`, which gives
dictionary words for Chinese, Japanese and Thai. Python has no word
segmenter in the stdlib, and PiDrei takes no dependency for one. The
tokenizer is hand-rolled, and since 1.9.0 lives with the ranker in
`pidrei_codemode/ranking.py`, as Pi's moved to `codemode/src/ranking.ts`:

- Text is NFC-normalised (`unicodedata.normalize`). Code points whose
  `unicodedata.category` starts with `L`, `M` or `N` are kept; the rest
  become spaces.
- ASCII text (`str.isascii()`) keeps the regex split, as pi has the same
  fast path.
- Otherwise, a run of kept characters splits into words at spaces. Inside a
  run, each Han, Hiragana, Katakana, Thai, Lao, Khmer, Myanmar and Tibetan
  character is its own token, with its following combining marks
  (`M*`) attached. Other scripts stay as runs (they write word spaces).
- As in pi, camelCase splitting runs on the whole text before the split (its
  boundaries are ASCII, so `cafeFoó` gives `cafe`, `foó`), stop words drop
  from every word, and stemming applies to ASCII words only.
- **Deviation to keep**: unigrams where pi gives dictionary words. Queries
  and documents tokenise alike, so non-ASCII queries find their tools.
- **Upstream diffs**: changes to ranking, weighting and the ASCII path port
  1:1. A change to pi's segmentation lands in the hand-rolled split.
- **Tests**: the zh/ja/th cases of pi's `segments Unicode words` take
  unigram expectations; every other case is unchanged.

### `no-extension-changelog` (`core/package-manager.ts`, `source-info.ts`, `pi-manifest.ts`, `settings-manager.ts`, `settings-schema.ts`, `modes/interactive/interactive-mode.ts`, `test/package-manager.test.ts`, `docs/packages.md`)

Pi 1.5.0 (`b4b72a35`) shows the changelogs of updated extension packages at
startup. PiDrei does not port the feature. There is no `changelogPath`
manifest key, no `extensionChangelogVersions` setting, and no "Extension
Updates" block; the `collapseChangelog` setting keeps its current meaning.

- **Upstream diffs**: hunks that add, read or render extension changelogs
  are skipped, with their test cases and the "Show a changelog" section of
  `docs/packages.md`. The rest of these files ports normally.
  `interactive-mode-extension-changelog.test.ts` is `DROPPED`.
- A new upstream consumer of extension changelogs is skipped the same way.

### `group-only-kill` (`coding-agent/src/utils/shell.ts`)

Pi's `killProcessTree(pid)` signals the process group and, when that fails,
the bare pid. Since Pi 1.5.1 it is also called after the shell has exited
(a timeout or an abort while background processes still hold the shell's
pipes). PiDrei's `kill_process_tree` (`utils/shell.py`) signals the group
only:

- Every caller passes a shell started with `start_new_session`, so the pid
  leads its own group. While the shell is alive the group kill reaches it;
  the group kill fails only when no member is left, and then the pid is
  free and may already belong to another process.
- The bash tool keeps the shell's pid tracked for the exit handlers until
  its stdio has settled, as Pi does; the handlers' kill is the same
  group-only kill, so a pid tracked past the shell's exit is safe.
- **Upstream diffs**: hunks to the macOS stop-before-kill or to who calls
  the function port 1:1. A hunk to the single-process fallback is dropped,
  with its test cases (`test_shell_kill_process_tree.py` asserts that the
  bare pid is never signalled).

### `edit-diff-difflib` (`coding-agent/src/core/tools/edit-diff.ts`)

Pi diffs with jsdiff: `diffLines` feeds the display diff
(`formatDisplayDiff`), `createTwoFilesPatch`/`structuredPatch`/`formatPatch`
build the unified patch, and `generateEditDiff` diffs only a window around
each replacement, shifting each window's `structuredPatch` hunks to file
line numbers. PiDrei has no jsdiff; `core/tools/edit_diff.py` builds both on
stdlib `difflib`:

- `diff_lines` is jsdiff's `diffLines`: `SequenceMatcher(autojunk=False)`
  over newline-terminated line tokens, a replace emitted as the removed run
  before the added run.
- The unified patch is `_unified_patch_hunks`: the same matcher's
  `get_grouped_opcodes(context)` (`difflib.unified_diff`'s grouping and
  range format), numbered from a 0-based line offset of each side. Offset 0
  is `generate_unified_patch`; a window passes its first old and new lines,
  which is pi's hunk shift. A last line without a line feed is its own token
  (it differs from the same text with one) and is followed by
  `\ No newline at end of file`, as jsdiff writes it.
- The window computation (`_get_diff_windows`, the margin, the merging of
  overlapping windows) and `_format_display_diff` port line by line.
- **Upstream diffs**: hunks to the windows, the display formatter, the
  line-ending splice (`apply_replacements_to_original`) and matching port
  1:1. A change to how pi calls jsdiff (options, hunk shifting, patch
  headers) becomes a change to `diff_lines`, `_unified_patch_hunks` or
  `_format_patch`. Pi's mirrored tests apply unchanged, with a hand-rolled
  patch applier in place of jsdiff's `applyPatch`.
- **Known difference**: where several minimal diffs exist (runs of repeated
  lines), `SequenceMatcher` can align them differently from jsdiff. Both
  describe the same edit, and the patch applies.

### `catalog-pi-version` (`coding-agent/src/core/remote-catalog-provider.ts`)

pi.dev serves each client the newest model catalog published for a minimum
Pi version at or below the client's, and reads that version from a
`pi/<version>` User-Agent. PiDrei sends `pidrei/<version> (...)`, so without
help it would always get the newest catalog, including ones whose entries
rely on code newer than the Pi it ports (ruled for 1.6.0). `_request_catalog`
(`core/remote_catalog.py`) therefore adds `pi-version=<UPSTREAM_VERSION>`
to the query, the protocol's explicit selector, which takes precedence over
the User-Agent.

- This is a deliberate difference from Pi's client, which does not send the
  parameter. It must survive later syncs: a hunk that rewrites
  `requestCatalog`'s URL or query keeps it, and
  `test_remote_catalog_provider.py` asserts it.

### `command-result-cache` (`coding-agent/src/core/resolve-config-value.ts`)

Pi runs `!command` config values with `spawnSync`, so a run and any change
to its result cache never overlap. In PiDrei (`core/resolve_config_value.py`)
the results live in a module dict under a thread lock
(`_command_result_cache_lock`), and runs are serialised by a TonIO lock,
`_command_execution_lock`, which a run holds until it has stored its result.
Forgetting an entry (`clear_config_value_cache_entry`, Pi 1.6.1) waits on
that same lock, so it is ordered after a run in flight, which would otherwise
store its result after the forget. A Pi hunk to the cache ports inside that
structure.

### `temp-file-writer` (`coding-agent/src/utils/output-files.ts`, `core/bash-executor.ts`)

Pi's `OutputFileStream` (a Node write stream with error handling) is
`TempFileWriter` (`utils/temp_file_writer.py`): `write()` is a send on an
unbounded channel, and one detached writer coroutine creates, writes, closes
and (on failure) removes the file on the blocking pool. The outcome is one
immutable value (`SavedOutputFile` or `FailedOutputFile`), rebound once by
that coroutine and read from other threads; writes are ignored once it is
`failed` or `close()` was called; `close()` runs Pi's `end()` when called and
returns an awaitable of the result, never raising. The reason text is
`str(error)` (Python's OS wording where Pi has Node's; mirrored tests match
the errno). In the `!` executor, `on_data` runs on the readers' threads, so
Pi's `acceptingOutput` flag is read and cleared under `data_lock`. Hunks to
the stream's events land in the writer coroutine; hunks to the executor's
ordering keep the flag under that lock.

### `session-list-apply-order` (`coding-agent/src/modes/interactive/components/session-selector.ts`)

Pi's `SessionList.setSessions()` is synchronous, so every call takes effect,
in call order; since 1.6.0 its selection restore across a progressive reload
depends on that (a complete list moves the selection, the partial lists after
it hold it). PiDrei builds the canonical-path map (a `realpath` per session)
on the blocking pool, so several calls can be in flight at once.

- **Registration** is synchronous: `set_sessions` takes the previous call's
  `tonio.Event` and publishes its own, under the UI state lock. Its callers
  already hold that lock, so registration order is call order.
- **The map** is built off the runtime, in parallel across calls.
- **The apply** waits for the previous call's Event once its own map is
  built, runs under the state lock, and sets its own Event in a `finally`
  (synchronous, so a failed or cancelled apply never strands the calls
  behind it), as `with_file_mutation_queue` chains mutations. No call is
  skipped.
- **A follow-up Pi runs after an awaited reload** (leaving rename mode)
  waits for `SessionList.sessions_applied()` first: the reload's last
  `_show_sessions` only puts the final list in line, and until it applies
  the visible list is a partial one.
- **Upstream diffs**: hunks to `setSessions`' body land in the apply's hold;
  a new caller passes what Pi passes and spawns or awaits the returned
  awaitable.
- **Tests**: Pi's cases wait on the selector's state (`StateUpdates.until`)
  and then on `every_list_applied`, except after a rename, where list mode
  already implies it. A pidrei-only case in
  `test_session_selector_path_delete.py` gates two map builds so that a
  complete list's map finishes after a later partial list's.

### `own-app-client` (`coding-agent/src/core/client-identity.ts`, `core/model-runtime.ts`)

Some of Pi's providers sign in with a client the vendor approves per app.
Pi 1.9.0's Google AI Ultra plan is the first: Google approves each app's
OAuth client separately, and Pi's is Pi's alone.

- **The feature ports whole, with PiDrei's own client** (ruled for 1.9.0:
  a missing vendor approval is no reason to leave a feature out, and it is
  not waited for). The client is registered by the maintainer and lives in
  `core/client_identity.py` (`PIDREI_GOOGLE_AI_ULTRA_CLIENT`); the coding
  agent registers the provider with it in `core/model_runtime.py`, as Pi's
  does with its own. As in `pi-ai`, the provider factory takes the client
  and is not in `builtin_providers()`.
- **Pi's client values never appear in PiDrei**: not in code, tests, docs
  or fixtures. Tests use made-up values.
- **User-facing text names PiDrei** (the rename rule): "The Google AI Ultra
  plan is currently unavailable in PiDrei."
- **Upstream diffs**: a change to the flow, the adapter or the provider
  ports normally; a change to Pi's client values is skipped. A new provider
  of this kind needs a client from the maintainer before its unit starts.

### `pending-namespace-result` (`coding-agent/src/core/extensions/loader.ts`, `types.ts`, `extensions/codemode/execute.ts`, `extensions/mcp/index.ts`)

Pi's `pi.registerPendingNamespace(namespace, ready)` takes a promise that
resolves once the namespace's tools are registered or rejects with why they
will not come. Several readers wait on it and read its outcome afterwards.
Ruled for 1.10.0: here it is a `tonio.Event` and a `tonio.Result` that the
provider owns and passes in, `register_pending_namespace(namespace, ready,
failure)`.

- **The provider** stores the failure (`None`, or a `str` reason), then
  sets the Event, in that order.
- **Readers** `await ready.wait(timeout)`; not set means still pending,
  and only once it is set do they read `failure.fetch()`. Pi's `outcomes`
  map filled by promise callbacks has no counterpart.
- **The registry** (`ExtensionRuntime`) is a dict by name under a thread
  lock. A namespace is pending while its Event is not set:
  `get_pending_namespaces()` returns those and drops the others. Declaring
  a name again replaces the entry. Nothing runs on the registry's side:
  Pi's `ready.then(end, end)` removal is the drop on read.
- A new upstream promise that a provider hands to several readers gets the
  same pair; a hunk to how Pi's registry forgets a declaration lands in
  the read.

### `markdown-link-targets` (`coding-agent/src/utils/paths.ts`, `modes/interactive/interactive-mode.ts`)

Since Pi 1.11.0 (`119d5c9e`) a Markdown link is styled and clickable only
when the terminal can open its target; any other link is plain text followed
by its target. The Markdown theme's `resolveLink` maps an href to such a URL,
and Pi's interactive mode passes `resolveLinkUrl`, which checks with
`existsSync` that a linked file exists, inside `render()`. Here `render()`
runs under the UI lock and does no filesystem I/O (ruled for 1.11.0):

- **Ported**: the renderer, `resolveLink` with Pi's default resolver (`http`,
  `https`, `mailto` and `file` URLs pass, anything else resolves to nothing),
  `showLinkUrls`, and the `markdown.showLinkUrls` setting with its
  `/settings` item.
- **Not ported**: `resolveLinkUrl` and its `paths.test.ts` cases.
  `_get_markdown_theme_with_settings` supplies no resolver.
- **Divergence to keep**: a link to a file path always renders as
  `name (path:line)`, where Pi opens an existing file on a click.
- **Upstream diffs**: a hunk to the renderer or to the default resolver ports
  1:1; a hunk to `resolveLinkUrl` or its wiring is skipped. A new resolver
  must answer from memory.

### `mutation-queue-levels` (`coding-agent/src/core/tools/file-mutation-queue.ts`, `edit.ts`, `write.ts`, `tool-definition-wrapper.ts`, `agent/src/agent-loop.ts`)

Pi keys its file mutation queue by real path and orders the calls through one
global registration chain, where each `realpath` waits for the one before.
The chain is in the model's order because the loop starts the tools of a
message one after the other and each runs up to its first `await`. Here a
lookup is pool work and tool bodies run in parallel, so the order is taken at
the call (ruled for 1.11.0):

- **The queue** (`core/tools/file_mutation_queue.py`) has two levels of
  Event-tail lines (`spec/concurrency.md`). The first is keyed by the paths
  as written, made absolute without disk access, and joined synchronously at
  call time. Inside that turn one pool job resolves the real paths, and the
  call joins the second level, keyed by real path, where the mutation runs.
- **It cannot deadlock**: a first-level holder waits only on the second
  level, a second-level holder waits on nothing, and within a level a call
  joins all its keys in one hold of `_guard`. Every call goes through both.
- **The loop** calls each prepared tool's `execute` in source order on its own
  coroutine, then spawns what the calls returned. A raise from the call
  itself becomes the same error result as one from the awaitable.
- **Plain functions**: the `execute` of `edit` and `write`,
  `WrappedDefinitionTool.execute` and the one built by
  `create_tool_definition_from_agent_tool` do their synchronous start and
  return the awaitable. An `async def` anywhere on that path runs nothing at
  the call and loses the order. Calls from a codemode script or
  `ctx.execute_tool()` wait before `execute`: serialized, not ordered.
- **Divergence to keep**: two different names of one file (a symlink) in one
  message never overlap but are not ordered; Pi orders them.
- **Upstream diffs**: a hunk to which paths a mutation is queued on ports 1:1;
  one to the registration chain is weighed against the two levels. The helper
  has Pi's signature: no PiDrei-only key argument.
- **Tests**: `test_tools_file_mutation_queue.py`, with a PiDrei-only case
  through the agent loop and the wrapper, and the source-order case in
  `test_agent_loop.py`.

### `path-lookup-absence` (`coding-agent/src/core/tools/path-utils.ts`)

Since Pi 1.11.0 the file tools try a path as written first, then its other
spellings, and only a place that names nothing leads to the next one.
`core/tools/path_utils.py` ports the spellings, their order and the lookup's
outcomes 1:1. What differs is how a probe answers:

- **Absence is an exception class**: Pi's `isAbsence` (`code === "ENOENT"`)
  is `FileNotFoundError`, for local probes and custom operations alike. Any
  other error, `NotADirectoryError` included, ends the lookup.
- **Probes are async-only** and return `None` for "names nothing", where Pi
  returns `undefined`. Any other value is an answer, `False` too (grep's
  `is_directory`), so test `is not None`, never truthiness.
- **Every local probe is pool work**: `local_entry` dispatches `lstat`;
  `resolve_read_path_blocking` serves callers already on the pool.
- **Error texts are Python's**, with the errno name where Pi prints the code
  (`Error code: ENOENT`). Mirrors match the errno or PiDrei's text.
- **Upstream diffs**: a hunk to the spellings, the order or a tool's use of
  the lookup ports 1:1; a new check of an error code becomes an exception
  class.

### `builtin-chat-apis` (`coding-agent/src/core/provider-composer.ts`)

A `models.json` or extension provider without an implementation of its own
runs on a built-in API, which Pi looks up in three registries. The chat one
lives in `pi-ai`'s `compat.ts`, which is not ported.

- **Chat**: PiDrei's stand-in is `_BUILTIN_CHAT_APIS` in
  `core/provider_composer.py`, a constant table of the lazy adapter wrappers.
  `compat.ts` is `DROPPED`, so a change to its `BUILTIN_APIS` (a new chat
  adapter) must be ported there by hand: a missing entry fails every request
  of such a provider with `No API provider registered for api: …`.
- **Image and classifier**: `images_api_registry.py` and
  `classifier_api_registry.py`, with their `register_builtins` modules, are
  Pi's registries 1:1 (less the Radius and llama.cpp entries). They are
  module-level state, so each has a fail-loud guard in the conftests of
  `packages/ai` and `packages/pidrei`.
- **Tests**: a PiDrei-only case in `test_provider_composer_routing.py` runs a
  custom provider through each chat API; a new one gets a row there.
