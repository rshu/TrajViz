# TrajViz

[![CI](https://github.com/rshu/TrajViz/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/rshu/TrajViz/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/agent-trajviz)](https://pypi.org/project/agent-trajviz/)
[![Homebrew](https://raw.githubusercontent.com/rshu/TrajViz/main/.github/homebrew-badge.svg)](https://github.com/rshu/homebrew-trajviz#readme)
[![Python](https://img.shields.io/pypi/pyversions/agent-trajviz)](https://pypi.org/project/agent-trajviz/)
[![Downloads](https://static.pepy.tech/badge/agent-trajviz)](https://pepy.tech/projects/agent-trajviz)
[![License](https://img.shields.io/pypi/l/agent-trajviz)](https://github.com/rshu/TrajViz/blob/main/LICENSE)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-blue)](https://github.com/rshu/TrajViz/blob/main/CONTRIBUTING.md)

**Analyze coding-agent trajectories as a Python library, JSON exports or an interactive dashboard.**

Inspect tokens, timing, tool calls, subagents and failure patterns across native
agent sessions. TrajViz also imports saved Claude Code OpenTelemetry (OTLP)
captures. The core uses only the Python standard library.

[Documentation](https://rshu.github.io/TrajViz/)

## Install

Requires Python 3.11+.

```bash
pip install "agent-trajviz[app]"   # dashboards, figures, reports and LLM features
```

To upgrade an existing Python installation, run `pip install --upgrade "agent-trajviz[app]"`.

For the library and collection tools alone: `pip install agent-trajviz`.

[Homebrew](https://github.com/rshu/homebrew-trajviz) installs the dashboards,
CLI, and Python runtime. Tap once and trust the formula on Homebrew 6 or later.
On older Homebrew versions, skip the `brew trust` command.

```sh
brew tap rshu/trajviz
brew trust --formula rshu/trajviz/trajviz
brew install trajviz
```

To upgrade an existing Homebrew installation:

```sh
brew update
brew upgrade trajviz
```

| Extra | Features |
|---|---|
| `charts` | Plotly figures and HTML reports |
| `llm` | AI analysis and step labeling |
| `app` | Dashboards, `charts` and `llm` |
| `zstd` | Compressed native logs on Python 3.11–3.13; built in on Python 3.14+ |
| `all` | All optional features |

## Quickstart

### Python

<!-- trajviz:run -->
```python
import agent_trajviz as tv

run = tv.load("trajectory.json")
print(run.format_label, run.metrics["tokens"]["total"])
print(run.view("tool_usage").data)
tv.export_json(run, "out/")
```

Formats are detected from file contents. `run.views()` exposes the public chart
and table data as JSON. `tv.view_schema("tool_usage")` returns its JSON Schema.
Reload `out/trajectory.json` with `tv.load()` to continue an analysis.

View exports use **schema version 2**: unavailable measurements can be `null`,
health checks can be `unavailable`, and `availability` describes their evidence.
The `data_quality` view counts observed, derived, estimated and missing fields.
Inspect individual fields in **Raw Data → Field evidence**, or with
`run.view("field_evidence", step_position=1).data`. Source coordinates describe
the saved recording; normalized placeholder zeros do not prove observations. Normalized
trajectory exports remain schema version 1 and existing exports stay readable.

Use `tv.compare()` or `tv.compare_runs()` for run comparisons. Optional Plotly
figures are available through `agent_trajviz.figures`; custom formats and views
can be registered through the public API. See the
[examples](https://github.com/rshu/TrajViz/tree/main/examples) for applications
built from these interfaces.

### Dashboard and CLI

```bash
agent-trajviz
agent-trajviz --json trajectory.json -o out/
agent-trajviz --report trajectory.json -o report.html --inline-plotly
```

For a persistent local session library, register selected recordings and opt in
to storing visible message text for search:

```bash
agent-trajviz-library --db catalog.sqlite init
agent-trajviz-library --db catalog.sqlite add-files trajectory.json --index-text
agent-trajviz-library --db catalog.sqlite refresh
agent-trajviz --library catalog.sqlite
```

The **Session library** source panel offers search, filters and pinned run groups.
Opening an entry verifies its recorded revision. Registration without
`--index-text` stores metadata only; forgetting an entry keeps its source files.
The panel is available on local launches. Scripts can use
`agent_trajviz.library.SessionLibrary` and its standalone JSON schemas.

Use `agent-trajviz-library --db catalog.sqlite prune --before 2026-01-01T00:00:00Z`
to preview removal of older index entries and their searchable text. Repeat on
the same catalog file with `--apply PLAN` using the returned token. A copied or
replaced catalog requires a new preview. The cutoff uses indexing time, and a
later refresh can reindex the original recordings.

In **Session library → Matched trials**, choose a pinned group and two variants.
Compare recorded user text by request order and inspect changes in recorded
edit and verification counts. The measured page shows how the median changes
when each complete pair is left out in turn.
Pairs require declared dataset, task, repository revision, experiment, and trial
metadata. Set these fields with `agent-trajviz-library tag`. Both recordings in a
pair must share the same session-family setting. The report separates complete
recorded deltas from partial usage subtotals, including when a launched sub-agent's
transcript was not loaded. The same report is available through
`agent-trajviz-library cohort compare`. Use `cohort measure`
to summarize all eligible pairs and see how the median changes when each
task's trials are omitted together.
Add `--resample-tasks` for an empirical median interval that samples whole
task groups with their matched trials. It uses the recorded pairs for each
metric and reports when too few distinct tasks contribute.

**Raw Data** shows a bounded JSON preview. Select **Prepare complete
trajectory JSON** to enable the download of every normalized step and retained
source field. **Masked replay** prepares a separate JSON file you can reopen
in TrajViz. It keeps steps and recorded usage, rebases workflow time, and
masks selected content. Review the replay before sharing it.

Open `http://127.0.0.1:7860`, upload a `.json`, `.jsonl`, `.zstd` or `.zip` file,
and select **Load Trajectory**. Compressed DeepSeek Harness logs need the
`zstd` extra on Python 3.11–3.13. **Export HTML** saves an Overview, charts and
Patterns snapshot that loads Plotly from a CDN. Use `--inline-plotly` with
`--report` to embed the chart runtime for offline viewing.

**Tasks** groups recorded user requests with their assistant, tool, and
subagent work. Review token totals and cached input alongside file targets,
test results, completion claims, and visible follow-ups. Step links open the
supporting Workflow evidence. Download task evidence as JSON, or use
`run.view("session_tasks").data` in Python. Missing usage and official task
outcomes remain explicit; overnight guidance is advisory. In Claude Code
sessions, background-task notifications and slash or `!` shell commands that do
not prompt the model, such as `/model`, stay with the surrounding task. Commands
that prompt the model, such as `/review` or a `!` command whose output the model
answers, start one.

Open **Review task definitions** in Tasks to group related recorded requests.
Each request keeps its own evidence and usage. Reviewed groups total their
members' usage, and individual requests remain available for inspection.
Download the applied definitions as JSON and upload them to the same session
to restore the grouping. Python accepts a pinned definition document through
`run.view("session_tasks", definitions=definitions)`. Use
`tv.task_definitions_schema()` and `run.task_definitions_snapshot_sha256` to
prepare a definition file for the same recorded ownership. Export with
`include_raw=True` when native launch links are needed to recover ownership.

Open **Repository and verification** in Tasks to inspect recorded edits,
patch fragments, and tests at their original Workflow positions. Compatible
recorded clean-workspace state can link a test to a revision. The report keeps
process exits, test records, and independent outcomes distinct. Use
`run.view("repository_evidence")` for the paged JSON data.

In **Overview → Diagnostics → Workflow observations**, inspect structural
phases, repeated empty searches, failed calls and file reads with matching
recorded results. Rows link back to
Workflow and describe recorded evidence and possible explanations. The paged
Python view is `run.view("workflow_diagnostics")`.
Open **Compare imported labels** after inspection to display an optional
label sidecar beside recorded tool activity. The view distinguishes matching
session or message IDs from position-only matches. Ambiguous or contradictory
coordinates stay unresolved, and structural phases leave intent unknown.

Open **Suggested checks** in Diagnostics for proposed observations and
acceptance criteria. A reviewer can link a finding to a verification attempt
recorded after it. Use
`run.view("diagnostic_recommendations", validation_links=links)` to inspect
proposals and associations through Python. Open **Compare recorded experiment**
to compare the same recorded check in two runs of the same task. Use
`tv.recommendation_experiment_receipt()` to pin the comparison for the Python view.

Choose **Review a finding** under Workflow observations to confirm, dismiss,
or request context. Reopen the downloaded JSON on the same recording or pass
it to `run.view("workflow_diagnostics", reviews=reviews)`.

In **Overview → Summary → Usage and latency**, inspect captured token subtotals
and coverage by task, context or operation. The view keeps estimates and
overlapping timing categories separate and links each measurement to its
recorded source. Python exposes the same data through `run.view("usage_latency")`.

Expand **Charges** to review recorded amounts and their source. Load a local
pricing JSON file, review matching rules or select response positions, and apply
it to estimate token charges. A pricing receipt preserves the rate revision and
selections for replay. Python supports `run.view("charges", terms=tv.load_pricing_terms(path))`
or `run.view("charges", receipt=tv.load_pricing_input(receipt_path))`.
Use `tv.pricing_schemas()` for the input formats.

**Workflow** lets you search the complete recording, page through matching
steps, and open the selected step's details. Evidence links and the execution
timeline can jump directly to a step. Use the arrow keys, Home, and End to
move between step controls. Press Enter or Space to open the focused step.

Open **Recorded playback** in Workflow to scrub or step through the current
filter at a chosen cadence. Recorded user turns provide chapter jumps. Sessions
with comparable recorded timestamps also support timestamp order.

Use **Workflow → Bookmarks** to save exact steps, rename them, and jump back.
Download bookmark JSON to reopen the list with the same recording. Python
supports `create_workflow_bookmarks()` and `read_workflow_bookmarks()`.

In **Workflow → Artifacts**, find recorded image, audio, video, and file
references at their original steps. Select a local PNG, JPEG, or UTF-8 text
file to preview it alongside a reference. Python exposes the recorded inventory
through `run.view("artifact_inventory")`. Except for ATIF observation content,
media returned inside tool outputs is not indexed.

In **Workflow → Review notes**, attach a note to the selected step, inspect its
history, and download or reopen the review JSON for the exact recording.
Reviewer aliases are locally declared. Withdrawal keeps prior note revisions.
Python can inspect a review using `run.view("review_notes", notes=document)`.

In **Overview → Labels → Review step labels**, correct an imported assistant
label at an exact Workflow position and record a reason. Switch between
original and reviewed charts, or download the revision history as JSON to
reopen with the same recording and original labels.

In **Tasks → Review intent segments**, label exact steps within a recorded
request. Segment usage and unreviewed usage reconcile to the original task
totals. Save an intent review JSON to reopen the labels on the same session.

Both **Review task definitions** and **Review intent segments** record a
reviewer name and reason when you apply changes. Open **Task revision history**
to inspect a saved revision, restore it as a new revision, or exchange the
history as JSON for the same recording.

Use **Tasks → Repository and verification → Repository lineage** to inspect
recorded file text, hunk ranges, moves, and Git observations alongside their
Workflow steps and task requests. Python exposes the same paged evidence
through `run.view("repository_lineage")`.

Open **Tasks → Repository and verification → Evaluator report** to inspect a
saved SWE-bench `report.json`. A matched result links to the recorded request,
verification attempt, benchmark base revision, and patch hash. TrajViz matches
the exact report bytes against a receipt in the recorded result. Python supports
`inspect_swebench_report()` and `link_swebench_report()`.

In **Workflow → Review extract**, stage selected user or assistant text
from one or more steps, preview the result, and download a text-only JSON
extract. Common credential patterns are masked. Review the remaining text for
private content before sharing. Python supports `prepare_review_extract()`
with explicit step and part coordinates. Only recorded text parts are offered,
so custom formats should return message text as `text` parts rather than only
as `text_preview`. Prompts sent into a sub-agent thread, which Workflow labels
Task, are exported with the role `task` rather than `user`. An extract holds up
to 250 text fields and 250,000 characters. Text fields over 50,000 characters
are not offered, and the panel says how many a step has.

**Analysis bundles** let you preview and download a verified ZIP for offline
replay, with optional review notes and saved captures. The preview shows which
components and data classes are present. Message text, tool data, and paths may
remain in a canonical bundle. To include a local artifact preview, choose its
recorded reference and file in **Workflow → Artifacts**, then enable it in the
bundle export. Bundle previews use PNG with image metadata removed or literal
UTF-8 text with common credential patterns masked. Open an included preview
from the same reference after offline import. Python supports
`prepare_analysis_bundle()` and `read_analysis_bundle()`.

To inspect a growing native JSONL session, launch
`agent-trajviz --live-session /path/to/session.jsonl` locally and select
**Refresh live source**. After it opens, **Auto-refresh this source** checks
for updates about every 10 seconds in this browser. A partial record keeps
the last complete snapshot visible. A replacement pauses refresh until you
accept it and turn auto-refresh on again. Loading another session also
pauses polling.

For a single Codex rollout, a verified append can resume native conversion
after the last completed turn.

Add `--live-family` to include an adjacent Claude Code or Codex subagent tree
under `<session-file-stem>/subagents/`. Changes in a subagent log refresh the
same session. The selected parent file and its subagent tree define the read
scope.

Analysis treats each snapshot as a finished recording. The status of the
displayed snapshot counts tool calls still waiting for a result and says how
the Tool Success and Issues cards count them until their results arrive. It
also notes a failed call with no successful call in a later step yet. The
brief that **AI Trajectory Analysis** sends to the model names the same calls.

Use `agent-trajviz --live-status /path/to/session.jsonl` for one JSON status
with step, agent, and token totals. Add `--live-family` for the supported
adjacent subagent logs. The command reads up to 32 MiB across the selected
sources and prints at most 1 KiB without transcript text or source paths.
It returns 0 for a ready or waiting status and 1 for a read failure.

Open **Execution and delegation** in Workflow to trace tool calls, results,
spans and available child-agent relationships back to their recorded steps.
The `execution_evidence` view exposes the same bounded graph and its coverage
through Python. Timestamp overlap and critical-path eligibility are reported
separately. Overlap candidates leave out pairs where one record contains the
other, such as a step and its own tool call.

**Wait observations** shows saved wait requests, returns, and measured intervals.
Attach a local `trajviz_monotonic_v1` capture to inspect qualified timing for
its recorded scope. In Python, use `run.with_wait_capture(capture)` and
`run.view("wait_accounting")`. The schema is available from
`tv.wait_capture_schema()`. Full and lightweight trajectory exports carry the
attachment; the dashboard's **Export trajectory with timing capture** saves the
full form.

**Prompt Evolution** follows request evidence and transcript candidates across
the workflow.

1. Load a trajectory, open **Prompt Evolution**, and select a boundary
   in the chart or request selector.
2. Inspect additions, removals, proven rewrites, repeated text, and recorded
   context-change events. Open **Prompt snapshot** for the component explorer.
3. Expand a category and component to inspect its recorded text, request location,
   identity, content version, and source references. **Evidence JSON** contains
   the recovered selected snapshot and missing-reference details; visible text
   previews are bounded.

To compare saved client requests, attach a redacted `trajviz_client_json_v1`
file pinned to the loaded trajectory. The capture view shows the recorded
instructions, tool definitions, messages, and settings when present. Use
**Trajectory evidence** to switch back to the original view. Provider receipt
and per-request token usage remain unverified.

In Python, read the format with `tv.request_capture_schema()` and attach validated
JSON with `run.with_request_capture(capture)`. Use
`run.request_capture_snapshot_sha256` when preparing the file. Detach the capture
with `run.with_request_capture(None)` before sharing an export without captured
request content.

The same attachment accepts saved text and client-tool body pairs from
`openai_responses_json_v1` and `anthropic_messages_json_v1`. Use
`tv.request_capture_schema(profile=...)` for the chosen profile. Each pair binds
`request` and `response` JSON bodies to a `canonical_position` and client
`request_id`. Exports retain captured request fields and response IDs in the
canonical format. [Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create) · [Messages API](https://platform.claude.com/docs/en/api/messages/create)

To record exchanges from your client, call `run.record_request_exchanges()`
with one of those profiles, a `capture_id`, and your selected exchange list.
Each exchange supplies `canonical_position`, `request_id`, a successful HTTP
`status_code`, and the redacted `request` and `response` bodies. Save the returned
JSON and attach it in Prompt Evolution. Review prompt and tool text before saving.

Add `source_bindings` to a saved request row to link a `/body/...` pointer to an
earlier recorded text or tool value. TrajViz checks exact JSON equality and
shows matching source links in Prompt Evolution with their Workflow positions.

Remove credentials before saving. Attaching fails with code
`transport_metadata_not_allowed` when `parameters`, at any depth, has a name
ending like a header, cookie, credential, API key, access token, secret,
password, authorization, base URL or endpoint field, or a string shaped like a
provider key, private key or URL credential. Field names inside a JSON Schema,
such as a response format's `properties`, are exempt. Tools and messages are
kept exactly as recorded and are not checked.

A capture can hold up to 10,000 requests, 500,000 JSON values and 32 nesting
levels. Both the file and the capture serialized with `json.dumps(capture)`
must fit within 8 MiB. The serialized form uses `\uXXXX` escapes for non-ASCII
characters. An oversized capture raises `tv.RequestCaptureError` with code
`size_limit`.

Open **Context and cache diagnostics** under **Changes** to compare recorded
prompt and cache-read counters at compatible boundaries. With saved client
requests attached, **Context diagnostics** reports exact content retained,
removed, or added and any recorded compaction checkpoints between requests.
The Python views are `context_diagnostics` and `context_lifetime`. The latter
reports where visible components occur along the saved request chain. Omitted
fields break continuity, and counts cover exact recorded content.
When compaction records may be missing from the checkpoints, as with Codex
compactions, Claude Code microcompaction or OpenCode tool-output pruning, the
view reports `unmapped` instead of claiming that no compaction occurred.

Categories describe content independently of message roles: system prompt, tool
definitions, rules, skills, MCP, subagent definitions, summarized conversation,
conversation, tool outputs, and unattributed content. Classification inferred from
recorded names or markers is labeled separately from native evidence. A component's
`logical_id` identifies it within its context when supported by the recording;
`content_hash` identifies its content version and `occurrence_id` its appearance in
one request. An unavailable logical identity stays `null`.

Composition history shows estimated category sizes separately from recorded prompt
occupancy. Claude Code request captures and Pi prompt-state records support native
reconstruction; other inputs expose transcript candidates whose prompt membership
and request lineage remain unverified. Missing references, unsupported request
settings, and unknown measurements stay explicit. Recovering recorded content does
not verify provider-side prompt conversion or exact tokenization.

Boundaries merge by recorded time when every timestamp is present and agrees with
the order within each agent context and its recorded predecessor. Otherwise the
chart preserves source order and explains why. History includes up to 200 request
summaries. A 20,000-component budget limits additional history work; the selected
and comparable previous snapshots are retained even if they exceed that budget.
Uncomputed compositions stay `null`, rather than becoming zero-sized prompts.

Python exposes the same inspection data:

<!-- trajviz:run -->
```python
prompt = run.view("prompt_construction").data
if prompt["requests"]:
    request_id = prompt["requests"][0]["id"]
    selected = run.view("prompt_construction", request_id=request_id).data
    print(selected["selected_request"]["composition"])
    print(selected["composition_history"])
```

`tv.export_json(run, "out/")` retains native prompt evidence in `trajectory.json`. For an
in-memory round trip, use `tv.Trajectory.from_dict(run.to_dict(include_raw=True))`;
the default lightweight `to_dict()` omits raw request/state records and may reload
as transcript candidates instead.

Use **EN | 中** in the header to switch between English and Simplified Chinese. The
browser remembers the choice and sets the default AI reply language. In
**AI Trajectory Analysis → Settings → Request options**, choose **English** or
**简体中文** under **Reply language** for the next analysis, answer or suggested
fix.

Use `--port 8080` to change ports. Set `TRAJVIZ_AUTH=user:password` before
exposing the dashboard with `--host 0.0.0.0` or `--share`; remote visitors can
use the configured LLM features. For localhost proxy errors, include
`127.0.0.1,localhost` in `no_proxy`.

The Converge comparison dashboard runs on port 7861:

```bash
python -m agent_trajviz.converge --data-root /path/to/trajectories
```

With Homebrew, use `agent-trajviz-converge-app --data-root /path/to/trajectories`.

Batch manifest paths must remain inside `--data-root`. For headless comparisons,
use `agent-trajviz-converge --help`. Every command provides `--help`.

## Supported inputs

| Agent | Input |
|---|---|
| Claude Code | Native session JSONL under `~/.claude/projects/`, including associated subagent logs |
| Cursor | CLI `stream-json`, or a consolidated Agent transcript family with Composer metadata |
| OpenCode | Native v1/v2, desktop and Windows session JSON, including parent/child families from the collector |
| Codex CLI | Persisted `rollout-*.jsonl` under `~/.codex/sessions/`, a session-family ZIP, or a collected session family |
| Pi | Native session JSONL, single-session ZIP, or JSON progress stream; session files use the active history branch |
| DeepSeek Harness | Native session directories, `session.jsonl`, `session.vN.jsonl[.zstd]`, or legacy session exports |
| ATIF | ATIF-v1.0 through v1.8 JSON and explicit family ZIPs, including embedded subagents and saved media references |
| CodeArts | AgentKernel session exports from its `opencode.db` store |
| CodeAgent | Session JSON exports with `session` + `child_sessions` (data-wrapped messages/parts) |
| ICode | Chrys expanded-session JSON with nested subagent sessions |

Pi sessions live under `~/.pi/agent/sessions/` or your configured session directory.
For branched sessions, charts and token totals cover the latest recorded branch.
The raw export retains all entries and full-session usage in `metadata.pi_session_usage`.
JSON progress imports use completed `message_end` records to avoid counting streaming updates twice.

Session files with a UTF-16 byte order mark are supported. For OpenTelemetry
files, see [Saved OTLP captures](https://github.com/rshu/TrajViz#saved-otlp-captures).

Selected session files and ZIP containers have a 256 MiB default limit. Set
`TRAJVIZ_MAX_SOURCE_BYTES` to a byte count before starting TrajViz to load a
larger file. Dashboard uploads also observe `--max-file-size`.

**Raw Data → Import details** pages through the loaded source members and
shows the adapter revision, known omissions, and retained fingerprints. Select
**Prepare full import report JSON** to enable the complete report download. The
same report is available as
`run.import_report` or `run.view("import_report").data` and survives portable
exports. Missing facts remain unknown; the report does not certify complete
capture or mapping. Custom parsers can use `tv.ParseResult` and the versioned
`tv.Format` contract while existing iterable callbacks continue to work.
A very large import lists every included source member, up to 5,000, and at
most 1,000 skipped members, and counts any rows it leaves out in
`members_omitted`. The report keeps at most 1,000 import warnings;
`run.warnings` keeps them all.

### Import an ATIF family ZIP

Upload a ZIP containing the original UTF-8 ATIF JSON files and a root-level
`atif-family.json`. List every document with its lowercase SHA-256 digest.

```json
{
  "type": "agent-trajviz-atif-family",
  "schema_version": 1,
  "root": "run.json",
  "members": {"run.json": "<sha256>", "next.json": "<sha256>"}
}
```

In this example, `run.json` records `"continued_trajectory_ref": "next.json"`.
Subagent file references use `trajectory_path`. Relative references resolve
from their containing document within the ZIP. Absolute paths and URLs remain
inert. Each file keeps its own source coordinates, and continuation links leave
cross-file timing and task ownership unknown.

### Collect sessions and subagents

Read-only collectors turn selected local session families into portable JSON:

```bash
agent-trajviz-collect cursor CHAT_ID cursor.json
agent-trajviz-collect opencode SESSION_ID opencode.json
agent-trajviz-collect codex SESSION_ID -o codex.json
agent-trajviz-collect codearts /path/to/opencode.db --session-id SESSION_ID --output codearts.json
```

Use `agent-trajviz-collect TOOL --help` for each collector's options. Set
`OPENCODE_DATABASE` if the OpenCode database is outside its default location.
OpenCode also provides root-session exports:

```bash
opencode session export SESSION_ID > opencode.json  # OpenCode 2
opencode export SESSION_ID > opencode.json          # OpenCode 1
```

Claude Code needs no exporter. Loading its parent JSONL locally discovers
associated children. For upload, ZIP `SESSION_ID.jsonl` together with
`SESSION_ID/subagents/`, preserving their relative paths. An uploaded parent
file alone cannot transfer child logs from your computer.

For Cursor CLI captures, save the stream while running a task:

```bash
agent -p --output-format stream-json 'Implement the requested feature and run its tests' > cursor.jsonl
```

Cursor token counts are estimates, not billed usage. Native transcript families
may lack tool outcomes, outputs and clocks without Composer metadata; the CLI
stream can supply parent tool results and execution clocks.

For Codex, use the persisted rollout rather than `codex exec --json` stdout;
avoid `--ephemeral` when collecting. For DeepSeek Harness, loading a session
directory selects the highest numbered generation and includes available child
logs. To make a locally loaded family portable, export it and upload
`out/trajectory.json`:

```bash
agent-trajviz --json /path/to/session-directory -o out/
```

## Saved OTLP captures

TrajViz imports **Claude Code** OTLP JSON traces and Collector JSONL files,
with optional companion event logs. Native Claude Code JSONL remains supported
and provides richer transcript content. Importing saved files requires no
telemetry SDK or live receiver.

```python
run = tv.load("traces.jsonl")
sessions = tv.list_sessions("capture/")
run = tv.load("capture/", session_id="SESSION_ID")
```

Captures containing multiple sessions require an explicit selection; the
dashboard provides a session selector. The CLI supports the same choice:

```bash
agent-trajviz --list-sessions capture/
agent-trajviz --json capture/ --session-id SESSION_ID -o out/
```

For rotated traces or companion logs, place an explicit `manifest.json` in the
capture directory. The directory can also be zipped for upload:

```json
{
  "type": "agent-trajviz-otlp-bundle",
  "schema_version": 1,
  "profile": "claude_code",
  "traces": ["traces.jsonl"],
  "logs": ["logs.jsonl"]
}
```

Paths must stay within the bundle. A standalone trace file is sufficient; logs
only enrich it. Logs or metrics alone, binary protobuf and compressed Collector
framing are unsupported. Other OTLP producers need a mapping profile.

Totals describe captured operations, with missing or redacted evidence marked
unavailable. Native and OTLP inputs are not merged; transcript comparisons and
failure attribution are unavailable for OTLP captures.

<details>
<summary>Record a new Claude Code OTLP capture</summary>

To record a new capture, install OpenTelemetry Collector Contrib with its file
exporter. In a separate capture directory, save the manifest above as
`capture/manifest.json` and this loopback-only configuration as `otelcol.yaml`:

```yaml
receivers:
  otlp:
    protocols:
      http:
        endpoint: 127.0.0.1:4318
processors:
  batch: {}
exporters:
  file/traces:
    path: ./capture/traces.jsonl
    format: json
  file/logs:
    path: ./capture/logs.jsonl
    format: json
service:
  pipelines:
    traces:
      receivers: [otlp]
      processors: [batch]
      exporters: [file/traces]
    logs:
      receivers: [otlp]
      processors: [batch]
      exporters: [file/logs]
```

```bash
mkdir -p capture
otelcol-contrib --config otelcol.yaml
```

Then run Claude Code in a separate terminal with its beta tracing enabled:

```bash
CLAUDE_CODE_ENABLE_TELEMETRY=1 \
CLAUDE_CODE_ENHANCED_TELEMETRY_BETA=1 \
OTEL_TRACES_EXPORTER=otlp \
OTEL_LOGS_EXPORTER=otlp \
OTEL_METRICS_EXPORTER=none \
OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf \
OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318 \
claude
```

Exit Claude Code, then stop the Collector gracefully so buffered records are
flushed before loading `capture/`. Use a new output directory for another
recording: these file exporters truncate existing files at startup.
Tracing requires a Claude Code version that supports the beta span schema;
see [Claude Code monitoring](https://code.claude.com/docs/en/monitoring-usage#traces-beta)
and the [Collector file exporter](https://github.com/open-telemetry/opentelemetry-collector-contrib/tree/main/exporter/fileexporter).

This configuration retains Claude's default content redaction. If you want prompt,
response, tool arguments or tool output in the capture, enable the appropriate
`OTEL_LOG_USER_PROMPTS`, `OTEL_LOG_ASSISTANT_RESPONSES`, `OTEL_LOG_TOOL_DETAILS`
and `OTEL_LOG_TOOL_CONTENT` settings deliberately; these can record sensitive
code and command output. Missing, redacted and truncated content stays marked
as such in TrajViz. No content logging is required for timing and observed
usage analyses.

</details>

## Optional LLM features

Trajectory loading and opening the **AI Trajectory Analysis** sidebar run
locally. Select **Analyze trajectory**, submit a question, select **Analyze
issue with AI** on an Overview issue, or select **Suggest fixes with LLM** to
send relevant trajectory excerpts to the configured provider. **Export issues
into JSON** saves the ranked findings and their supporting evidence locally.

Open **AI Trajectory Analysis → Settings** to configure the provider, API key,
base URL, model and request options. **Test API key** sends a small model
request without trajectory data. Select **Apply settings** to use the entered
connection. The form masks the active API key, which stays in the current
server-side session. Only non-secret connection details can be remembered in
the browser. You can also set `ANALYZE_BASE_URL`,
`ANALYZE_API_KEY` and `ANALYZE_MODEL` in `.env`. See
[.env.example](https://github.com/rshu/TrajViz/blob/main/.env.example) for provider,
language, timeout, and optional gateway headers. Headers apply only to the
configured base URL and provider. Reasoning models spend output tokens on hidden
thinking; if a reply comes back empty or cut off, raise Max output tokens
(default 8192). Anthropic-style endpoints accept the base URL with or without
`/v1`.

For step labeling, set `LABEL_BASE_URL`, `LABEL_API_KEY` and `LABEL_MODEL`, then:

```bash
agent-trajviz-label trajectory.json --output labels.json
```

Upload the label sidecar alongside its trajectory and select **Load Labels** to
enable phase-aware views.

## AWE inspection and evaluation

The **AWE** tab inspects the loaded trajectory locally, with evidence linked to
Workflow steps. Optional failure attribution uses the bundled evaluation engine
and canonical reference data. **Saved runs & evaluation** provides provenance
graphs, symptoms, recommendations and reports. Evaluation settings configure
explicit operations and optional model connections. See the
[AWE API reference](https://rshu.github.io/TrajViz/stable/api/agent_trajviz/awe.html)
for Python interfaces and `agent-trajviz-awe --help` for the CLI.

## Development

```bash
git clone https://github.com/rshu/TrajViz.git
cd TrajViz
uv sync --locked --extra dev
uv run --locked pytest
uv run --locked ruff check agent_trajviz tests examples .github/scripts
```

See [CONTRIBUTING.md](https://github.com/rshu/TrajViz/blob/main/CONTRIBUTING.md)
for API conventions, schema checks and releases, and the
[architecture diagram](https://raw.githubusercontent.com/rshu/TrajViz/main/architecture.svg)
for the parsing and analysis layers. Changes are recorded in
[CHANGELOG.md](https://github.com/rshu/TrajViz/blob/main/CHANGELOG.md).

MIT licensed — see [LICENSE](https://github.com/rshu/TrajViz/blob/main/LICENSE).
Report vulnerabilities using
[SECURITY.md](https://github.com/rshu/TrajViz/blob/main/SECURITY.md).
