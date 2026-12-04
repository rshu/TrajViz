# TrajViz

[![CI](https://github.com/rshu/TrajViz/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/rshu/TrajViz/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/agent-trajviz)](https://pypi.org/project/agent-trajviz/)
[![Homebrew](https://raw.githubusercontent.com/rshu/TrajViz/main/.github/homebrew-badge.svg)](https://github.com/rshu/homebrew-trajviz#readme)
[![Python](https://img.shields.io/pypi/pyversions/agent-trajviz)](https://pypi.org/project/agent-trajviz/)
[![Downloads](https://static.pepy.tech/badge/agent-trajviz)](https://pepy.tech/projects/agent-trajviz)
[![License](https://img.shields.io/pypi/l/agent-trajviz)](https://github.com/rshu/TrajViz/blob/main/LICENSE)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-blue)](https://github.com/rshu/TrajViz/blob/main/CONTRIBUTING.md)

Explore coding-agent sessions in a local dashboard or through Python. Follow tool
calls and subagents, inspect token usage and timing, and compare runs against
their recorded evidence. The core uses only the Python standard library.

[Stable documentation](https://rshu.github.io/TrajViz/stable/) · [Development documentation](https://rshu.github.io/TrajViz/dev/) · [Python API](https://rshu.github.io/TrajViz/stable/api/agent_trajviz.html)

## Install

PyPI and Homebrew install the published release. The workflows marked
**Current main** below use a source checkout.

### Published release

Python 3.11 or newer is required.

```sh
pip install "agent-trajviz[app]"
```

Use `pip install --upgrade "agent-trajviz[app]"` to update. Install
`agent-trajviz` for the core library and collectors. The `charts` and `llm`
extras can also be installed separately. Reading compressed native logs uses
the `zstd` extra on Python 3.11–3.13 and built-in support on 3.14 and newer.
The `all` extra includes every optional feature.

[Homebrew](https://github.com/rshu/homebrew-trajviz) includes the dashboards,
CLI, and Python runtime. Run the trust command on Homebrew 6 or newer.

```sh
brew tap rshu/trajviz
brew trust --formula rshu/trajviz/trajviz
brew install trajviz
```

To update, run `brew update` and `brew upgrade trajviz`.

### Current main

```sh
git clone https://github.com/rshu/TrajViz.git
cd TrajViz
uv sync --locked --extra dev
uv run --locked agent-trajviz
```

From this checkout, prefix the CLI commands below with `uv run --locked`.

## Quickstart

### Dashboard and CLI

```sh
agent-trajviz
```

Open `http://127.0.0.1:7860`, upload a session file, and select **Load Trajectory**.
Start in **Overview** for usage and findings, then jump to the supporting step in
**Workflow**. Use **EN | 中** to switch between English and Simplified Chinese.

```sh
agent-trajviz --json trajectory.json -o out/
agent-trajviz --report trajectory.json -o report.html --inline-plotly
```

JSON exports can be reopened in TrajViz. The HTML report is a snapshot of
Overview, charts, and patterns. `--inline-plotly` embeds the chart runtime for
offline use.

The batch comparison dashboard runs on port 7861. Start it with
`python -m agent_trajviz.converge --data-root /path/to/trajectories` or use
`agent-trajviz-converge-app` with Homebrew. Keep batch manifest paths inside
the data root. For headless comparisons, use `agent-trajviz-converge --help`.

Use `--port 8080` to change ports. Set `TRAJVIZ_AUTH=user:password` before
launching with a non-loopback host or `--share`. Remote visitors can use
configured LLM features.

### Python

<!-- trajviz:run -->
```python
import agent_trajviz as tv

run = tv.load("trajectory.json")
print(run.format_label, run.metrics["tokens"]["total"])
print(run.view("tool_usage").data)
tv.export_json(run, "out/")
```

TrajViz detects formats from file contents. Use `run.views()` for chart and table
data, `tv.view_schema("tool_usage")` for its schema, and `tv.compare_runs()`
to compare recordings. See the
[API reference](https://rshu.github.io/TrajViz/stable/api/agent_trajviz.html)
and [examples](https://github.com/rshu/TrajViz/tree/main/examples).

### Current main workflows

| View | What to inspect |
|---|---|
| **Overview** | Recorded usage and latency, saved charges or local price estimates, workflow observations, and links to later verification attempts. |
| **Workflow** | Search and page through the full recording. Use exact step links, keyboard navigation, playback, bookmarks, notes, and recorded artifact references. **Execution and delegation** links tool calls, waits, and supported child launches and OpenCode follow-ups to their sources. |
| **Tasks** | Reconcile token and cache totals per recorded request. Group requests, review intent segments and revisions, and inspect recorded files, changes, tests, and outcomes. |
| **Prompt Evolution** | Compare context across boundaries. Inspect recorded request snapshots or transcript candidates, source links, prompt and cache counters, and compaction evidence where the recording supplies it. |
| **Comparison** and **Session library** | Compare two runs or a group. Use a local library to reopen pinned recordings and inspect matched trial strategy, edits, and tests. |
| **Raw Data** | Inspect source members and per-field evidence, prepare full JSON, or create a masked replay for review. |

Recorded, derived, estimated, and missing measurements are kept distinct.
View exports use schema version 2 and normalized trajectories use schema
version 1. The `data_quality` and `field_evidence` views explain coverage. The
Python API also exposes `session_tasks`, `execution_evidence`, and
`prompt_construction` through `run.view()`.

<details>
<summary>Follow a live session or work with its recorded family</summary>

Launch locally, then select **Refresh live source**. You can opt in to
browser auto-refresh once the first snapshot opens.

```sh
agent-trajviz --live-session /path/to/session.jsonl
agent-trajviz --live-status /path/to/session.jsonl
```

For Claude Code or Codex, add `--live-family` to include the adjacent
`<session-file-stem>/subagents/` tree. A partial record leaves the last
complete snapshot visible. A replacement requires confirmation. Status mode
prints readiness and aggregate counts in a compact JSON response.

</details>

<details>
<summary>Build a local library and compare matched trials</summary>

```sh
agent-trajviz-library --db catalog.sqlite init
agent-trajviz-library --db catalog.sqlite add-files trajectory.json
agent-trajviz --library catalog.sqlite
```

Add `--index-text` at registration to enable text search, and run
`agent-trajviz-library --db catalog.sqlite refresh` to refresh the index.
Pruning or forgetting entries leaves the source recordings in place.

**Session library → Matched trials** compares pinned variants with declared
dataset, task, repository revision, experiment, and trial metadata. Use
`agent-trajviz-library tag` to set those fields. For headless analysis, see
`agent-trajviz-library cohort compare --help` and `cohort measure --help`.

</details>

<details>
<summary>Attach evidence and prepare a review</summary>

Attach snapshot-pinned client request JSON in **Prompt Evolution**, or a
monotonic timing capture in **Workflow → Execution and delegation → Wait
observations**. In
**Tasks → Repository and verification**, a saved SWE-bench `report.json`
can be linked when its bytes match a recorded receipt.

A saved request capture supports up to 10,000 requests, 500,000 JSON values,
and 32 nesting levels. The file and its `json.dumps(capture)` form must each
fit in 8 MiB. The serialized form uses `\uXXXX` escapes for non-ASCII text.
Oversized captures raise `size_limit`.

Media references inside tool outputs are indexed only for ATIF observation
content.

Export exact-step notes, bookmarks, reviewed labels, and task definitions as
JSON for the same recording. **Review extract** previews selected message text
and masks common credential patterns. **Analysis bundles** package a verified
offline replay with selected captures, notes, or artifact previews.
Review bundle and masked replay content before sharing.

</details>

## Supported inputs

| Format | Source |
|---|---|
| Claude Code | Native JSONL under `~/.claude/projects/` with associated subagent logs. Also accepts saved OTLP traces. |
| Codex CLI | Persisted `rollout-*.jsonl` under `~/.codex/sessions/` or collected session families. Current main accepts session-family ZIPs. |
| Cursor | CLI `stream-json` or a consolidated Agent family with Composer metadata. Step token counts are estimates. Current main shows reported CLI turn usage separately when present. |
| OpenCode | Native v1 and v2 session exports and collected parent and child families. |
| Pi | Native JSONL, single-session ZIP, or JSON progress stream. Session files use the active history branch. |
| DeepSeek Harness | Native directories, `session.jsonl`, versioned `session.vN.jsonl[.zstd]`, and legacy exports. A directory selects the highest numbered generation. |
| ATIF (**Current main**) | ATIF-v1.0 through v1.8 JSON or an explicit family ZIP with a root `atif-family.json` and SHA-256 hashes for included documents. |
| Other inputs | CodeArts AgentKernel, CodeAgent, ICode Chrys, and normalized TrajViz JSON. |

Session files and ZIP containers have a 256 MiB default limit. Set
`TRAJVIZ_MAX_SOURCE_BYTES` for larger files. Dashboard uploads also observe
`--max-file-size`.

### Collect sessions and subagents

```sh
agent-trajviz-collect cursor CHAT_ID cursor.json
agent-trajviz-collect opencode SESSION_ID opencode.json
agent-trajviz-collect codex SESSION_ID -o codex.json
agent-trajviz-collect codearts /path/to/opencode.db --session-id SESSION_ID --output codearts.json
```

The collectors are read-only. For OpenCode root exports, use
`opencode session export SESSION_ID` with OpenCode 2 or
`opencode export SESSION_ID` with OpenCode 1.
For Codex CLI, keep recording enabled and collect the persisted rollout from
the session directory.

To upload a Claude Code family, ZIP the parent `SESSION_ID.jsonl` with
`SESSION_ID/subagents/` and preserve their relative paths. A parent file opened
locally can discover adjacent child logs.

## Saved OTLP captures

TrajViz reads saved Claude Code OTLP JSON traces and Collector JSONL, with
optional companion event logs. Loading saved files works offline. If a capture
contains several sessions, choose one in the dashboard or specify its ID.

```sh
agent-trajviz --list-sessions capture/
agent-trajviz --json capture/ --session-id SESSION_ID -o out/
```

For rotated traces or companion logs, place a `manifest.json` in the directory
or the root of a ZIP. Paths are relative to the manifest.

```json
{
  "type": "agent-trajviz-otlp-bundle",
  "schema_version": 1,
  "profile": "claude_code",
  "traces": ["traces.jsonl"],
  "logs": ["logs.jsonl"]
}
```

Use the [Claude Code tracing guide](https://code.claude.com/docs/en/monitoring-usage#traces-beta)
and [Collector file exporter](https://github.com/open-telemetry/opentelemetry-collector-contrib/tree/main/exporter/fileexporter)
to record a capture. Timing and usage analysis works with Claude's default
content redaction.

## Optional LLM features

Configure the provider under **AI Trajectory Analysis → Settings** or with
the variables in [.env.example](https://github.com/rshu/TrajViz/blob/main/.env.example).
**Test API key** sends a small model request without trajectory data.
Analysis, questions, and suggested fixes send relevant trajectory excerpts only
when requested. Local loading and report inspection require no provider. The
API key stays in the server-side session, and the browser can remember
non-secret connection settings. Choose **Reply language** under **Request
options** to set the language for model responses.

For step labeling, configure `LABEL_BASE_URL`, `LABEL_API_KEY`, and
`LABEL_MODEL`. Upload the generated sidecar beside its trajectory, then select
**Load Labels**.

```sh
agent-trajviz-label trajectory.json --output labels.json
```

## AWE inspection and evaluation

Select **AWE → Trajectory** to inspect a loaded session and jump to its
supporting steps. Optional reference-based attribution uses reference data
with the bundled evaluator. **Saved runs & evaluation** opens saved evidence,
graphs, and reports. Evaluation settings configure explicit operations and
optional model connections.

Use `agent-trajviz-awe --help` or the
[AWE API reference](https://rshu.github.io/TrajViz/stable/api/agent_trajviz/awe.html).

## Development

```sh
uv run --locked pytest
uv run --locked ruff check agent_trajviz tests examples .github/scripts
```

[Contributing](https://github.com/rshu/TrajViz/blob/main/CONTRIBUTING.md) · [Architecture](https://raw.githubusercontent.com/rshu/TrajViz/main/architecture.svg) · [Changelog](https://github.com/rshu/TrajViz/blob/main/CHANGELOG.md) · [MIT License](https://github.com/rshu/TrajViz/blob/main/LICENSE) · [Security](https://github.com/rshu/TrajViz/blob/main/SECURITY.md)
