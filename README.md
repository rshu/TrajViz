# TrajViz

[![CI](https://github.com/rshu/TrajViz/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/rshu/TrajViz/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/agent-trajviz)](https://pypi.org/project/agent-trajviz/)
[![Homebrew](https://raw.githubusercontent.com/rshu/TrajViz/main/.github/homebrew-badge.svg)](https://github.com/rshu/homebrew-trajviz#readme)
[![Python](https://img.shields.io/pypi/pyversions/agent-trajviz)](https://pypi.org/project/agent-trajviz/)
[![Downloads](https://static.pepy.tech/badge/agent-trajviz)](https://pepy.tech/projects/agent-trajviz)
[![License](https://img.shields.io/pypi/l/agent-trajviz)](https://github.com/rshu/TrajViz/blob/main/LICENSE)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-blue)](https://github.com/rshu/TrajViz/blob/main/CONTRIBUTING.md)

Inspect coding-agent trajectories in a local dashboard or from Python. Trace tool calls and subagents, audit token usage and latency, and compare runs strictly against their recorded evidence. The core library uses only the Python standard library.

[Stable docs](https://rshu.github.io/TrajViz/stable/) · [Dev docs](https://rshu.github.io/TrajViz/dev/) · [Python API](https://rshu.github.io/TrajViz/stable/api/agent_trajviz.html) · [Architecture](https://raw.githubusercontent.com/rshu/TrajViz/main/architecture.svg)

## Install

Requires Python 3.11+.

```sh
# PyPI (dashboards + CLI + Python API)
pip install "agent-trajviz[app]"

# Homebrew (includes dashboards, CLI, and Python runtime; trust needed on Homebrew 6+)
brew tap rshu/trajviz && brew trust --formula rshu/trajviz/trajviz && brew install trajviz
```

Install bare `agent-trajviz` for the zero-dependency core and collectors, or pick extras individually (`charts`, `llm`, `zstd` for compressed native logs on Python 3.11–3.13, `all`).

<details>
<summary>Install from source</summary>

```sh
git clone https://github.com/rshu/TrajViz.git
cd TrajViz
uv sync --locked --extra dev
uv run --locked agent-trajviz
```

Prefix CLI commands with `uv run --locked` from a source checkout.

</details>

## Quickstart

### Dashboard and CLI

```sh
agent-trajviz                                                     # Insight dashboard (127.0.0.1:7860)
agent-trajviz --json trajectory.json -o out/                      # Normalized JSON + all public views
agent-trajviz --report trajectory.json -o report.html --inline-plotly  # Standalone offline HTML report
python -m agent_trajviz.converge --data-root /path/to/runs        # Converge comparison UI (127.0.0.1:7861)
```

- Upload a recording (or session-family ZIP) and click **Load Trajectory**; toggle **EN | 中** for English / Simplified Chinese.
- Use `--port` to change ports, `agent-trajviz-converge --help` for headless comparisons, and `TRAJVIZ_AUTH=user:password` before binding a non-loopback host or `--share`.

### Python

<!-- trajviz:run -->
```python
import agent_trajviz as tv

run = tv.load("trajectory.json")
print(run.format_label, run.metrics["tokens"]["total"])
print(run.view("tool_usage").data)
tv.export_json(run, "out/")
```

Formats are detected from file contents. Use `run.views()`, `tv.view_schema("tool_usage")`, and `tv.compare_runs()` for programmatic inspection. See the [API reference](https://rshu.github.io/TrajViz/stable/api/agent_trajviz.html) and [examples](https://github.com/rshu/TrajViz/tree/main/examples).

### Dashboard views

| View | Focus |
|---|---|
| **Overview** | Health KPIs, ranked issues, token/latency/charge accounting, tool and agent breakdowns, and offline HTML export. |
| **Workflow** | Searchable step timeline with exact step links, keyboard navigation, playback, bookmarks, notes, artifacts, and **Execution and delegation** (tool calls, waits, subagent launches). |
| **Tasks** | Per-request token/cache reconciliation, intent segments, and repository file/change/verification evidence. |
| **Prompt Evolution** | Context diffs across boundaries, recorded request snapshots, cache counters, and compaction evidence. |
| **Comparison** & **Session library** | Pairwise and group run comparison, local catalog search, pinned cohorts, and matched-trial evaluation. |
| **Raw Data** | Source manifest, per-field evidence (`data_quality`, `field_evidence`), full JSON, masked replays, and analysis bundles. |

Recorded, derived, estimated, and missing measurements stay strictly separate (view exports use schema v2; normalized trajectories use schema v1).

<details>
<summary>Live sessions (follow a running JSONL log)</summary>

```sh
agent-trajviz --live-session /path/to/session.jsonl
agent-trajviz --live-status /path/to/session.jsonl
```

Add `--live-family` for Claude Code or Codex to include `<session-stem>/subagents/`. Incomplete tail lines hold the last valid snapshot; replacements require confirmation. `--live-status` prints readiness and aggregate counts as JSON.

</details>

<details>
<summary>Local Session Library and matched trials</summary>

```sh
agent-trajviz-library --db catalog.sqlite init
agent-trajviz-library --db catalog.sqlite add-files trajectory.json --index-text
agent-trajviz-library --db catalog.sqlite refresh
agent-trajviz --library catalog.sqlite
```

Forgetting or pruning catalog entries never touches source files. Tag runs with `agent-trajviz-library tag` to compare pinned cohorts under **Session library → Matched trials** or headlessly via `agent-trajviz-library cohort compare --help` and `cohort measure --help`.

</details>

<details>
<summary>Attach captures, verification receipts, and review bundles</summary>

Attach snapshot-pinned client request captures in **Prompt Evolution**, monotonic timing captures in **Workflow → Execution and delegation → Wait observations**, or a receipt-matched SWE-bench `report.json` in **Tasks → Repository and verification**.

A saved request capture supports up to 10,000 requests, 500,000 JSON values, and 32 nesting levels. The file and its `json.dumps(capture)` form must each fit in 8 MiB. The serialized form uses `\uXXXX` escapes for non-ASCII text. Oversized captures raise `size_limit`.

Media references inside tool outputs are indexed only for ATIF observation content.

Notes, bookmarks, reviewed labels, and task definitions export as JSON for the same recording. **Review extract** masks common credential patterns, and **Analysis bundles** package a verified offline replay with selected captures or notes—review before sharing.

</details>

## Supported inputs

| Format | Source |
|---|---|
| **Claude Code** | Native JSONL under `~/.claude/projects/` (with subagents or family ZIP) and saved OTLP captures. |
| **Codex CLI** | Persisted `rollout-*.jsonl` under `~/.codex/sessions/`, collected families, and family ZIPs. |
| **Cursor** | CLI `stream-json` or consolidated Agent families with Composer metadata. |
| **OpenCode** | Native v1/v2 session exports and collected parent/child families. |
| **Pi** | Native JSONL, single-session ZIP, or JSON progress stream (active branch). |
| **DeepSeek Harness** | Native directories, `session.jsonl`, `session.vN.jsonl[.zstd]`, sibling-family ZIPs, and `dsh headless --json` streams. |
| **ATIF** | ATIF v1.0–v1.8 JSON or family ZIP with root `atif-family.json` and member SHA-256 hashes. |
| **Other** | CodeArts AgentKernel, CodeAgent, and normalized TrajViz JSON. |

Default source size limit is 256 MiB (`TRAJVIZ_MAX_SOURCE_BYTES` to override; `--max-file-size` for uploads).

<details>
<summary>Read-only session collectors (Cursor, OpenCode, Codex, CodeArts)</summary>

```sh
agent-trajviz-collect cursor CHAT_ID cursor.json
agent-trajviz-collect opencode SESSION_ID opencode.json
agent-trajviz-collect codex SESSION_ID -o codex.json
agent-trajviz-collect codearts /path/to/opencode.db --session-id SESSION_ID --output codearts.json
```

For Claude Code uploads with subagents, ZIP `SESSION_ID.jsonl` alongside `SESSION_ID/subagents/` preserving relative paths (local opens discover adjacent children automatically).

</details>

## Saved OTLP captures

TrajViz loads saved Claude Code OTLP JSON traces and Collector JSONL offline (with optional companion event logs). Multi-session captures can be listed or filtered by ID:

```sh
agent-trajviz --list-sessions capture/
agent-trajviz --json capture/ --session-id SESSION_ID -o out/
```

For rotated traces or companion logs, place a `manifest.json` in the capture directory or ZIP root (`"type": "agent-trajviz-otlp-bundle"`, `"schema_version": 1`, `"profile": "claude_code"`, `"traces": [...]`, `"logs": [...]`). See the [Claude Code tracing guide](https://code.claude.com/docs/en/monitoring-usage#traces-beta) and [Collector file exporter](https://github.com/open-telemetry/opentelemetry-collector-contrib/tree/main/exporter/fileexporter); timing and usage work with Claude's default content redaction.

## Optional LLM features

Local loading, charts, and reports need no LLM provider. To enable AI assistance, configure a provider in **AI Trajectory Analysis → Settings** or via [.env.example](https://github.com/rshu/TrajViz/blob/main/.env.example). API keys stay server-side in session memory; excerpts are sent only when you invoke analysis, Q&A, or fix suggestions.

For step labeling (`LABEL_BASE_URL`, `LABEL_API_KEY`, `LABEL_MODEL`), generate a sidecar and upload it with **Load Labels**:

```sh
agent-trajviz-label trajectory.json --output labels.json
```

## AWE inspection and evaluation

Open **AWE → Trajectory** to inspect a loaded session with step jump links, or **Saved runs & evaluation** to explore saved evidence graphs, reports, and optional reference-based attribution. See `agent-trajviz-awe --help` and the [AWE API reference](https://rshu.github.io/TrajViz/stable/api/agent_trajviz/awe.html).

## Development

```sh
uv run --locked pytest
uv run --locked ruff check agent_trajviz tests examples .github/scripts
```

[Contributing](https://github.com/rshu/TrajViz/blob/main/CONTRIBUTING.md) · [Changelog](https://github.com/rshu/TrajViz/blob/main/CHANGELOG.md) · [MIT License](https://github.com/rshu/TrajViz/blob/main/LICENSE) · [Security](https://github.com/rshu/TrajViz/blob/main/SECURITY.md)
