"""Core-only CLI for an explicitly selected local Session Library.

Operation results and errors are versioned JSON. Commands never launch a
viewer, execute recorded actions, or load plugin entry points.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import sys
from typing import Any, Never

CLI_TYPE = "agent-trajviz.library.cli"
CLI_SCHEMA_VERSION = 1
_MATCH_FIELDS = ("task_id", "dataset", "repo_revision", "experiment_id", "variant_id", "trial_id")
_FILTER_FIELDS = ("format", "model", "provider", "agent", "project", "status", "root_id")


class _UsageError(ValueError):
    pass


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> Never:
        # argparse normally echoes unknown values, which may contain query text
        # or credentials accidentally pasted into an unsupported option.
        raise _UsageError("Invalid command arguments; use --help for usage.")


def _common(parser: argparse.ArgumentParser, *, root: bool = False) -> None:
    parser.add_argument("--db", metavar="PATH", default=None if root else argparse.SUPPRESS,
                        help="Explicit Session Library database path (required for operations)")
    parser.add_argument("--json", action="store_true", default=False if root else argparse.SUPPRESS,
                        help="Emit JSON (the default for every operation)")


def _json_object(value: str, name: str) -> dict[str, Any]:
    if len(value) > 65_536:
        raise _UsageError(f"{name} exceeds the 65536-character limit.")
    try:
        def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, item in pairs:
                if key in result:
                    raise ValueError("duplicate key")
                result[key] = item
            return result
        parsed = json.loads(value, object_pairs_hook=unique,
                            parse_constant=lambda _value: (_ for _ in ()).throw(ValueError("nonfinite number")))
        from .._json_contracts import copy_json

        parsed = copy_json(parsed, name=name, max_depth=16, max_nodes=10_000, max_bytes=65_536)
    except (TypeError, ValueError, RecursionError) as error:
        raise _UsageError(f"{name} must be a bounded finite JSON object.") from error
    if not isinstance(parsed, dict):
        raise _UsageError(f"{name} must be a JSON object.")
    return parsed


def _filters(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--filters-json", metavar="OBJECT", help="Additional structured search filters")
    for field in _FILTER_FIELDS:
        parser.add_argument("--" + field.replace("_", "-"), action="append", dest="filter_" + field,
                            help=f"Filter by recorded {field}; repeat for multiple values")
    for field in ("started_after", "started_before", "indexed_after", "indexed_before"):
        parser.add_argument("--" + field.replace("_", "-"), help="Aware ISO 8601 time filter")
    parser.add_argument("--include-inherited", action=argparse.BooleanOptionalAction, default=None,
                        help="Include inherited visible message text in matching")


def _search_filters(args: argparse.Namespace) -> dict[str, Any]:
    result = _json_object(args.filters_json, "filters") if args.filters_json is not None else {}
    for field in _FILTER_FIELDS:
        values = getattr(args, "filter_" + field)
        if values is not None:
            if field in result:
                raise _UsageError("Specify each filter either as an option or in --filters-json.")
            result[field] = values[0] if len(values) == 1 else values
    for field in ("started_after", "started_before", "indexed_after", "indexed_before", "include_inherited"):
        value = getattr(args, field)
        if value is not None:
            if field in result:
                raise _UsageError("Specify each filter either as an option or in --filters-json.")
            result[field] = value
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="agent-trajviz-library", description=__doc__)
    _common(parser, root=True)
    parser.add_argument("--version", action="store_true", help="Print package version as JSON")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND")

    def command(name: str, help_text: str) -> argparse.ArgumentParser:
        child = commands.add_parser(name, help=help_text, description=help_text)
        _common(child)
        return child

    command("init", "Create or reopen the selected catalog without scanning sources")
    command("info", "Show catalog capabilities and counts without message text")
    command("roots", "List explicitly registered source selections")
    root = command("add-root", "Register one selected directory; refresh explicitly to index it")
    root.add_argument("path")
    root.add_argument("--label")
    root.add_argument("--recursive", action=argparse.BooleanOptionalAction, default=True)
    root.add_argument("--include-family", action=argparse.BooleanOptionalAction, default=True)
    root.add_argument("--index-text", action="store_true", help="Persist searchable visible message text locally")
    files = command("add-files", "Register exact source files; metadata-only unless --index-text is supplied")
    files.add_argument("paths", nargs="+")
    files.add_argument("--label")
    files.add_argument("--include-family", action=argparse.BooleanOptionalAction, default=False)
    files.add_argument("--index-text", action="store_true", help="Persist searchable visible message text locally")
    refresh = command("refresh", "Perform a bounded content-verified refresh of selected sources")
    refresh.add_argument("--root-id", action="append", dest="root_ids")
    refresh.add_argument("--limits-json", metavar="OBJECT", help="Lower operational budgets using documented limit keys")
    for field in ("max_files", "max_directories", "max_depth", "max_total_bytes", "max_text_bytes", "max_chunk_bytes", "max_db_bytes"):
        refresh.add_argument("--" + field.replace("_", "-"), type=int, help="Explicit positive operational budget")
    search = command("search", "Search opted-in visible text literally; quotes, SQL and FTS operators remain data")
    search.add_argument("query", nargs="?", default="")
    search.add_argument("--limit", type=int, default=50)
    search.add_argument("--cursor")
    search.add_argument("--include-stale", action="store_true",
                        help="Also return entries that are not ready; a --status or state filter "
                             "selects its states without this option")
    _filters(search)
    show = command("show", "Show one indexed entry without reopening its source")
    show.add_argument("entry_id")
    opened = command("open", "Verify and emit one canonical trajectory snapshot; never launch a dashboard")
    opened.add_argument("entry_id")
    opened.add_argument("--expected-revision", "--revision", dest="expected_revision")
    opened.add_argument("--include-raw", action="store_true", help="Include preserved raw source data in the snapshot")
    tag = command("tag", "Set explicitly declared match metadata; no task or outcome is inferred")
    tag.add_argument("entry_id")
    for field in _MATCH_FIELDS:
        tag.add_argument("--" + field.replace("_", "-"))
    tag.add_argument("--clear-field", choices=_MATCH_FIELDS, action="append", default=[])
    forget = command("forget", "Remove selected catalog entries and their indexed text, never source files")
    forget.add_argument("entry_ids", nargs="*")
    forget.add_argument("--root-id")
    prune = command("prune", "Preview age-based removal of catalog entries and their indexed text")
    prune.add_argument("--before", required=True, metavar="TIMESTAMP", help="ISO 8601 cutoff with time zone, based on when entries were indexed")
    prune.add_argument("--root-id", help="Limit to one registered source root")
    prune.add_argument("--apply", metavar="PLAN", help="Apply the exact plan token returned by preview")
    removed = command("remove-root", "Remove a registered source selection and its catalog content")
    removed.add_argument("root_id")
    removed.add_argument("--keep-entries", action="store_true")
    command("clear", "Clear catalog content and indexed text; preserve native source files")
    relocate = command("relocate", "Validate an explicit relocation inside registered source scope")
    relocate.add_argument("entry_id")
    relocate.add_argument("new_source")
    relocate.add_argument("--expected-revision", "--revision", dest="expected_revision")
    exported = command("export-cohort", "Write a pinned cohort manifest without opening source paths")
    exported.add_argument("cohort_id")
    exported.add_argument("destination")
    cohort = command("cohort", "Create, inspect, compare, validate or import pinned cohorts")
    choices = cohort.add_subparsers(dest="cohort_command", metavar="ACTION")
    for name, description in (("create", "Save explicit membership or all matches of one bounded query"),
                              ("list", "List saved cohorts"), ("show", "Show one saved cohort"),
                              ("compare", "Measure matched recorded trials within one pinned cohort"),
                              ("measure", "Summarize all matched pairs in one pinned cohort"),
                              ("validate", "Check pinned membership; optionally verify source receipts"),
                              ("import", "Import an inert manifest against explicitly selected roots")):
        child = choices.add_parser(name, help=description, description=description)
        _common(child)
        if name == "create":
            child.add_argument("name")
            child.add_argument("--member", action="append", metavar="ENTRY_ID=REVISION")
            child.add_argument("--query")
            child.add_argument("--match-field", choices=_MATCH_FIELDS, action="append", dest="match_fields")
            _filters(child)
        elif name in {"show", "validate"}:
            child.add_argument("cohort_id")
            if name == "validate":
                child.add_argument("--verify-sources", action="store_true")
        elif name in {"compare", "measure"}:
            child.add_argument("cohort_id")
            child.add_argument("--baseline", required=True)
            child.add_argument("--candidate", required=True)
            if name == "compare":
                child.add_argument("--offset", type=int, default=0)
                child.add_argument("--limit", type=int, default=10)
            else:
                child.add_argument("--resample-tasks", action="store_true",
                                   help="Compute empirical median intervals from whole task groups")
        elif name == "import":
            child.add_argument("manifest")
            child.add_argument("--root", action="append", required=True, dest="import_roots")
    return parser


def _prepare(args: argparse.Namespace) -> dict[str, Any]:
    command = args.command
    if command is None:
        raise _UsageError("Choose a command; use --help for usage.")
    if not args.db:
        raise _UsageError("An explicit --db PATH is required.")
    if command in {"search"} or command == "cohort" and args.cohort_command == "create":
        options: dict[str, Any] = {"filters": _search_filters(args)}
        if command == "search":
            options.update(limit=args.limit, cursor=args.cursor, include_stale=args.include_stale)
        else:
            if args.member and args.query is not None:
                raise _UsageError("Choose explicit --member revisions or --query, not both.")
            members = None
            if args.member:
                members = []
                for item in args.member:
                    identifier, separator, revision = item.partition("=")
                    if not separator or not identifier or not revision:
                        raise _UsageError("Each --member must use ENTRY_ID=REVISION.")
                    members.append({"entry_id": identifier, "revision": revision})
            if not members and args.query is None:
                raise _UsageError("Cohort creation requires --member revisions or an explicit --query.")
            options.update(entry_revisions=members, query=args.query, match_fields=args.match_fields)
        return options
    if command == "refresh":
        limits = _json_object(args.limits_json, "limits") if args.limits_json is not None else {}
        for field in ("max_files", "max_directories", "max_depth", "max_total_bytes", "max_text_bytes", "max_chunk_bytes", "max_db_bytes"):
            value = getattr(args, field)
            if value is not None:
                if field in limits:
                    raise _UsageError("Specify each limit either as an option or in --limits-json.")
                limits[field] = value
        return {"root_ids": args.root_ids, "verify_content": True, "limits": limits or None}
    if command == "tag":
        metadata = {field: getattr(args, field) for field in _MATCH_FIELDS if getattr(args, field) is not None}
        for field in args.clear_field:
            if field in metadata:
                raise _UsageError("A tag cannot be set and cleared in the same command.")
            metadata[field] = None
        if not metadata:
            raise _UsageError("Tag requires at least one match metadata option or --clear-field.")
        return metadata
    if command == "forget" and (bool(args.entry_ids) == bool(args.root_id)):
        raise _UsageError("Forget requires entry IDs or one --root-id, not both.")
    if command == "cohort" and args.cohort_command is None:
        raise _UsageError("Choose a cohort action; use cohort --help for usage.")
    return {}


def _dispatch(library: Any, args: argparse.Namespace, options: dict[str, Any]) -> Any:
    command = args.command
    if command in {"init", "info"}:
        return library.info()
    if command == "roots":
        return library.list_roots()
    if command == "add-root":
        return library.add_root(args.path, recursive=args.recursive, label=args.label,
                                index_text=args.index_text, include_family=args.include_family)
    if command == "add-files":
        return library.add_files(args.paths, label=args.label, index_text=args.index_text, include_family=args.include_family)
    if command == "refresh":
        return library.refresh(**options)
    if command == "search":
        return library.search(args.query, **options)
    if command == "show":
        return library.get(args.entry_id)
    if command == "open":
        run = library.open(args.entry_id, expected_revision=args.expected_revision)
        return run.to_dict(include_raw=args.include_raw)
    if command == "tag":
        return library.set_match_metadata(args.entry_id, **options)
    if command == "forget":
        return library.forget(args.entry_ids or None, root_id=args.root_id)
    if command == "prune":
        return library.prune_index(args.before, root_id=args.root_id, expected_plan=args.apply)
    if command == "remove-root":
        return library.remove_root(args.root_id, forget=not args.keep_entries)
    if command == "clear":
        return library.clear()
    if command == "relocate":
        return library.relocate(args.entry_id, args.new_source, expected_revision=args.expected_revision)
    if command == "export-cohort":
        return {"path": str(library.export_cohort(args.cohort_id, args.destination))}
    if command == "cohort":
        action = args.cohort_command
        if action == "create":
            return library.save_cohort(args.name, **options)
        if action == "list":
            return library.list_cohorts()
        if action == "show":
            return library.get_cohort(args.cohort_id)
        if action == "compare":
            return library.compare_trials(args.cohort_id, baseline=args.baseline, candidate=args.candidate,
                                          offset=args.offset, limit=args.limit)
        if action == "measure":
            return library.measure_trial_group(args.cohort_id, baseline=args.baseline, candidate=args.candidate,
                                               resample_tasks=args.resample_tasks)
        if action == "validate":
            return library.validate_cohort(args.cohort_id, verify_sources=args.verify_sources)
        if action == "import":
            return library.import_cohort(args.manifest, roots=args.import_roots)
    raise _UsageError("Unsupported command; use --help for usage.")


def _emit(command: str | None, *, data: Any = None, error: dict[str, str] | None = None) -> None:
    result = {"type": CLI_TYPE, "schema_version": CLI_SCHEMA_VERSION, "ok": error is None, "command": command}
    result.update({"data": data} if error is None else {"error": error})
    stream = sys.stdout if error is None else sys.stderr
    from .._fileio import json_text

    document = json_text(result, allow_nan=False)
    encoding = getattr(stream, "encoding", None)
    if encoding:
        try:
            document.encode(encoding)
        except UnicodeEncodeError:
            # Redirected Windows streams may use a legacy code page. ASCII
            # escapes preserve exact JSON strings without changing stdout's
            # process-wide encoding or failing a multilingual search.
            document = json.dumps(result, ensure_ascii=True, allow_nan=False, indent=2)
    print(document, file=stream)


def main(argv: Sequence[str] | None = None) -> int:
    args = None
    try:
        args = build_parser().parse_args(argv)
        if args.version:
            from .. import __version__

            _emit("version", data={"package": "agent-trajviz", "version": __version__})
            return 0
        options = _prepare(args)
        from . import SessionLibrary

        with SessionLibrary(args.db, create=args.command == "init") as library:
            data = _dispatch(library, args, options)
        _emit(args.command if args.command != "cohort" else "cohort " + args.cohort_command, data=data)
        return 0
    except _UsageError as error:
        _emit(getattr(args, "command", None), error={"code": "usage_error", "message": str(error)})
        return 2
    except (ValueError, TypeError) as error:
        # Core validation errors expose deliberate safe messages only through
        # LibraryError. Unexpected internals must not echo indexed content.
        from . import LibraryError

        if isinstance(error, LibraryError):
            _emit(getattr(args, "command", None), error={"code": str(error.code), "message": str(error)})
            return 1
        else:
            _emit(getattr(args, "command", None), error={"code": "invalid_argument", "message": "Invalid library operation arguments."})
        return 2
    except Exception as error:
        from . import LibraryError

        if isinstance(error, LibraryError):
            _emit(getattr(args, "command", None), error={"code": str(error.code), "message": str(error)})
        elif isinstance(error, OSError):
            _emit(getattr(args, "command", None), error={"code": "filesystem_error", "message": "The library operation could not access its selected files."})
        else:
            _emit(getattr(args, "command", None), error={"code": "operation_failed", "message": "The library operation failed."})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
