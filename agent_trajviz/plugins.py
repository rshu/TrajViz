"""Formats of your own, and the plugins installed packages declare.

A format TrajViz does not read becomes loadable by registering how to parse
it into steps (see :meth:`~agent_trajviz.Trajectory.from_steps` for the step
layout):

    >>> import agent_trajviz as tv
    >>> tv.register_format(tv.Format(
    ...     key="myagent", label="My Agent",
    ...     detect=lambda doc: isinstance(doc, dict) and doc.get("agent") == "myagent",
    ...     parse=lambda doc: [{"role": t["role"], "parts": [{"type": "text", "text": t["text"]}]}
    ...                        for t in doc["turns"]],
    ... ))
    >>> tv.load("run.json").format_label
    'My Agent'

Give message text as ``parts`` of type ``"text"``; each step's
``text_preview`` is derived from them. Text supplied only as
``text_preview`` is shown in views but is not offered for review extracts.

A package can do the same for everyone who installs it by declaring a hook
in the ``agent_trajviz.plugins`` entry-point group; :func:`load_plugins` runs
the hooks, and the ``agent-trajviz`` command runs them on start::

    [project.entry-points."agent_trajviz.plugins"]
    myagent = "myagent_trajviz:register"    # a function taking no arguments
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, cast

from ._json_contracts import copy_json
from .errors import PluginError
from .insight.loaders import FORMAT_LABELS

if TYPE_CHECKING:
    from importlib.metadata import EntryPoints

#: The entry-point group :func:`load_plugins` reads.
PLUGIN_GROUP = "agent_trajviz.plugins"

#: Version of the format parser callback contract. This is independent of the
#: TrajViz package version and of a format implementation's declared revision.
ADAPTER_API_VERSION = 1

_DECLARATION_MAX_DEPTH = 32
_DECLARATION_MAX_ITEMS = 10_000
_DECLARATION_MAX_BYTES = 1_048_576

_KEY = re.compile(r"[a-z0-9][a-z0-9_.-]*")
_BUILT_IN = frozenset(FORMAT_LABELS)
# Format id -> display name for every format; agent_trajviz.FORMATS is a
# read-only view of it, so a registered format appears there at once.
_LABELS: dict[str, str] = dict(FORMAT_LABELS)
_CUSTOM: dict[str, Format] = {}
_LOADED: list[str] = []


def _copy_declarations(value: Mapping[str, Any], *, name: str) -> dict[str, Any]:
    """Copy bounded finite JSON data without interpreting paths or declarations.

    Call this again when accepting a parser result: a frozen dataclass does not
    make the dictionaries and lists it contains recursively immutable.
    """
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping of JSON data")
    return cast("dict[str, Any]", copy_json(
        value, name=name, max_depth=_DECLARATION_MAX_DEPTH,
        max_nodes=_DECLARATION_MAX_ITEMS, max_bytes=_DECLARATION_MAX_BYTES,
    ))


@dataclass(frozen=True)
class ParseResult:
    """An optional richer return value from a registered format's parser.

    ``steps`` takes the same iterable of partial step mappings as a legacy
    parser return. TrajViz consumes that iterable once when loading the run.
    ``metadata`` and ``provenance`` are inert declarations, copied as finite
    JSON data. They do not grant filesystem access, assert verified evidence,
    or override TrajViz's own source identity and import accounting.

    Each declaration mapping permits up to 32 nesting levels, 10,000 JSON
    items and 1 MiB of encoded JSON. Tuples become JSON arrays. The wrapper
    is frozen, but nested mappings and lists are ordinary copied data; keep
    them read-only after returning the result. Loading takes a fresh snapshot.
    """

    steps: Iterable[Mapping[str, Any]]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.steps, Iterable) or isinstance(self.steps, (str, bytes, Mapping)):
            raise TypeError("ParseResult steps must be an iterable of step mappings")
        object.__setattr__(self, "metadata", _copy_declarations(self.metadata, name="metadata"))
        object.__setattr__(self, "provenance", _copy_declarations(self.provenance, name="provenance"))


@dataclass(frozen=True)
class Format:
    """A trajectory format of your own: how to recognize a file and parse it into steps.

    Both callables receive the file's parsed JSON: the document, or for JSON
    Lines the list of records. ``parse`` returns the steps, mappings as
    :meth:`~agent_trajviz.Trajectory.from_steps` takes them, or :class:`ParseResult`
    to retain inert metadata and provenance declarations. ``detect`` returns
    True for a file of this format; without it the format is used only when
    :func:`~agent_trajviz.load` is asked for it by ``format=key``. Detection
    runs only for files no built-in format recognizes, in registration order.
    """

    #: Format id, as in :attr:`Trajectory.format` and ``load(..., format=key)``:
    #: lowercase letters, digits, ``_``, ``.`` and ``-``.
    key: str
    #: Display name, as in :attr:`Trajectory.format_label`.
    label: str
    parse: Callable[[Any], Iterable[Mapping[str, Any]] | ParseResult]
    detect: Callable[[Any], bool] | None = None
    #: Parser callback contract version; unsupported versions are rejected at registration.
    adapter_api_version: int = ADAPTER_API_VERSION
    #: Revision declared by this implementation; None means it is not supplied.
    adapter_version: str | None = None
    #: Source dialect supported by this implementation, when declared.
    dialect: str | None = None
    #: Declared implementation capabilities, not observed fields or permissions.
    capabilities: tuple[str, ...] = ()


def _validate_adapter_contract(fmt: Format) -> None:
    if type(fmt.adapter_api_version) is not int or fmt.adapter_api_version != ADAPTER_API_VERSION:
        raise ValueError(f"unsupported adapter_api_version {fmt.adapter_api_version!r} (expected {ADAPTER_API_VERSION})")
    if not callable(fmt.parse):
        raise TypeError("format parse must be callable")
    if fmt.detect is not None and not callable(fmt.detect):
        raise TypeError("format detect must be callable or None")
    for key in ("adapter_version", "dialect"):
        value = getattr(fmt, key)
        if value is not None and (
            not isinstance(value, str) or not value.strip() or value != value.strip()
            or len(value) > 128 or any(ord(char) < 32 or ord(char) == 127 for char in value)
        ):
            raise ValueError(f"format {key} must be None or 1–128 printable characters without surrounding whitespace")
    if not isinstance(fmt.capabilities, tuple):
        raise TypeError("format capabilities must be a tuple of names")
    if len(fmt.capabilities) > 64 or any(
        not isinstance(name, str) or len(name) > 64 or not _KEY.fullmatch(name)
        for name in fmt.capabilities
    ):
        raise ValueError("format capabilities must contain up to 64 names of 1–64 lowercase letters, digits, '_', '.' or '-'")
    if len(set(fmt.capabilities)) != len(fmt.capabilities):
        raise ValueError("format capabilities must not repeat a name")


def register_format(fmt: Format, *, replace: bool = False) -> None:
    """Make :func:`~agent_trajviz.load` read *fmt*, and list it in :data:`~agent_trajviz.FORMATS`.

    Raises :class:`ValueError` for a key that is malformed or built in, or
    already registered (pass ``replace=True`` to replace your own).
    """
    if not isinstance(fmt, Format):
        raise TypeError(f"expected an agent_trajviz.Format, got {type(fmt).__name__}")
    _validate_adapter_contract(fmt)
    if not isinstance(fmt.key, str) or not _KEY.fullmatch(fmt.key) or fmt.key == "unknown":
        raise ValueError(f"invalid format key {fmt.key!r}: use lowercase letters, digits, '_', '.' and '-'")
    if fmt.key in _BUILT_IN:
        raise ValueError(f"{fmt.key!r} is a built-in format")
    if fmt.key in _CUSTOM and not replace:
        raise ValueError(f"format {fmt.key!r} is already registered; pass replace=True to replace it")
    _CUSTOM[fmt.key] = fmt
    _LABELS[fmt.key] = fmt.label


def format_label(key: str) -> str:
    """Display name of format *key* (built in or registered); the key itself when unknown."""
    return _LABELS.get(key, key)


def registered_format(key: str | None) -> Format | None:
    """The registered (not built-in) format *key*, or ``None``."""
    return _CUSTOM.get(key) if key else None


def registered_formats() -> list[Format]:
    """The registered formats, in registration order."""
    return list(_CUSTOM.values())


def entry_points(*, group: str) -> EntryPoints:
    """The installed entry points of *group* (``importlib.metadata`` is imported only when needed)."""
    from importlib.metadata import entry_points as installed

    return installed(group=group)


def load_plugins() -> list[str]:
    """Run the hook of every installed plugin, once; returns the names of all loaded so far.

    A plugin is an entry point in the ``agent_trajviz.plugins`` group naming a
    function that takes no arguments (it typically calls
    :func:`register_format` or :func:`~agent_trajviz.register_view`). Raises
    :class:`~agent_trajviz.PluginError` naming a plugin whose hook fails.
    """
    for ep in entry_points(group=PLUGIN_GROUP):
        if ep.name in _LOADED:
            continue
        try:
            ep.load()()
        except Exception as exc:
            raise PluginError(f"plugin {ep.name!r} ({ep.value}) failed: {type(exc).__name__}: {exc}") from exc
        _LOADED.append(ep.name)
    return list(_LOADED)
