"""Raw Data tab presenter."""

from __future__ import annotations

import json


def raw_json_text(raw: dict) -> str:
    """Return complete JSON or an explicit valid-JSON bounded preview envelope."""
    raw_str = json.dumps(raw, indent=2, ensure_ascii=False, default=str)
    if len(raw_str) > 500_000:
        # Never present a cut JSON object as a complete, reloadable recording.
        # The preview is a literal string and cannot be mistaken for steps.
        raw_str = json.dumps({
            "preview_only": True,
            "original_characters": len(raw_str),
            "note": "Preview only. Use Download complete trajectory JSON for every normalized step and preserved source data. Keep the source file for its original bytes.",
            "preview": raw_str[:80_000],
        }, indent=2, ensure_ascii=False)
    return raw_str
