"""A private local catalog of explicitly selected coding-agent recordings.

The catalog uses Python's SQLite module. Sources are read only on explicit
refresh/open actions. Visible message text is persisted only when enabled for
the registered source; source recordings are never modified.
"""
from ._models import (
    CohortManifest, IndexReport, LibraryEntry, LibraryError, SearchPage,
    library_schema, library_schemas,
)
from ._index import SessionLibrary

__all__ = ["SessionLibrary", "LibraryError", "LibraryEntry", "IndexReport", "SearchPage",
           "CohortManifest", "library_schema", "library_schemas"]
