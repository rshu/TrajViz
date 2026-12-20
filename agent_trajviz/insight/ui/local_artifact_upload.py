"""Use Gradio’s native File control with locally selected uploads."""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
from gradio.context import LocalContext
from gradio_client.utils import is_http_url_like


def is_client_upload(value: object) -> bool:
    """Whether Gradio's upload route stored this path for the running app.

    Unlaunched, as when mounted, Gradio lets any file input copy a forged
    server path into the upload folder, so being inside it is not enough.
    """
    uploads = getattr(LocalContext.blocks.get(None), "upload_file_set", None)
    if not isinstance(value, (str, Path)) or not isinstance(uploads, set):
        return False
    if str(value) in uploads:
        return True
    path = os.path.abspath(value)
    return any(os.path.abspath(upload) == path for upload in uploads.copy())


def is_verified_upload(value: object, session_hash: str | None) -> bool:
    """Validate an uploaded path under the upload cache and active app upload set."""
    if not isinstance(value, (str, Path)):
        return False
    if session_hash is None:
        return True
    path = Path(value)
    if path.is_symlink() or not path.resolve().is_relative_to(Path(gr.utils.get_upload_folder()).resolve()):
        return False
    return LocalContext.blocks.get(None) is None or is_client_upload(value)


def _require_local_upload(value: str | Path | None) -> None:
    # Gradio resolves FileData before invoking the callback, and skips its own
    # uploaded-file check until launch(), which a mounted app never calls.
    # Refuse anything the upload route did not store, before copying it.
    if value is not None and (is_http_url_like(str(value)) or not is_client_upload(value)
                              or not gr.utils.is_in_or_equal(value, gr.utils.get_upload_folder())):
        raise gr.Error("Choose a local file to preview.")


class LocalArtifactUpload(gr.File):
    """Native File frontend with local uploads only."""

    is_template = True

    @classmethod
    def get_component_class_id(cls) -> str:
        return gr.File.get_component_class_id()

    @staticmethod
    def _require_local(value: str | Path | None) -> None:
        _require_local_upload(value)

    def move_resource_to_block_cache(self, url_or_file_path: str | Path | None) -> str | None:
        self._require_local(url_or_file_path)
        return super().move_resource_to_block_cache(url_or_file_path)

    async def async_move_resource_to_block_cache(self, url_or_file_path: str | Path | None) -> str | None:
        self._require_local(url_or_file_path)
        return await super().async_move_resource_to_block_cache(url_or_file_path)


class LocalUploadButton(gr.UploadButton):
    """Native UploadButton frontend with local uploads only."""

    is_template = True

    @classmethod
    def get_component_class_id(cls) -> str:
        return gr.UploadButton.get_component_class_id()

    def move_resource_to_block_cache(self, url_or_file_path: str | Path | None) -> str | None:
        _require_local_upload(url_or_file_path)
        return super().move_resource_to_block_cache(url_or_file_path)

    async def async_move_resource_to_block_cache(self, url_or_file_path: str | Path | None) -> str | None:
        _require_local_upload(url_or_file_path)
        return await super().async_move_resource_to_block_cache(url_or_file_path)
