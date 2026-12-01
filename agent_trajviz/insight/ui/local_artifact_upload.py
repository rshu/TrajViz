"""Use Gradio’s native File control with locally selected uploads."""

from __future__ import annotations

from pathlib import Path

import gradio as gr
from gradio_client.utils import is_http_url_like


class LocalArtifactUpload(gr.File):
    """Native File frontend with local uploads only."""

    is_template = True

    @classmethod
    def get_component_class_id(cls) -> str:
        return gr.File.get_component_class_id()

    @staticmethod
    def _require_local(value: str | Path | None) -> None:
        # Gradio resolves FileData before invoking the preview callback.
        if value is not None and is_http_url_like(str(value)):
            raise gr.Error("Choose a local file to preview.")

    def move_resource_to_block_cache(self, url_or_file_path: str | Path | None) -> str | None:
        self._require_local(url_or_file_path)
        return super().move_resource_to_block_cache(url_or_file_path)

    async def async_move_resource_to_block_cache(self, url_or_file_path: str | Path | None) -> str | None:
        self._require_local(url_or_file_path)
        return await super().async_move_resource_to_block_cache(url_or_file_path)
