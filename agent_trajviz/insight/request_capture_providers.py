"""Offline adapters for saved Responses and Messages JSON body pairs."""

from __future__ import annotations

from http import HTTPStatus
import json

from .request_capture import (
    _OPTIONAL, _SCHEMA_NAME_KEYWORDS, _TRANSPORT_KEYS, OPENAI_RESPONSES,
    _check, _credential_text, _identifier, _transport_name,
)

_PAIR_KEYS = {"request_id", "canonical_position", "request", "response"}
_PAIR_OPTIONAL = _OPTIONAL - {"model", "provider", "response"}
_PROVIDER_TRANSPORT_KEYS = _TRANSPORT_KEYS | {"header", "responseheaders", "requesturl", "responseurl"}
_RECORDING_TRANSPORT_KEYS = _PROVIDER_TRANSPORT_KEYS | {
    "apibase", "bearertoken", "configpath", "configurationpath", "extraheaders", "privatekey",
    "proxyauthorization", "refreshtoken", "setcookie",
}
_RECORDING_SCHEMA_PATHS = {
    ("request", "tools", "[]", "parameters"), ("request", "tools", "[]", "input_schema"),
    ("request", "text", "format", "schema"), ("request", "output_config", "format", "schema"),
}
_SCHEMA_CHILD_KEYWORDS = {
    "additionalItems", "additionalProperties", "allOf", "anyOf", "contains", "else", "if", "items",
    "not", "oneOf", "prefixItems", "propertyNames", "then", "unevaluatedItems", "unevaluatedProperties",
}
_SCHEMA_TYPES = ("array", "boolean", "integer", "null", "number", "object", "string")
_NO_COMPLETED_HTTP_BODY = {HTTPStatus.ACCEPTED, HTTPStatus.NO_CONTENT, HTTPStatus.RESET_CONTENT,
                           HTTPStatus.PARTIAL_CONTENT}
_OPENAI_SETTINGS = {
    "model", "background", "include", "max_output_tokens", "max_tool_calls", "parallel_tool_calls", "previous_response_id",
    "prompt_cache_key", "prompt_cache_retention", "reasoning", "service_tier", "store", "stream", "stream_options",
    "temperature", "text", "tool_choice", "top_logprobs", "top_p", "truncation",
}
_ANTHROPIC_SETTINGS = {
    "model", "max_tokens", "cache_control", "inference_geo", "output_config", "previous_message_id", "service_tier",
    "stop_sequences", "stream", "temperature", "thinking", "tool_choice", "top_k", "top_p",
}
_BOOLEAN_SETTINGS = {"background", "parallel_tool_calls", "store", "stream"}
_INTEGER_SETTINGS = {"max_output_tokens", "max_tokens", "max_tool_calls", "top_k", "top_logprobs"}
_NUMBER_SETTINGS = {"temperature", "top_p"}
_LIST_SETTINGS = {"include", "stop_sequences"}
_OBJECT_SETTINGS = {"cache_control", "output_config", "reasoning", "stream_options", "text", "thinking"}
_IDENTIFIER_SETTINGS = {"model", "previous_message_id", "previous_response_id"}


def _guard_transport_keys(value: dict, forbidden: frozenset[str] = _PROVIDER_TRANSPORT_KEYS) -> None:
    _check(not any(_transport_name(name, forbidden) for name in value), "transport_metadata_not_allowed")


def _guard_argument_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result = dict(pairs)
    _check(len(result) == len(pairs), "invalid_provider_capture_shape")
    _guard_transport_keys(result, _RECORDING_TRANSPORT_KEYS)
    return result


def _declaration_without_value(value) -> bool:
    """Allow a typed schema declaration to name a field without carrying its value."""
    if type(value) is bool:
        return True
    return (isinstance(value, dict) and value.get("type") in _SCHEMA_TYPES
            and all((name == "type")
                    or (name in {"title", "description"} and isinstance(item, str) and not _credential_text(item))
                    or (name in {"deprecated", "readOnly", "writeOnly"} and type(item) is bool)
                    for name, item in value.items()))


def _guard_recording_transport(value, *, path=(), schema=False, schema_names=False) -> None:
    schema = schema or path in _RECORDING_SCHEMA_PATHS
    if isinstance(value, dict):
        if schema_names:
            _check(all(not _transport_name(name, _RECORDING_TRANSPORT_KEYS) or _declaration_without_value(item)
                       for name, item in value.items()), "transport_metadata_not_allowed")
        else:
            _guard_transport_keys(value, _RECORDING_TRANSPORT_KEYS)
        arguments = value.get("arguments")
        if value.get("type") == "function_call" and isinstance(arguments, str):
            decoded = json.loads(arguments, object_pairs_hook=_guard_argument_object)
            _check(isinstance(decoded, dict), "invalid_provider_capture_shape")
        for name, child in value.items():
            _guard_recording_transport(
                child, path=(*path, name), schema=schema_names or (schema and name in _SCHEMA_CHILD_KEYWORDS),
                schema_names=schema and name in _SCHEMA_NAME_KEYWORDS and isinstance(child, dict),
            )
    elif isinstance(value, list):
        for child in value:
            _guard_recording_transport(child, path=(*path, "[]"), schema=schema)


def _check_observed_exchange(row: dict, *, openai: bool) -> None:
    http_status = row["status_code"]
    _check(type(http_status) is int and 200 <= http_status < 300 and http_status not in _NO_COMPLETED_HTTP_BODY,
           "unsuccessful_provider_exchange")
    _guard_recording_transport(row)
    request, response = row["request"], row["response"]
    _check(isinstance(request, dict) and isinstance(response, dict), "invalid_provider_capture_shape")
    _check(request.get("stream") is not True and request.get("background") is not True
           and (not openai or response.get("background") is not True), "unsupported_provider_exchange")
    if openai:
        complete = (response.get("status") == "completed" and response.get("incomplete_details") is None
                    and all(item.get("status") not in ("in_progress", "queued", "incomplete")
                            for item in _objects(response.get("output"))))
    else:
        complete = _identifier(response.get("stop_reason"))
    _check(complete and response.get("error") is None, "unsuccessful_provider_exchange")


def _shape(value, required=(), optional=()) -> dict:
    _check(isinstance(value, dict), "invalid_provider_capture_shape")
    _guard_transport_keys(value)
    keys = set(value)
    _check(set(required) <= keys and keys <= set(required) | set(optional), "unsupported_provider_capture_fields")
    return value


def _objects(value) -> list[dict]:
    _check(isinstance(value, list) and all(isinstance(item, dict) for item in value), "invalid_provider_capture_shape")
    return value


def _optional_identifiers(value: dict, *keys: str) -> None:
    _check(all(value.get(key) is None or _identifier(value[key]) for key in keys), "invalid_provider_capture_shape")


def _cache_control(value) -> None:
    _check(value is None or isinstance(value, dict), "invalid_provider_capture_shape")
    _settings_transport(value)


def _settings_transport(value, path=()) -> None:
    if isinstance(value, dict):
        _guard_transport_keys(value)
        for key, child in value.items():
            if key != "schema" or path not in {("text", "format"), ("output_config", "format")}:
                _settings_transport(child, (*path, key))
    elif isinstance(value, list):
        for child in value:
            _settings_transport(child, path)


def _settings(request: dict, names: set[str]) -> dict:
    result = {key: value for key, value in request.items() if key in names}
    for key, value in result.items():
        if value is None and key not in {"model", "max_tokens"}:
            continue
        if key in _BOOLEAN_SETTINGS:
            valid = type(value) is bool
        elif key in _INTEGER_SETTINGS:
            valid = type(value) is int and value >= 0
        elif key in _NUMBER_SETTINGS:
            valid = type(value) in (float, int)
        elif key in _LIST_SETTINGS:
            valid = isinstance(value, list) and all(isinstance(item, str) for item in value)
        elif key in _OBJECT_SETTINGS:
            valid = isinstance(value, dict)
        elif key in _IDENTIFIER_SETTINGS:
            valid = _identifier(value)
        elif key == "tool_choice":
            valid = isinstance(value, (str, dict))
        else:
            valid = isinstance(value, str)
        _check(valid, "invalid_provider_capture_shape")
        _settings_transport(value, (key,))
    return result


def _text_blocks(value, *, openai: bool) -> None:
    if isinstance(value, str):
        return
    for block in _objects(value):
        if not openai:
            _shape(block, {"type", "text"}, {"cache_control", "citations"})
            _check(block["type"] == "text" and isinstance(block["text"], str), "unsupported_provider_content")
            _cache_control(block.get("cache_control"))
            if block.get("citations") is not None:
                _settings_transport(_objects(block["citations"]))
        elif block.get("type") == "refusal":
            _shape(block, {"type", "refusal"})
            _check(isinstance(block["refusal"], str), "invalid_provider_capture_shape")
        else:
            _shape(block, {"type", "text"}, {"annotations", "logprobs"})
            _check(block["type"] in ("input_text", "output_text") and isinstance(block["text"], str),
                   "unsupported_provider_content")
            for key in ("annotations", "logprobs"):
                if block.get(key) is not None:
                    _settings_transport(_objects(block[key]))


def _responses_input(value) -> list[dict]:
    if isinstance(value, str):
        return [{"role": "user", "content": value}]
    for item in _objects(value):
        kind = item.get("type", "message")
        if kind == "message":
            _shape(item, {"role", "content"}, {"type", "id", "status", "phase"})
            _check(item["role"] in ("developer", "system", "user", "assistant"), "unsupported_provider_content")
            _optional_identifiers(item, "id", "status", "phase")
            _text_blocks(item["content"], openai=True)
        elif kind == "function_call":
            _shape(item, {"type", "call_id", "name", "arguments"}, {"id", "status"})
            _check(_identifier(item["name"]) and _identifier(item["call_id"]) and isinstance(item["arguments"], str),
                   "invalid_provider_capture_shape")
            _optional_identifiers(item, "id", "status")
        elif kind == "function_call_output":
            _shape(item, {"type", "call_id", "output"}, {"id", "status"})
            _check(_identifier(item["call_id"]), "invalid_provider_capture_shape")
            _optional_identifiers(item, "id", "status")
            _text_blocks(item["output"], openai=True)
        else:
            _guard_transport_keys(item)
            _check(False, "unsupported_provider_content")
    return value


def _messages_input(value) -> list[dict]:
    for message in _objects(value):
        _shape(message, {"role", "content"})
        _check(message["role"] in ("user", "assistant"), "unsupported_provider_content")
        content = message["content"]
        if isinstance(content, str):
            continue
        for block in _objects(content):
            kind = block.get("type")
            if kind == "tool_use":
                _shape(block, {"type", "id", "name", "input"}, {"cache_control"})
                _check(_identifier(block["id"]) and _identifier(block["name"]) and isinstance(block["input"], dict),
                       "invalid_provider_capture_shape")
            elif kind == "tool_result":
                _shape(block, {"type", "tool_use_id"}, {"content", "is_error", "cache_control"})
                _check(_identifier(block["tool_use_id"]) and type(block.get("is_error", False)) is bool,
                       "invalid_provider_capture_shape")
                if "content" in block:
                    _text_blocks(block["content"], openai=False)
            else:
                _text_blocks([block], openai=False)
            _cache_control(block.get("cache_control"))
    return value


def _tools(value, *, openai: bool) -> list[dict]:
    for tool in _objects(value):
        if openai:
            _shape(tool, {"type", "name"}, {"description", "parameters", "strict"})
            schema = tool.get("parameters")
            _check(tool["type"] == "function" and (schema is None or isinstance(schema, dict)),
                   "unsupported_provider_tool")
        else:
            _shape(tool, {"name", "input_schema"}, {"type", "description", "cache_control", "strict", "input_examples"})
            _check(tool.get("type", "custom") == "custom" and isinstance(tool["input_schema"], dict),
                   "unsupported_provider_tool")
            _cache_control(tool.get("cache_control"))
            if "input_examples" in tool:
                _objects(tool["input_examples"])
        _check(_identifier(tool["name"]) and (tool.get("description") is None or isinstance(tool["description"], str))
               and (tool.get("strict") is None or type(tool["strict"]) is bool), "invalid_provider_capture_shape")
    return value


def _response(value, *, openai: bool) -> dict:
    _check(isinstance(value, dict), "invalid_provider_capture_shape")
    _guard_transport_keys(value)
    _check(_identifier(value.get("id")), "invalid_provider_capture_shape")
    if openai:
        _check(value.get("object") == "response", "invalid_provider_capture_shape")
        _objects(value.get("output"))
        details = value.get("incomplete_details")
        reason = None if details is None else _shape(details, optional={"reason"}).get("reason")
        status = value.get("status")
    else:
        _check(value.get("type") == "message" and value.get("role") == "assistant", "invalid_provider_capture_shape")
        _objects(value.get("content"))
        reason = value.get("stop_reason")
        status = None
    result = {"response_id": value["id"]}
    if status is not None:
        _check(_identifier(status), "invalid_provider_capture_shape")
        result["status"] = status
    if reason is not None:
        _check(_identifier(reason), "invalid_provider_capture_shape")
        result["finish_reason"] = reason
    return result


def _request(value, *, openai: bool, redacted: list[str]) -> dict:
    system_key, messages_key = ("instructions", "input") if openai else ("system", "messages")
    settings = _OPENAI_SETTINGS if openai else _ANTHROPIC_SETTINGS
    required = {"model"} if openai else {"model", "max_tokens"}
    value = _shape(value, required, settings | {system_key, messages_key, "tools"})
    if not openai:
        _check(messages_key in value or "messages" in redacted, "invalid_provider_capture_shape")
    result = {"parameters": _settings(value, settings)}
    if system_key in value and (not openai or value[system_key] is not None):
        system = value[system_key]
        if openai:
            _check(isinstance(system, str), "unsupported_provider_content")
        else:
            _text_blocks(system, openai=False)
        result["system"] = system
    if messages_key in value and (not openai or value[messages_key] is not None):
        result["messages"] = (_responses_input if openai else _messages_input)(value[messages_key])
    if "tools" in value and (not openai or value["tools"] is not None):
        result["tools"] = _tools(value["tools"], openai=openai)
    return result


def normalize_provider_pairs(rows: list[dict], profile: str, *, record_http_exchanges: bool = False) -> list[dict]:
    """Project verified local body shapes into the existing request contract."""
    openai = profile == OPENAI_RESPONSES
    provider = "openai" if openai else "anthropic"
    response_ids: set[str] = set()
    responses_by_request: dict[str, str] = {}
    result = []
    for row in rows:
        _shape(row, _PAIR_KEYS | {"status_code"} if record_http_exchanges else _PAIR_KEYS, _PAIR_OPTIONAL)
        if record_http_exchanges:
            _check_observed_exchange(row, openai=openai)
        redacted = row.get("redacted_fields", [])
        _check(isinstance(redacted, list) and all(isinstance(name, str) for name in redacted), "invalid_provider_capture_shape")
        body = _request(row["request"], openai=openai, redacted=redacted)
        response = _response(row["response"], openai=openai)
        identifier = response["response_id"]
        _check(identifier not in response_ids, "duplicate_response_id")
        response_ids.add(identifier)
        if record_http_exchanges:
            request_id = row["request_id"]
            predecessor = row.get("previous_request_id")
            _check(_identifier(request_id) and (predecessor is None or _identifier(predecessor)))
            upstream = body["parameters"].get("previous_response_id") if openai else None
            if upstream is not None and predecessor in responses_by_request:
                _check(upstream == responses_by_request[predecessor], "provider_request_predecessor_mismatch")
            responses_by_request[request_id] = identifier
            response["status_code"] = row["status_code"]
        normalized = {key: value for key, value in row.items() if key not in {"request", "response", "status_code"}}
        normalized.update(body=body, provider=provider, model=body["parameters"]["model"], response=response)
        result.append(normalized)
    return result
