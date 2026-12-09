"""m2 gate: normalize/denormalize produce valid OpenAI shape on every divergence."""

from __future__ import annotations

import json

import pytest

from glm_toolbridge import (
    OpenAIChatCompletion,
    denormalize_request,
    denormalize_tools,
    normalize_response,
)
from glm_toolbridge.errors import MalformedToolArguments, StreamAssemblyError


def _assert_valid_openai(result):
    """A normalized result must validate as the strict OpenAI completion model."""
    assert isinstance(result.completion, OpenAIChatCompletion)
    msg = result.completion.choices[0].message
    for call in msg.tool_calls or []:
        # arguments must be a JSON *string* that parses.
        assert isinstance(call.function.arguments, str)
        json.loads(call.function.arguments)


def test_arg_encoding_roundtrip(samples):
    fix = samples["arg_encoding"]
    result = normalize_response(fix["glm_response"])
    _assert_valid_openai(result)
    call = result.completion.tool_calls[0]
    assert call.function.name == fix["expected_first_call"]["name"]
    # Native object got encoded to a JSON string that round-trips to the data.
    assert json.loads(call.function.arguments) == {"path": "src/main.py", "max_lines": 200}


def test_parallel_calls_roundtrip(samples):
    fix = samples["parallel_calls"]
    result = normalize_response(fix["glm_response"])
    _assert_valid_openai(result)
    names = [c.function.name for c in result.completion.tool_calls]
    assert names == fix["expected_call_names"]
    # Each call gained the OpenAI scaffolding (id + type).
    for c in result.completion.tool_calls:
        assert c.id
        assert c.type == "function"
    assert result.completion.choices[0].finish_reason == fix["expected_finish_reason"]


def test_reasoning_interleave_roundtrip(samples):
    fix = samples["reasoning_interleave"]
    result = normalize_response(fix["glm_response"])
    _assert_valid_openai(result)
    msg = result.completion.choices[0].message
    assert msg.content is None  # forced null when tool_calls present
    assert msg.glm_reasoning is not None
    assert "config.yaml" in msg.glm_reasoning


def test_parallel_only_content_is_relocated_not_dropped():
    """fix-split-reasoning-parallel-content: when GLM sends a
    parallel_tool_calls-only envelope with non-null content (and no flat
    tool_calls array), the spilled prose must be relocated into
    _glm_reasoning — not silently dropped to None by normalize(), which
    computes has_calls from BOTH tool_calls and parallel_tool_calls."""
    glm_response = {
        "id": "chatcmpl-glm-parc-1",
        "object": "chat.completion",
        "model": "glm-5.2",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Let me list the directory and grep for the symbol.",
                    "parallel_tool_calls": [
                        {"function": {"name": "list_dir", "arguments": {"path": "."}}},
                        {"function": {"name": "grep",
                                      "arguments": {"pattern": "TODO", "path": "src"}}},
                    ],
                },
                "finish_reason": "stop",
            }
        ],
    }
    result = normalize_response(glm_response)
    _assert_valid_openai(result)
    msg = result.completion.choices[0].message
    # content forced null when calls present (OpenAI invariant)
    assert msg.content is None
    # the spilled prose was RELOCATED, not dropped
    assert msg.glm_reasoning is not None
    assert "list the directory" in msg.glm_reasoning
    # both parallel calls survived into the flat tool_calls array
    names = [c.function.name for c in result.completion.tool_calls]
    assert names == ["list_dir", "grep"]
    assert result.completion.choices[0].finish_reason == "tool_calls"


def test_streaming_assembly_roundtrip(samples):
    fix = samples["streaming_assembly"]
    result = normalize_response(fix["glm_stream_chunks"])  # list -> assemble
    _assert_valid_openai(result)
    call = result.completion.tool_calls[0]
    assert call.function.name == fix["expected_first_call"]["name"]
    assert call.function.arguments == fix["expected_first_call"]["arguments"]


def test_normalize_is_pure(samples):
    """normalize must not mutate its input."""
    import copy

    src = samples["arg_encoding"]["glm_response"]
    snapshot = copy.deepcopy(src)
    normalize_response(src)
    assert src == snapshot


def test_denormalize_tools(samples):
    tools = samples["openai_tool_definitions"]["tools"]
    lowered = denormalize_tools(tools)
    assert lowered[0]["function"]["name"] == "read_file"
    assert lowered[0]["function"]["description"] == "Read a file from disk"
    # The parameter-less tool got a default empty-object schema.
    assert lowered[1]["function"]["parameters"] == {"type": "object", "properties": {}}


def test_denormalize_request_only_touches_tools():
    req = {
        "model": "glm-5.2",
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "x"}}],
        "temperature": 0.2,
    }
    out = denormalize_request(req)
    assert out["model"] == "glm-5.2"
    assert out["temperature"] == 0.2
    assert out["messages"] == req["messages"]
    assert out["tools"][0]["function"]["parameters"] == {"type": "object", "properties": {}}


def test_full_roundtrip_glm_to_openai_back_to_glm(samples):
    """A GLM response normalized to OpenAI shape, then its calls re-lowered as
    tool definitions, must survive without losing the call name — proving the
    bidirectional mapping is total, not lossy."""
    result = normalize_response(samples["arg_encoding"]["glm_response"])
    name = result.completion.tool_calls[0].function.name
    # Treat the called function as a tool def and lower it again.
    relowered = denormalize_tools([{"type": "function", "function": {"name": name}}])
    assert relowered[0]["function"]["name"] == name


def test_malformed_arguments_raise_loudly():
    bad = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "f", "arguments": "{not json"},
                        }
                    ],
                }
            }
        ]
    }
    with pytest.raises(MalformedToolArguments):
        normalize_response(bad)


def test_empty_stream_raises():
    with pytest.raises(StreamAssemblyError):
        normalize_response([])


def test_unbalanced_stream_raises():
    chunks = [
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {"index": 0, "id": "c", "type": "function",
                             "function": {"name": "f", "arguments": "{\"a\":"}}
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
    ]
    with pytest.raises(StreamAssemblyError):
        normalize_response(chunks)


def test_passthrough_response_without_choices():
    """An error envelope with no choices passes through unchanged and validates
    fail-safe (no crash)."""
    from glm_toolbridge import normalize

    env = {"error": {"message": "rate limited"}}
    assert normalize(env) == env


def test_assemble_stream_coerces_native_object_fragment():
    """fix-assemble-stream-fragment-coercion: a streamed fragment whose
    function.arguments is a native JSON object (GLM's arg_encoding delta) must
    be coerced to a string and concatenated, not crash assemble_stream with a
    str+=dict TypeError. Mirrors normalize_delta_chunk's coercion of fragments."""
    chunks = [
        {
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "type": "function",
                                "function": {
                                    "name": "write_file",
                                    # native object, NOT a JSON string
                                    "arguments": {"path": "out.txt"},
                                },
                            }
                        ],
                    },
                }
            ],
        }
    ]
    result = normalize_response(chunks)
    _assert_valid_openai(result)
    call = result.completion.tool_calls[0]
    assert call.function.name == "write_file"
    assert json.loads(call.function.arguments) == {"path": "out.txt"}


def test_normalize_handles_empty_string_arguments():
    """fix-coerce-empty-arguments-string: a non-streaming tool call whose
    function.arguments is the empty string (a no-arg convention the OpenAI SDK
    accepts as a plain str) must normalize to '{}', not raise
    MalformedToolArguments. Matches assemble_stream's ``or "{}"`` behavior."""
    resp = {
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "noop", "arguments": ""},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
    }
    result = normalize_response(resp)
    _assert_valid_openai(result)
    call = result.completion.tool_calls[0]
    assert call.function.arguments == "{}"
    assert json.loads(call.function.arguments) == {}


def test_assemble_stream_relabels_object_as_completion(samples):
    """fix-assemble-stream-object-relabel: a reassembled streamed response is
    structurally a non-streaming chat.completion (it carries message, not
    delta), so its object field must be relabeled from the inherited
    "chat.completion.chunk" (carried from chunks[0]) to "chat.completion".
    The ``or "chat.completion"`` fallback could not fire on the truthy chunk
    value; relabel unconditionally so a harness switching on object routes it
    as a completion and so SDK Literal["chat.completion"] re-validation passes."""
    from glm_toolbridge.normalize import assemble_stream

    chunks = samples["streaming_assembly"]["glm_stream_chunks"]
    # Every source chunk advertises itself as a streaming chunk.
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)

    assembled = assemble_stream(chunks)
    # The reassembled head is relabeled as a complete completion, not a chunk.
    assert assembled["object"] == "chat.completion"
    # And it carries message (non-streaming shape), not delta.
    assert "message" in assembled["choices"][0]
    assert "delta" not in assembled["choices"][0]

    result = normalize_response(chunks)
    assert result.completion.object == "chat.completion"
    assert result.as_openai_dict()["object"] == "chat.completion"


def test_non_list_tool_calls_envelope_raises_loudly():
    """fix-non-list-call-envelope-silent-drop: a message whose tool_calls (or
    parallel_tool_calls) is present but NOT a list must raise
    UnsupportedProtocolShape carrying the fragment — normalize() used to treat
    the truthy non-list envelope as has_calls, then silently replace the calls
    with [] and force finish_reason="tool_calls", discarding the call data."""
    from glm_toolbridge.errors import UnsupportedProtocolShape

    bad_dict_envelope = {
        "object": "chat.completion",
        "model": "glm-5.2",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    # dict instead of the expected list
                    "tool_calls": {
                        "function": {"name": "read_file", "arguments": {"path": "a.txt"}}
                    },
                },
                "finish_reason": "stop",
            }
        ],
    }
    with pytest.raises(UnsupportedProtocolShape) as exc:
        normalize_response(bad_dict_envelope)
    assert exc.value.fragment is not None

    bad_parallel_envelope = {
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "parallel_tool_calls": "not-a-list",
                },
                "finish_reason": "stop",
            }
        ],
    }
    with pytest.raises(UnsupportedProtocolShape):
        normalize_response(bad_parallel_envelope)


def test_list_and_null_envelopes_stay_quiet():
    """The guard must not fire on the shapes that were always valid: a proper
    list envelope, and an explicit null (serialized 'absent') envelope."""
    ok = {
        "object": "chat.completion",
        "model": "glm-5.2",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": None,  # explicit null == absent
                    "parallel_tool_calls": [
                        {"function": {"name": "noop", "arguments": {}}}
                    ],
                },
                "finish_reason": "stop",
            }
        ],
    }
    result = normalize_response(ok)
    _assert_valid_openai(result)
    assert [c.function.name for c in result.completion.tool_calls] == ["noop"]


def test_non_dict_stream_chunk_raises_stream_assembly_error():
    """fix-assemble-stream-malformed-chunk: a chunk list containing a non-dict
    must raise StreamAssemblyError naming the offending position — the assembly
    loop used to call chunk.get(...) unguarded and leak a raw AttributeError
    that escapes the ToolBridgeError hierarchy."""
    from glm_toolbridge.errors import StreamAssemblyError

    with pytest.raises(StreamAssemblyError) as exc:
        normalize_response([None])
    assert "index 0" in str(exc.value)

    with pytest.raises(StreamAssemblyError):
        normalize_response(
            [
                {
                    "object": "chat.completion.chunk",
                    "choices": [
                        {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
                    ],
                },
                "not-a-chunk",
            ]
        )


def test_typed_revalidation_failure_raises_unsupported_protocol_shape():
    """fix-normalize-response-named-validation-error: a shape normalize()
    passes through but the typed OpenAIChatCompletion model rejects (e.g.
    message.content as a list of content parts) must raise
    UnsupportedProtocolShape — not a raw pydantic ValidationError that escapes
    the documented ``except ToolBridgeError`` contract."""
    from glm_toolbridge.errors import ToolBridgeError, UnsupportedProtocolShape

    resp = {
        "object": "chat.completion",
        "model": "glm-5.2",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "hello"}],
                },
                "finish_reason": "stop",
            }
        ],
    }
    with pytest.raises(UnsupportedProtocolShape) as exc:
        normalize_response(resp)
    assert isinstance(exc.value, ToolBridgeError)
    assert "OpenAIChatCompletion" in str(exc.value)


# --------------------------------------------------------------------------- #
# v0.7.0 — nested envelope type guards                                        #
# --------------------------------------------------------------------------- #

def test_non_object_choice_raises_named_error():
    """fix-nested-envelope-type-guard: a non-object entry in choices used to
    leak a raw AttributeError ('str' has no attribute 'get') from
    normalize()/deltas_present, escaping the ToolBridgeError hierarchy."""
    from glm_toolbridge.errors import UnsupportedProtocolShape

    with pytest.raises(UnsupportedProtocolShape) as exc:
        normalize_response({"object": "chat.completion", "choices": ["oops"]})
    assert "choices[0]" in str(exc.value)


def test_present_non_list_choices_raises_named_error():
    """A choices value that is present but not a list is malformed; absent/null
    and an empty list keep their documented pass-through."""
    from glm_toolbridge import normalize
    from glm_toolbridge.errors import UnsupportedProtocolShape

    with pytest.raises(UnsupportedProtocolShape):
        normalize({"object": "chat.completion", "choices": {"0": {}}})

    assert normalize({"error": {"message": "rate limited"}}).get("error")
    assert normalize({"object": "chat.completion", "choices": []}) == {
        "object": "chat.completion",
        "choices": [],
    }


def test_deltas_present_tolerates_malformed_nested_shapes():
    """The detectors document that they return False rather than raise on
    shapes they do not recognize: a malformed nested envelope must not mask the
    other deltas (or crash the audit that runs before normalize)."""
    from glm_toolbridge import deltas_present

    assert deltas_present({"choices": ["oops"]}) == []
    assert deltas_present({"choices": [{"message": "oops"}]}) == []
    assert deltas_present({"choices": [{"message": {"tool_calls": ["oops"]}}]}) == []
    assert (
        deltas_present({"choices": [{"message": {"tool_calls": [{"function": "x"}]}}]})
        == []
    )


def test_non_object_stream_delta_raises_stream_assembly_error():
    """fix-assemble-stream-non-dict-delta: a truthy non-object delta used to
    leak a raw AttributeError from delta.get(...)."""
    from glm_toolbridge.errors import StreamAssemblyError
    from glm_toolbridge.normalize import assemble_stream

    with pytest.raises(StreamAssemblyError) as exc:
        assemble_stream([{"choices": [{"index": 0, "delta": "oops"}]}])
    assert "non-object delta" in str(exc.value)


def test_assemble_stream_flattens_parallel_envelope():
    """fix-stream-parallel-envelope-types: a streamed parallel_tool_calls
    envelope used to be ignored by assemble_stream, silently dropping every
    call it carried."""
    from glm_toolbridge.normalize import assemble_stream

    chunks = [
        {
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "parallel_tool_calls": [
                            {"index": 0, "id": "c1",
                             "function": {"name": "list_dir", "arguments": {"path": "."}}},
                            {"index": 1, "id": "c2",
                             "function": {"name": "grep", "arguments": {"pattern": "TODO"}}},
                        ],
                    },
                }
            ],
        }
    ]
    result = normalize_response(chunks)
    _assert_valid_openai(result)
    calls = result.completion.tool_calls
    assert [c.function.name for c in calls] == ["list_dir", "grep"]
    assert [c.id for c in calls] == ["c1", "c2"]
    assert json.loads(calls[0].function.arguments) == {"path": "."}
    assert result.completion.choices[0].finish_reason == "tool_calls"


def test_assemble_stream_rejects_non_list_parallel_envelope():
    from glm_toolbridge.errors import StreamAssemblyError

    with pytest.raises(StreamAssemblyError) as exc:
        normalize_response(
            [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "parallel_tool_calls": {
                                    "id": "c1",
                                    "function": {"name": "f", "arguments": "{}"},
                                }
                            },
                        }
                    ]
                }
            ]
        )
    assert "parallel_tool_calls" in str(exc.value)


def test_normalize_delta_chunk_rejects_non_list_parallel_envelope():
    """The per-chunk path used to pop and discard a non-list envelope without a
    sound, even though the non-streaming _collect_calls raises for the same
    shape."""
    from glm_toolbridge.errors import UnsupportedProtocolShape
    from glm_toolbridge.normalize import normalize_delta_chunk

    with pytest.raises(UnsupportedProtocolShape) as exc:
        normalize_delta_chunk(
            {
                "choices": [
                    {
                        "delta": {
                            "parallel_tool_calls": {
                                "id": "c1",
                                "function": {"name": "f", "arguments": "{}"},
                            }
                        }
                    }
                ]
            }
        )
    assert exc.value.fragment is not None


def test_streaming_assembly_detected_for_parallel_envelope_delta():
    """deltas_applied must record the streaming-assembly divergence when a delta
    carries the parallel envelope (the branch assemble_stream now fixes)."""
    from glm_toolbridge import DeltaKind, deltas_present

    response = {
        "choices": [
            {"index": 0, "delta": {"parallel_tool_calls": [{"index": 0}]}}
        ]
    }
    assert DeltaKind.STREAMING_ASSEMBLY in deltas_present(response)


# --------------------------------------------------------------------------- #
# v0.8.0 — streaming envelope guards and envelope index synthesis              #
# --------------------------------------------------------------------------- #

def test_assemble_stream_non_object_function_raises_named_error():
    """fix-assemble-stream-non-object-function: a fragment whose `function` is
    present but not an object used to leak a raw AttributeError from
    fn.get("name"), escaping the ToolBridgeError hierarchy."""
    from glm_toolbridge.errors import StreamAssemblyError
    from glm_toolbridge.normalize import assemble_stream

    chunk = {
        "object": "chat.completion.chunk",
        "choices": [
            {
                "index": 0,
                "delta": {"tool_calls": [{"index": 0, "function": "read_file"}]},
                "finish_reason": "tool_calls",
            }
        ],
    }
    with pytest.raises(StreamAssemblyError) as exc:
        assemble_stream([chunk])
    assert "non-object function" in str(exc.value)

    # ...and through the adapter's chunk-list entry point.
    with pytest.raises(StreamAssemblyError):
        normalize_response([chunk])


def test_assemble_stream_non_list_choices_raises_named_error():
    """fix-stream-envelope-non-list-silent-accept: a chunk whose choices is a
    mapping that carries a tool call used to be swallowed, reassembling a
    "clean" turn with zero choices; it must raise instead."""
    from glm_toolbridge.errors import StreamAssemblyError
    from glm_toolbridge.normalize import assemble_stream

    chunk = {
        "object": "chat.completion.chunk",
        "choices": {
            "index": 0,
            "delta": {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ]
            },
            "finish_reason": "tool_calls",
        },
    }
    with pytest.raises(StreamAssemblyError) as exc:
        assemble_stream([chunk])
    assert "choices is present but is not a list" in str(exc.value)
    with pytest.raises(StreamAssemblyError):
        normalize_response([chunk])


def test_assemble_stream_non_object_choice_raises_named_error():
    """A non-object entry in a streamed choices list used to be skipped, losing
    whatever call it carried; the chunk itself was already validated."""
    from glm_toolbridge.errors import StreamAssemblyError
    from glm_toolbridge.normalize import assemble_stream

    with pytest.raises(StreamAssemblyError) as exc:
        assemble_stream([{"choices": ["garbage"]}])
    assert "choice at index 0" in str(exc.value)


def test_assemble_stream_indexes_envelope_fragments_without_index():
    """fix-stream-envelope-fragment-index: Delta 2's parallel_tool_calls entries
    carry no per-call index; assembly used to reject them with "has no index".
    Their array position is the call identity, so they get a stable index."""
    from glm_toolbridge.normalize import assemble_stream

    chunks = [
        {
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "parallel_tool_calls": [
                            {"function": {"name": "list_dir", "arguments": "{\"path\":\".\"}"}},
                            {"function": {"name": "grep", "arguments": "{}"}},
                        ],
                    },
                }
            ],
        }
    ]
    assembled = assemble_stream(chunks)
    calls = assembled["choices"][0]["message"]["tool_calls"]
    assert [c["function"]["name"] for c in calls] == ["list_dir", "grep"]
    # And through the adapter, the reassembled turn dispatches both calls.
    result = normalize_response(chunks)
    assert [c.function.name for c in result.completion.tool_calls] == ["list_dir", "grep"]
    assert result.completion.choices[0].finish_reason == "tool_calls"
