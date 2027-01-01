from collections.abc import Awaitable, Callable
import json
import time

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

MAX_LOGGED_OUTPUT = 20_000


def _format_output(content: object) -> str:
    if isinstance(content, str):
        output = content
    else:
        output = json.dumps(content, ensure_ascii=False, indent=2, default=str)
    if len(output) > MAX_LOGGED_OUTPUT:
        truncated_length = len(output) - MAX_LOGGED_OUTPUT
        output = (
            output[:MAX_LOGGED_OUTPUT]
            + f"\n... [truncated {truncated_length} characters]"
        )
    return output


def log_model_before(role: str, message_count: int) -> None:
    print(f"[{role} MODEL BEFORE] message_count={message_count}", flush=True)


def log_model_response(role: str, response: AIMessage) -> None:
    if response.tool_calls:
        if response.content:
            print(
                f"[{role} MODEL MESSAGE]\n{_format_output(response.content)}",
                flush=True,
            )
        else:
            print(
                f"[{role} MODEL MESSAGE] <no user-visible text>",
                flush=True,
            )
        for tool_call in response.tool_calls:
            arguments = tool_call.get("args")
            print(
                f"[{role} MODEL TOOL CALL] name={tool_call['name']} "
                f"call_id={tool_call.get('id', '<missing>')} "
                f"arguments={_format_output(arguments)}",
                flush=True,
            )
    else:
        print(
            f"[{role} MODEL FINAL]\n{_format_output(response.content)}",
            flush=True,
        )


async def log_tool_call(
    request: ToolCallRequest,
    execute: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    *,
    role: str = "",
) -> ToolMessage | Command:
    tool_name = request.tool_call["name"]
    call_id = request.tool_call["id"]
    prefix = f"{role} " if role else ""
    started_at = time.perf_counter()
    print(f"[{prefix}TOOL BEFORE] name={tool_name} call_id={call_id}", flush=True)
    succeeded = False

    try:
        result = await execute(request)
        succeeded = not (
            isinstance(result, ToolMessage) and result.status == "error"
        )
        if isinstance(result, ToolMessage):
            output = _format_output(result.content)
            status = result.status or "success"
            print(
                f"[{prefix}TOOL OUTPUT] name={tool_name} call_id={call_id} "
                f"status={status}\n{output}",
                flush=True,
            )
        else:
            print(
                f"[{prefix}TOOL OUTPUT] name={tool_name} call_id={call_id} "
                f"result_type={type(result).__name__}",
                flush=True,
            )
        return result
    except Exception as exc:
        print(
            f"[{prefix}TOOL OUTPUT] name={tool_name} call_id={call_id} "
            f"status=raised error={type(exc).__name__}: {exc}",
            flush=True,
        )
        raise
    finally:
        elapsed = time.perf_counter() - started_at
        outcome = "succeeded" if succeeded else "failed"
        print(
            f"[{prefix}TOOL AFTER] name={tool_name} call_id={call_id} "
            f"status={outcome} duration={elapsed:.3f}s",
            flush=True,
        )
