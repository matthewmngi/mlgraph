from langgraph.prebuilt import ToolNode
from langgraph.errors import GraphRecursionError
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
# from langchain_openrouter import ChatOpenRouter
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import ToolException, tool
from langchain_nvidia import ChatNVIDIA
from langsmith import uuid7
from typing import Annotated, List, TypedDict
from dotenv import load_dotenv
from subagents.observability import log_model_before, log_model_response, log_tool_call
import ast
import asyncio
import difflib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

load_dotenv()

config = {"configurable": {"thread_id": uuid7()}}

EXPERIMENTS = {
    "ptb_gru_lm": Path(__file__).resolve().parents[1] / "experiments" / "mlp.py",
}
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / ".data"
DOCKERFILE_PATH = PROJECT_ROOT / "Dockerfile.experiment"
DOCKER_IMAGE = "mlgraph-experiment:local"
CONTAINER_RUN_TIMEOUT_SECONDS = 900
DOCKER_BUILD_TIMEOUT_SECONDS = 600
MAX_GRAPH_STEPS = 12
INTEGER_PARAMETER_LIMITS = {
    "epochs": (1, 20),
    "batch_size": (1, 256),
    "sequence_length": (1, 256),
    "embedding_size": (4, 512),
    "hidden_size": (4, 1024),
}
LEARNING_RATE_LIMITS = (1e-6, 0.1)
METRIC_PATTERN = re.compile(
    r"^epoch=(?P<epoch>\d+) "
    r"train_ppl=(?P<train_ppl>\d+(?:\.\d+)?) "
    r"valid_ppl=(?P<valid_ppl>\d+(?:\.\d+)?)$",
    re.MULTILINE,
)


class BuilderState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    tool_recovery_attempts: int


class ExperimentEdit(TypedDict):
    old_text: str
    new_text: str


def _latest_tool_results(state: BuilderState) -> list[ToolMessage]:
    tool_messages = []
    for message in reversed(state["messages"]):
        if not isinstance(message, ToolMessage):
            break
        tool_messages.append(message)
    return list(reversed(tool_messages))


def _route_after_tool_call(state: BuilderState) -> str:
    tool_results = _latest_tool_results(state)
    failures = [message for message in tool_results if message.status == "error"]
    recovery_attempts = state.get("tool_recovery_attempts", 0)
    if not failures:
        route = "continue"
    elif recovery_attempts == 0:
        route = "recover"
    else:
        route = "stop"
    statuses = ",".join(message.status or "success" for message in tool_results)
    print(
        f"[GRAPH ROUTE] node=tool_node next={route} "
        f"recovery_attempts={recovery_attempts} result_statuses={statuses}",
        flush=True,
    )
    return route


def _record_tool_recovery(state: BuilderState) -> dict[str, int]:
    recovery_attempts = state.get("tool_recovery_attempts", 0) + 1
    print(
        f"[GRAPH RECOVERY] starting corrective attempt {recovery_attempts}",
        flush=True,
    )
    return {"tool_recovery_attempts": recovery_attempts}


def _stop_after_tool_error(state: BuilderState) -> dict[str, list[AIMessage]]:
    errors = [
        message
        for message in _latest_tool_results(state)
        if message.status == "error"
    ]
    details = "\n".join(
        f"- {message.name or 'tool'}: {message.content}" for message in errors
    )
    print(
        f"[GRAPH STOP] tool_errors={len(errors)}; recovery attempt exhausted",
        flush=True,
    )
    return {
        "messages": [
            AIMessage(
                content=(
                    "Stopped because a tool call still failed after one corrective "
                    "attempt. No further retries were made.\n"
                    f"{details}"
                )
            )
        ]
    }


async def fetch_tools():
    return [read_experiment, edit_experiment, run_experiment]

@tool
async def read_experiment(experiment_id: str) -> str:
    """Read the source of a registered experiment by its ID."""
    experiment_path = EXPERIMENTS.get(experiment_id)
    if experiment_path is None:
        available = ", ".join(sorted(EXPERIMENTS))
        raise ValueError(
            f"Unknown experiment {experiment_id!r}. Available experiments: {available}"
        )

    try:
        return await asyncio.to_thread(experiment_path.read_text, encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(
            f"Could not read experiment {experiment_id!r} at {experiment_path}"
        ) from exc

def _replace_file_atomically(path: Path, source: str) -> None:
    with tempfile.TemporaryDirectory(
        dir=path.parent, prefix=".experiment-edit-"
    ) as temporary_directory:
        temporary_path = Path(temporary_directory) / path.name
        temporary_path.write_text(source, encoding="utf-8")
        os.chmod(temporary_path, path.stat().st_mode)
        os.replace(temporary_path, path)


def _apply_source_edits(source: str, edits: list[ExperimentEdit]) -> str:
    if not edits:
        raise ValueError("Provide at least one source replacement.")

    updated_source = source
    for index, edit in enumerate(edits, start=1):
        old_text = edit["old_text"]
        new_text = edit["new_text"]
        if not old_text:
            raise ValueError(f"Edit {index} has an empty old_text.")
        occurrences = updated_source.count(old_text)
        if occurrences != 1:
            raise ValueError(
                f"Edit {index} old_text must match exactly once; "
                f"it matched {occurrences} times. Read the current source and "
                "provide a more specific snippet."
            )
        updated_source = updated_source.replace(old_text, new_text, 1)

    return updated_source


@tool
async def edit_experiment(experiment_id: str, edits: list[ExperimentEdit]) -> str:
    """Apply exact, unique old_text/new_text replacements to a registered experiment."""
    experiment_path = EXPERIMENTS.get(experiment_id)
    if experiment_path is None:
        available = ", ".join(sorted(EXPERIMENTS))
        raise ValueError(
            f"Unknown experiment {experiment_id!r}. Available experiments: {available}"
        )
    if experiment_path.is_symlink() or not experiment_path.is_file():
        raise ValueError(
            f"Experiment {experiment_id!r} must be a regular, non-symlink file"
        )

    try:
        current_source = await asyncio.to_thread(
            experiment_path.read_text, encoding="utf-8"
        )
    except OSError as exc:
        raise RuntimeError(
            f"Could not read experiment {experiment_id!r} at {experiment_path}"
        ) from exc

    new_source = _apply_source_edits(current_source, edits)
    try:
        ast.parse(new_source, filename=experiment_path.name)
    except SyntaxError as exc:
        raise ValueError(
            f"Proposed source has a syntax error on line {exc.lineno}: {exc.msg}"
        ) from exc

    if current_source == new_source:
        return f"No changes needed for experiment {experiment_id!r}."

    try:
        await asyncio.to_thread(
            _replace_file_atomically, experiment_path, new_source
        )
    except OSError as exc:
        raise RuntimeError(
            f"Could not update experiment {experiment_id!r} at {experiment_path}"
        ) from exc

    diff = "".join(
        difflib.unified_diff(
            current_source.splitlines(keepends=True),
            new_source.splitlines(keepends=True),
            fromfile=f"{experiment_id} (before)",
            tofile=f"{experiment_id} (after)",
        )
    )
    return f"Updated experiment {experiment_id!r}. Diff:\n{diff}"


def _validate_experiment_parameters(parameters: dict[str, int | float]) -> dict[str, int | float]:
    if not isinstance(parameters, dict):
        raise ValueError("parameters must be an object of supported experiment settings")

    allowed_parameters = {*INTEGER_PARAMETER_LIMITS, "learning_rate"}
    unknown_parameters = set(parameters) - allowed_parameters
    if unknown_parameters:
        names = ", ".join(sorted(unknown_parameters))
        raise ValueError(f"Unsupported experiment parameter(s): {names}")

    validated = {}
    for name, value in parameters.items():
        if name in INTEGER_PARAMETER_LIMITS:
            minimum, maximum = INTEGER_PARAMETER_LIMITS[name]
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(
                    f"{name} must be an integer between {minimum} and {maximum}"
                )
            validated[name] = value
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("learning_rate must be a number")
            learning_rate = float(value)
            minimum, maximum = LEARNING_RATE_LIMITS
            if not math.isfinite(learning_rate) or not minimum <= learning_rate <= maximum:
                raise ValueError(
                    f"learning_rate must be between {minimum} and {maximum}"
                )
            validated[name] = learning_rate
    return validated


def _docker_cli() -> str:
    docker = shutil.which("docker")
    if docker is None:
        raise RuntimeError("Docker CLI not found; install Docker Desktop to run experiments.")

    try:
        daemon = subprocess.run(
            [docker, "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Timed out while checking the Docker daemon.") from exc
    except OSError as exc:
        raise RuntimeError(f"Could not start Docker: {exc}") from exc
    if daemon.returncode != 0:
        details = (daemon.stderr or daemon.stdout).strip()
        raise RuntimeError(
            "Docker daemon is unavailable. Start Docker Desktop and retry."
            + (f"\n{details[-2000:]}" if details else "")
        )

    try:
        image = subprocess.run(
            [docker, "image", "inspect", DOCKER_IMAGE],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Timed out while checking the experiment image.") from exc
    except OSError as exc:
        raise RuntimeError(f"Could not inspect the experiment image: {exc}") from exc

    if image.returncode == 0:
        return docker
    if not DOCKERFILE_PATH.is_file():
        raise RuntimeError(f"Experiment image definition not found: {DOCKERFILE_PATH}")

    try:
        build = subprocess.run(
            [
                docker,
                "build",
                "--tag",
                DOCKER_IMAGE,
                "--file",
                str(DOCKERFILE_PATH),
                str(PROJECT_ROOT),
            ],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=DOCKER_BUILD_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Building the experiment image exceeded "
            f"{DOCKER_BUILD_TIMEOUT_SECONDS} seconds."
        ) from exc
    except OSError as exc:
        raise RuntimeError(f"Could not build the experiment image: {exc}") from exc
    if build.returncode != 0:
        details = (build.stderr or build.stdout).strip()
        raise RuntimeError(
            f"Could not build {DOCKER_IMAGE}.\n{details[-4000:]}"
        )
    return docker


def _build_container_command(
    docker: str,
    container_name: str,
    experiment_path: Path,
    dataset_directory: Path,
    parameters: dict[str, int | float],
) -> list[str]:
    command = [
        docker,
        "run",
        "--rm",
        "--pull=never",
        "--name",
        container_name,
        "--network=none",
        "--read-only",
        "--user=65532:65532",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=128",
        "--memory=2g",
        "--cpus=2",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,nodev,size=512m",
        "--workdir=/tmp",
        "--mount",
        f"type=bind,src={experiment_path},dst=/app/experiment.py,readonly",
        "--mount",
        f"type=bind,src={dataset_directory},dst=/data,readonly",
        DOCKER_IMAGE,
        "python",
        "/app/experiment.py",
        "--root",
        "/data",
    ]
    for name, value in parameters.items():
        command.extend(("--" + name.replace("_", "-"), str(value)))
    return command


def _remove_container(docker: str, container_name: str) -> str | None:
    try:
        result = subprocess.run(
            [docker, "rm", "--force", container_name],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"Container cleanup failed: {exc}"
    if result.returncode != 0 and "No such container" not in result.stderr:
        return f"Container cleanup failed: {result.stderr.strip()}"
    return None


def _execute_experiment(
    docker: str,
    container_name: str,
    experiment_path: Path,
    dataset_directory: Path,
    parameters: dict[str, int | float],
    timeout: int,
) -> subprocess.CompletedProcess[str]:
    command = _build_container_command(
        docker, container_name, experiment_path, dataset_directory, parameters
    )
    try:
        return subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        cleanup_error = _remove_container(docker, container_name)
        details = f"Experiment exceeded the {timeout}-second time limit."
        if cleanup_error:
            details += f" {cleanup_error}"
        raise RuntimeError(details) from exc
    except OSError as exc:
        raise RuntimeError(f"Could not start the Docker experiment: {exc}") from exc


@tool
async def run_experiment(
    experiment_id: str, parameters: dict[str, int | float]
) -> str:
    """Run a registered experiment with bounded parameters and return its metrics."""
    experiment_path = EXPERIMENTS.get(experiment_id)
    if experiment_path is None:
        available = ", ".join(sorted(EXPERIMENTS))
        raise ValueError(
            f"Unknown experiment {experiment_id!r}. Available experiments: {available}"
        )
    if experiment_path.is_symlink() or not experiment_path.is_file():
        raise ValueError(
            f"Experiment {experiment_id!r} must be a regular, non-symlink file"
        )

    validated_parameters = _validate_experiment_parameters(parameters)
    dataset_directory = DATA_ROOT / "penn-treebank"
    required_dataset_files = (
        dataset_directory / "ptb.train.txt",
        dataset_directory / "ptb.valid.txt",
        dataset_directory / "ptb.test.txt",
    )
    missing_dataset_files = [
        path.name for path in required_dataset_files if not path.is_file()
    ]
    if missing_dataset_files:
        missing = ", ".join(missing_dataset_files)
        raise RuntimeError(
            f"Penn Treebank data is missing from {dataset_directory}: {missing}"
        )

    started_at = time.perf_counter()
    try:
        docker = await asyncio.to_thread(_docker_cli)
        process = await asyncio.to_thread(
            _execute_experiment,
            docker,
            f"mlgraph-experiment-{uuid7()}",
            experiment_path,
            dataset_directory,
            validated_parameters,
            CONTAINER_RUN_TIMEOUT_SECONDS,
        )
    except RuntimeError as exc:
        raise RuntimeError(f"Experiment {experiment_id!r} failed: {exc}") from exc

    if process.returncode != 0:
        output = (process.stderr or process.stdout).strip()
        if len(output) > 4000:
            output = output[-4000:]
        raise RuntimeError(
            f"Experiment {experiment_id!r} exited with code "
            f"{process.returncode}.\n{output}"
        )

    metrics = [
        {
            "epoch": int(match.group("epoch")),
            "train_ppl": float(match.group("train_ppl")),
            "valid_ppl": float(match.group("valid_ppl")),
        }
        for match in METRIC_PATTERN.finditer(process.stdout)
    ]
    if not metrics:
        raise RuntimeError(
            f"Experiment {experiment_id!r} completed without emitting the "
            "expected epoch metrics."
        )

    return json.dumps(
        {
            "run_id": str(uuid7()),
            "experiment_id": experiment_id,
            "status": "completed",
            "parameters": validated_parameters,
            "duration_seconds": round(time.perf_counter() - started_at, 3),
            "metrics": metrics,
        }
    )

async def create_builder_agent():
    tools = await fetch_tools()
    for registered_tool in tools:
        schema = registered_tool.args_schema.model_json_schema()
        print(
            f"[TOOLS READY] name={registered_tool.name} "
            f"required_args={schema.get('required', [])}",
            flush=True,
        )
    tool_node = ToolNode(
        tools,
        handle_tool_errors=(ToolException, ValueError, RuntimeError),
        awrap_tool_call=log_tool_call,
    )

    model = ChatNVIDIA(
            model="nvidia/nemotron-3-ultra-550b-a55b",
            temperature=0,
        )
    model_with_tools = model.bind_tools(tools)

    async def builder_agent(state: BuilderState):
        system_prompt = (
            "You help the user inspect, edit, and run registered ML experiments. "
            "Only make changes requested by the user. For an explicit experiment "
            "change request, inspect the current source, make at most one edit, "
            "run it once, report the returned metrics, and stop. Do not keep "
            "optimizing or editing without asking the user first. Never claim an "
            "experiment ran unless run_experiment returned results. For "
            "edit_experiment, first call read_experiment, then provide experiment_id "
            "and a non-empty edits list. Each edit must contain old_text copied "
            "exactly from the current source and the intended new_text; old_text "
            "must match exactly once. Do not send the whole file. If a tool returns "
            "an error, read the exact error and make one corrective attempt only "
            "when the cause is clear. Do not repeat the same arguments. If that "
            "corrective attempt fails, explain the error and stop. Before each "
            "tool call, include a brief status sentence describing the action; "
            "provide concise user-facing explanations, not hidden chain-of-thought."
        )
        all_messages = [SystemMessage(content=system_prompt), *state["messages"]]

        log_model_before("BUILDER", len(state["messages"]))
        response = await model_with_tools.ainvoke(all_messages, config=config)
        log_model_response("BUILDER", response)

        return {"messages": [response]}

    async def should_continue(state: BuilderState):
        messages = state["messages"]
        last_message = messages[-1]
        route = "continue" if last_message.tool_calls else "end"
        print(
            f"[GRAPH ROUTE] node=builder next={route} "
            f"tool_call_count={len(last_message.tool_calls)}",
            flush=True,
        )
        return route

    builder = StateGraph(BuilderState)

    builder.add_node("builder", builder_agent)
    builder.add_node("tool_node", tool_node)
    builder.add_node("tool_recovery", _record_tool_recovery)
    builder.add_node("tool_error", _stop_after_tool_error)

    builder.add_edge(START, "builder")
    builder.add_conditional_edges(
        "builder",
        should_continue,
        {
            "continue": "tool_node",
            "end": END,
        },
    )

    builder.add_conditional_edges(
        "tool_node",
        _route_after_tool_call,
        {
            "continue": "builder",
            "recover": "tool_recovery",
            "stop": "tool_error",
        },
    )
    builder.add_edge("tool_recovery", "builder")
    builder.add_edge("tool_error", END)

    checkpointer = MemorySaver()

    agent = builder.compile(name="agent", checkpointer=checkpointer)
    return agent


async def main():
    agent = await create_builder_agent()
    agent_config = {
        **config,
        "configurable": {"thread_id": str(uuid7())},
        "recursion_limit": MAX_GRAPH_STEPS,
    }
    return agent, agent_config


# async def run_cli():
#     active_config = builder_config

#     while True:
#         question = input("> ")
#         try:
#             result = await builder_agent.ainvoke(
#                 {
#                     "messages": HumanMessage(content=question),
#                     "tool_recovery_attempts": 0,
#                 },
#                 config=active_config,
#             )
#         except GraphRecursionError:
#             print(
#                 f"Stopped this request after {MAX_GRAPH_STEPS} graph steps to "
#                 "prevent repeated tool calls. Review the tool output above; "
#                 "the next request will start a fresh conversation."
#             )
#             active_config = {
#                 **builder_config,
#                 "configurable": {"thread_id": str(uuid7())},
#                 "recursion_limit": MAX_GRAPH_STEPS,
#             }
#             continue

#         for message in result["messages"]:
#             message.pretty_print()

builder_agent, builder_config = asyncio.run(main())


# if __name__ == "__main__":
#     asyncio.run(run_cli())