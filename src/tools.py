"""Safe executable tools exposed to generated ForgeAI agents."""

import ast
import csv
import math
import operator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

import requests


def _calculate(expression: str) -> int | float:
    if not expression.strip() or len(expression) > 256:
        raise ValueError("Provide a non-empty expression of at most 256 characters")

    binary_operators: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
    }
    unary_operators: dict[type[ast.unaryop], Callable[[Any], Any]] = {
        ast.UAdd: operator.pos,
        ast.USub: operator.neg,
    }

    def evaluate(node: ast.AST) -> int | float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = node.value
        elif isinstance(node, ast.BinOp) and type(node.op) in binary_operators:
            left = evaluate(node.left)
            right = evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("Exponent magnitude must not exceed 100")
            try:
                value = binary_operators[type(node.op)](left, right)
            except ArithmeticError as error:
                raise ValueError("Expression could not be calculated") from error
        elif isinstance(node, ast.UnaryOp) and type(node.op) in unary_operators:
            value = unary_operators[type(node.op)](evaluate(node.operand))
        else:
            raise ValueError("Expression contains an unsupported operation")

        if isinstance(value, complex):
            raise ValueError("Expression result must be real")
        if isinstance(value, int) and value.bit_length() > 333:
            raise ValueError("Expression result is too large")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Expression result must be finite")
        return value

    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as error:
        raise ValueError("Invalid mathematical expression") from error
    if sum(1 for _ in ast.walk(tree)) > 64:
        raise ValueError("Expression is too complex")
    return evaluate(tree.body)


def calculator(expression: str) -> dict[str, Any]:
    return {"expression": expression, "result": _calculate(expression)}


def current_date() -> dict[str, str]:
    now_utc = datetime.now(timezone.utc)
    now_local = datetime.now().astimezone()
    return {
        "utc": now_utc.isoformat(),
        "local": now_local.isoformat(),
        "local_timezone": str(now_local.tzinfo or ZoneInfo("UTC")),
    }


def csv_lookup(
    filename: str,
    document_folder: str | Path,
    filters: dict[str, str] | None = None,
    query: str | None = None,
    limit: int = 100,
) -> list[dict[str, str]]:
    folder = Path(document_folder).resolve(strict=True)
    if not folder.is_dir():
        raise NotADirectoryError(f"Document path is not a folder: {folder}")
    if Path(filename).name != filename or "/" in filename or "\\" in filename:
        raise ValueError("CSV filename must identify a CSV inside the document folder")
    target = (folder / filename).resolve(strict=True)
    if target.parent != folder or target.suffix.lower() != ".csv" or not target.is_file():
        raise ValueError("CSV filename must identify a CSV inside the document folder")
    if not 1 <= limit <= 1000:
        raise ValueError("limit must be between 1 and 1000")

    with target.open("r", encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    normalized_filters = {key: str(value).casefold() for key, value in (filters or {}).items()}
    normalized_query = query.casefold() if query else None
    matches = [
        row
        for row in rows
        if all(
            key in row and (row[key] or "").casefold() == value
            for key, value in normalized_filters.items()
        )
        and (
            normalized_query is None
            or any(normalized_query in (value or "").casefold() for value in row.values())
        )
    ]
    return matches[:limit]


def open_meteo(
    latitude: float | None = None,
    longitude: float | None = None,
    city: str | None = None,
) -> dict[str, Any]:
    if city:
        geocoding_response = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=10,
        )
        geocoding_response.raise_for_status()
        results = geocoding_response.json().get("results", [])
        if not results:
            raise ValueError(f"No Open-Meteo location found for city: {city}")
        location = results[0]
        latitude = float(location["latitude"])
        longitude = float(location["longitude"])
    if latitude is None or longitude is None:
        raise ValueError("Provide both latitude and longitude, or a city name")
    if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
        raise ValueError("Latitude or longitude is out of range")

    response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": latitude,
            "longitude": longitude,
            "current": (
                "temperature_2m,relative_humidity_2m,apparent_temperature,"
                "is_day,precipitation,weather_code,wind_speed_10m"
            ),
            "timezone": "auto",
        },
        timeout=10,
    )
    response.raise_for_status()
    result = response.json()
    return {
        "latitude": latitude,
        "longitude": longitude,
        "current": result.get("current", {}),
        "timezone": result.get("timezone"),
    }


@dataclass(frozen=True)
class ToolSpec:
    schema: dict[str, Any]
    executor: Callable[..., Any]


def _tool_schema(
    name: str,
    description: str,
    properties: dict[str, Any],
    required: list[str],
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
                "additionalProperties": False,
            },
        },
    }


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "csv_lookup": ToolSpec(
        schema=_tool_schema(
            "csv_lookup",
            "Find rows in a CSV file in the agent's document folder.",
            {
                "filename": {"type": "string"},
                "filters": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                },
                "query": {"type": "string"},
                "limit": {"type": "integer", "minimum": 1, "maximum": 1000},
            },
            ["filename"],
        ),
        executor=csv_lookup,
    ),
    "calculator": ToolSpec(
        schema=_tool_schema(
            "calculator",
            "Evaluate a basic arithmetic expression safely.",
            {"expression": {"type": "string"}},
            ["expression"],
        ),
        executor=calculator,
    ),
    "open_meteo": ToolSpec(
        schema=_tool_schema(
            "open_meteo",
            "Get current weather for coordinates or a city using Open-Meteo.",
            {
                "latitude": {"type": "number", "minimum": -90, "maximum": 90},
                "longitude": {"type": "number", "minimum": -180, "maximum": 180},
                "city": {"type": "string"},
            },
            [],
        ),
        executor=open_meteo,
    ),
    "current_date": ToolSpec(
        schema=_tool_schema(
            "current_date",
            "Get the current UTC and local date and time.",
            {},
            [],
        ),
        executor=current_date,
    ),
}


def get_tools(tool_names: list[str]) -> list[dict[str, Any]]:
    """Return OpenAI tool definitions for only the requested registered tools."""
    unknown = set(tool_names) - TOOL_REGISTRY.keys()
    if unknown:
        raise ValueError(f"Unknown tool name(s): {', '.join(sorted(unknown))}")
    return [TOOL_REGISTRY[name].schema for name in tool_names]


def execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    document_folder: str | Path | None = None,
) -> Any:
    """Execute a registered tool, injecting document context only where needed."""
    if tool_name not in TOOL_REGISTRY:
        raise ValueError(f"Unknown tool name: {tool_name}")
    if tool_name == "csv_lookup":
        if document_folder is None:
            raise ValueError("document_folder is required for csv_lookup")
        return csv_lookup(document_folder=document_folder, **arguments)
    return TOOL_REGISTRY[tool_name].executor(**arguments)


get_tool = execute_tool
