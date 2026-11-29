"""Generic runtime for declarative ForgeAI agents."""

import json
import time
from pathlib import Path
from typing import Any

from src.doc_loader import load_documents
from src.llm_client import ResilientLLMClient
from src.retriever import RAGRetriever
from src.schemas import AgentDefinition
from src.tools import execute_tool, get_tools


MAX_TOOL_STEPS = 4


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _extra_content(value: Any) -> Any:
    extra_content = getattr(value, "extra_content", None)
    if extra_content is not None:
        return extra_content
    model_extra = getattr(value, "model_extra", None) or {}
    extra_content = model_extra.get("extra_content")
    if extra_content is not None:
        return extra_content
    if isinstance(value, dict):
        return value.get("extra_content")
    return None


def _assistant_message_dict(message: Any) -> dict[str, Any]:
    result: dict[str, Any] = {
        "role": "assistant",
        "content": _field(message, "content"),
    }
    extra_content = _extra_content(message)
    if extra_content is not None:
        result["extra_content"] = extra_content
    tool_calls = _field(message, "tool_calls")
    if tool_calls:
        serialized_tool_calls = []
        for tool_call in tool_calls:
            serialized_tool_call = {
                "id": _field(tool_call, "id"),
                "type": _field(tool_call, "type", "function"),
                "function": {
                    "name": _field(_field(tool_call, "function"), "name"),
                    "arguments": _field(_field(tool_call, "function"), "arguments"),
                },
            }
            extra_content = _extra_content(tool_call)
            if extra_content is not None:
                serialized_tool_call["extra_content"] = extra_content
            serialized_tool_calls.append(serialized_tool_call)
        result["tool_calls"] = serialized_tool_calls
    return result


class AgentRuntime:
    """Load an agent's documents and run bounded tool-assisted turns."""

    def __init__(
        self,
        agent_def: AgentDefinition,
        docs_folder: str,
        llm_client: ResilientLLMClient | None = None,
    ) -> None:
        self.agent_def = agent_def
        self.docs_folder = str(Path(docs_folder))
        self.documents = load_documents(self.docs_folder)
        self.retriever = RAGRetriever(self.documents, agent_def.retrieval)
        self.llm_client = llm_client or ResilientLLMClient()
        self.tool_schemas = get_tools(list(agent_def.tools))
        self._allowed_tools = {
            schema["function"]["name"] for schema in self.tool_schemas
        }

    def _system_prompt(self, retrieved_chunks: list[dict[str, Any]]) -> str:
        contract = self.agent_def.output_contract
        rules = [
            f"Output format: {contract.format}.",
            f"Require citations: {'yes' if contract.require_citations else 'no'}.",
            (
                "When evidence is missing or the question is out of scope, "
                f"respond with this exact refusal phrase: {contract.refusal_phrase}"
            ),
        ]
        if contract.max_words is not None:
            rules.append(f"Maximum answer length: {contract.max_words} words.")
        if contract.required_fields:
            rules.append(
                "Required output fields: " + ", ".join(contract.required_fields) + "."
            )
        if contract.json_schema is not None:
            rules.append(
                "Required JSON schema: "
                + json.dumps(contract.json_schema, ensure_ascii=False)
            )
        if contract.instructions:
            rules.append("Additional output instructions: " + contract.instructions)
        if contract.require_citations:
            rules.append("Cite factual claims with the retrieved source filename.")

        sections = [
            self.agent_def.system_prompt,
            "Output contract:\n" + "\n".join(f"- {rule}" for rule in rules),
            "Retrieved evidence:",
        ]
        if retrieved_chunks:
            sections.extend(
                f"### Source: {chunk['source']} | Chunk: {chunk['chunk_id']}\n"
                f"{chunk['text']}"
                for chunk in retrieved_chunks
            )
        else:
            sections.append("No relevant document evidence was retrieved.")
        return "\n\n".join(sections)

    def run_turn(
        self,
        user_query: str,
        history: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        started_at = time.perf_counter()
        retrieved_chunks = self.retriever.retrieve(user_query)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt(retrieved_chunks)},
            *(history or []),
            {"role": "user", "content": user_query},
        ]
        tools_called: list[str] = []
        answer: str | None = None

        for _ in range(MAX_TOOL_STEPS):
            message = self.llm_client.chat_with_tools(
                messages,
                tools=self.tool_schemas,
                role="agent",
                temperature=0.2,
                max_tokens=2048,
            )
            assistant_message = _assistant_message_dict(message)
            messages.append(assistant_message)
            tool_calls = _field(message, "tool_calls") or []
            if not tool_calls:
                content = _field(message, "content")
                if content is not None and str(content).strip():
                    answer = str(content)
                break

            for tool_call in tool_calls:
                function = _field(tool_call, "function")
                tool_name = str(_field(function, "name") or "")
                call_id = _field(tool_call, "id")
                tools_called.append(tool_name)
                if not call_id:
                    answer = "Error: LLM tool call did not contain a call ID."
                    break
                if tool_name not in self._allowed_tools:
                    available_tools = ", ".join(sorted(self._allowed_tools)) or "(none)"
                    result = {
                        "error": (
                            f"Error: Tool '{tool_name}' is not declared or allowed. "
                            f"Available tools: {available_tools}."
                        )
                    }
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )
                    continue
                raw_arguments = _field(function, "arguments", "{}")
                try:
                    arguments = (
                        json.loads(raw_arguments)
                        if isinstance(raw_arguments, str)
                        else raw_arguments
                    )
                    if not isinstance(arguments, dict):
                        raise ValueError("Tool arguments must be a JSON object")
                    result = execute_tool(
                        tool_name,
                        arguments,
                        document_folder=self.docs_folder,
                    )
                except (TypeError, ValueError) as error:
                    result = {
                        "error": f"{type(error).__name__}: {error}",
                    }
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )
            if answer is not None:
                break

        if answer is None:
            synthesis_instruction = (
                "Synthesize a final answer using only the conversation, retrieved "
                "evidence, and tool results above. Do not call tools. If the evidence "
                "does not support an in-scope answer, return this exact refusal phrase: "
                f"{self.agent_def.output_contract.refusal_phrase}"
            )
            synthesis_messages = [
                messages[0],
                {"role": "system", "content": synthesis_instruction},
                *messages[1:],
            ]
            synthesis = self.llm_client.chat_with_tools(
                synthesis_messages,
                tools=[],
                role="agent",
                temperature=0.2,
                max_tokens=2048,
            )
            content = _field(synthesis, "content")
            answer = (
                str(content)
                if content is not None and str(content).strip()
                else self.agent_def.output_contract.refusal_phrase
            )

        return {
            "answer": answer,
            "retrieved_sources": list(
                dict.fromkeys(chunk["source"] for chunk in retrieved_chunks)
            ),
            "retrieved_chunks": retrieved_chunks,
            "tools_called": tools_called,
            "latency_ms": (time.perf_counter() - started_at) * 1000,
        }
