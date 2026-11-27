"""Generate declarative ForgeAI agents from grounded requirements."""

import json
import re

from src.doc_loader import (
    build_document_excerpts,
    load_documents,
    summarize_folder_inventory,
)
from src.intake import GroundabilityError, _load_prompt
from src.llm_client import ResilientLLMClient
from src.schemas import AgentDefinition, AgentTool, RequirementsDoc


TOOL_SELECTION_ORDER: tuple[AgentTool, ...] = (
    "csv_lookup",
    "calculator",
    "open_meteo",
    "current_date",
)


def _required_tools(
    requirements: RequirementsDoc,
    has_csv: bool,
) -> set[AgentTool]:
    request_text = " ".join(
        [
            requirements.brief,
            requirements.scope,
            *requirements.requirements,
            *requirements.must_answer_topics,
        ]
    )
    for unsupported_topic in [
        *requirements.must_refuse_topics,
        *(gap.description for gap in requirements.groundability_gaps),
    ]:
        if unsupported_topic:
            request_text = re.sub(
                re.escape(unsupported_topic),
                " ",
                request_text,
                flags=re.IGNORECASE,
            )
    normalized_text = request_text.casefold()
    required: set[AgentTool] = set()
    if has_csv and re.search(
        r"\b(look\s*up|lookup|query|search|filter|catalogue|catalog|table|rows?)\b",
        normalized_text,
    ):
        required.add("csv_lookup")
    if re.search(
        r"\b(calculat(?:e|es|ed|ing|ion|ions)|comput(?:e|es|ed|ing|ation|ations)|"
        r"totals?|subtotals?|sums?|discounts?|surcharges?|arithmetic|unit math)\b",
        normalized_text,
    ):
        required.add("calculator")
    if re.search(r"\b(weather|forecast)\b", normalized_text):
        required.add("open_meteo")
    if re.search(
        r"\b(today|current date|date-sensitive|deadlines?|due dates?)\b",
        normalized_text,
    ):
        required.add("current_date")
    return required


class AgentGenerator:
    """Create an AgentDefinition and apply deterministic grounding checks."""

    def __init__(
        self,
        llm_client: ResilientLLMClient | None = None,
    ) -> None:
        self.llm_client = llm_client or ResilientLLMClient()

    def generate(
        self,
        requirements: RequirementsDoc,
        docs_folder: str,
        allow_partial: bool = False,
    ) -> AgentDefinition:
        if not requirements.is_groundable and not allow_partial:
            raise GroundabilityError(requirements)

        documents = load_documents(docs_folder)
        inventory = summarize_folder_inventory(docs_folder)
        document_snippets = [
            {
                "source": excerpt["source"],
                "file_type": excerpt["file_type"],
                "truncated": excerpt["truncated"],
                "snippet": " ".join(excerpt["text"].split()),
            }
            for excerpt in build_document_excerpts(documents)
        ]
        generated = self.llm_client.chat_structured(
            [
                {
                    "role": "system",
                    "content": _load_prompt("agent_generator.txt"),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "requirements": requirements.model_dump(mode="json"),
                            "folder_inventory": inventory,
                            "document_snippets": document_snippets,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            schema=AgentDefinition,
            role="generator",
        )

        has_csv = any(document["file_type"] == "csv" for document in documents)
        required_tools = _required_tools(requirements, has_csv)
        tools = list(dict.fromkeys(generated.tools))
        if not has_csv:
            tools = [tool for tool in tools if tool != "csv_lookup"]
        if "open_meteo" not in required_tools:
            tools = [tool for tool in tools if tool != "open_meteo"]
        tools.extend(
            tool
            for tool in TOOL_SELECTION_ORDER
            if tool in required_tools and tool not in tools
        )

        refusal_phrase = generated.output_contract.refusal_phrase.strip()
        if not refusal_phrase:
            refusal_phrase = "I don't have enough information to answer that."
        output_contract = generated.output_contract.model_copy(
            update={"refusal_phrase": refusal_phrase}
        )

        system_prompt = generated.system_prompt.strip()
        prompt_lower = system_prompt.casefold()
        handles_refusal = (
            "refus" in prompt_lower
            and (
                "unsupported" in prompt_lower
                or "out of scope" in prompt_lower
                or "out-of-scope" in prompt_lower
            )
        )
        if not handles_refusal:
            system_prompt = (
                f"{system_prompt}\n\nFor unsupported or out-of-scope questions, "
                f"refuse using this exact phrase: {refusal_phrase}"
            ).strip()

        if allow_partial and requirements.groundability_gaps:
            unsupported_topics = "; ".join(
                gap.description for gap in requirements.groundability_gaps
            )
            system_prompt += (
                "\n\nRefuse every request about these unsupported capabilities: "
                f"{unsupported_topics}. Use this exact refusal phrase: "
                f"{refusal_phrase}"
            )

        return generated.model_copy(
            update={
                "tools": tools,
                "output_contract": output_contract,
                "system_prompt": system_prompt,
            }
        )
