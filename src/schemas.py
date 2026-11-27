"""Strict data contracts used throughout ForgeAI."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GroundabilityGap(StrictModel):
    description: str
    severity: Literal["low", "medium", "high", "critical", "blocking", "warning"] = (
        "medium"
    )
    evidence: list[str] = Field(default_factory=list)
    suggested_resolution: str


class RequirementsDoc(StrictModel):
    agent_name: str
    purpose: str
    brief: str = ""
    scope: str = ""
    audience: str = ""
    tone: str = ""
    target_users: list[str] = Field(default_factory=list)
    requirements: list[str] = Field(default_factory=list)
    must_answer_topics: list[str] = Field(default_factory=list)
    must_refuse_topics: list[str] = Field(default_factory=list)
    clarifying_qa: list[dict[str, str]] = Field(default_factory=list)
    constraints: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    groundability_gaps: list[GroundabilityGap] = Field(default_factory=list)
    is_groundable: bool = True


class RetrievalConfig(StrictModel):
    enabled: bool = True
    strategy: Literal["semantic", "keyword", "hybrid"] = "semantic"
    top_k: int = 5
    score_threshold: float = Field(default=0.0, ge=0.0, le=1.0)
    min_similarity: float | None = Field(default=None, ge=0.0, le=1.0)
    chunk_size: int = Field(default=800, ge=1)
    chunk_overlap: int = Field(default=100, ge=0)


class OutputContract(StrictModel):
    format: Literal["text", "json", "markdown"] = "text"
    required_fields: list[str] = Field(default_factory=list)
    json_schema: dict | None = None
    instructions: str = ""
    require_citations: bool = False
    refusal_phrase: str = "I don't have enough information to answer that."
    max_words: int | None = Field(default=None, ge=1)


AgentTool = Literal["csv_lookup", "calculator", "open_meteo", "current_date"]


class AgentDefinition(StrictModel):
    name: str
    description: str
    system_prompt: str
    tools: list[AgentTool] = Field(default_factory=list)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    output_contract: OutputContract = Field(default_factory=OutputContract)


EvalCategory = Literal[
    "answerable",
    "out_of_scope",
    "edge_ambiguous",
    "edge_multi_doc",
]
FailureCategory = Literal[
    "wrong_refusal",
    "retrieval_miss",
    "hallucination",
    "prompt_defect",
]


class EvalCase(StrictModel):
    id: str
    input: str = ""
    expected_output: str | dict | list = ""
    context: str | None = None
    assertions: list[str] = Field(default_factory=list)
    category: EvalCategory = "answerable"
    question: str = ""
    expected_sources: list[str] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    should_refuse: bool = False

    @model_validator(mode="after")
    def synchronize_question_and_input(self) -> "EvalCase":
        if not self.question:
            self.question = self.input
        elif not self.input:
            self.input = self.question
        return self


class EvalResult(StrictModel):
    eval_id: str
    passed: bool
    score: float = Field(ge=0.0, le=1.0)
    actual_output: str
    feedback: str = ""
    failure_category: FailureCategory | None = None
    grounded: bool = True
    correct: bool = True
    refusal_correct: bool = True
    unsupported_claims: list[str] = Field(default_factory=list)
    missing_facts: list[str] = Field(default_factory=list)
    judge_notes: str = ""
    question: str = ""
    category: EvalCategory = "answerable"
    retrieved_sources: list[str] = Field(default_factory=list)


class SystemPromptPatch(StrictModel):
    append_instructions: list[str] = Field(default_factory=list)
    replace_rules: dict[str, str] = Field(default_factory=dict)
    refined_system_prompt: str | None = None


class ToolsPatch(StrictModel):
    add: list[AgentTool] = Field(default_factory=list)
    remove: list[AgentTool] = Field(default_factory=list)


class CriticPatch(StrictModel):
    change_summary: str
    change_reason: str
    targeted_failure_ids: list[str] = Field(default_factory=list)
    retrieval_patch: dict[str, Any] | None = None
    system_prompt_patch: SystemPromptPatch | None = None
    output_contract_patch: dict[str, Any] | None = None
    tools_patch: ToolsPatch | None = None


class IterationLog(StrictModel):
    iteration: int = Field(ge=0)
    agent_version: str
    eval_score: float = Field(ge=0.0, le=1.0)
    critique: str
    changes_made: list[str] = Field(default_factory=list)
    timestamp: str
    score_before: float | None = Field(default=None, ge=0.0, le=1.0)
    score_after: float | None = Field(default=None, ge=0.0, le=1.0)
    targeted_failures: list[str] = Field(default_factory=list)
    change_summary: str = ""
    change_reason: str = ""
    diff: dict[str, Any] = Field(default_factory=dict)
    accepted: bool | None = None
    status: Literal[
        "accepted",
        "reverted_due_to_no_improvement",
        "stopped",
    ] | None = None
