"""RAG question answering. Provider-independent: depends only on LLMProvider and Retriever."""
from __future__ import annotations

from core.citation_validator import parse_llm_json, validate_answer
from core.models import Answer
from core.prompts import RETRY_REMINDER, SYSTEM_PROMPT, build_user_prompt
from core.retrieval import Retriever
from providers.base import LLMProvider


class QAEngine:
    def __init__(self, retriever: Retriever, provider: LLMProvider,
                 temperature: float = 0.0, max_tokens: int = 1024):
        self.retriever, self.provider = retriever, provider
        self.temperature, self.max_tokens = temperature, max_tokens

    def ask(self, question: str) -> Answer:
        """Return a verified Answer, or the exact abstention. ProviderError propagates
        (an outage is not the same as 'not in document')."""
        if not question or not question.strip():
            return Answer.abstain()
        retrieved = self.retriever.retrieve(question)
        if not retrieved:
            return Answer.abstain()  # nothing relevant: do not even call the LLM

        user_prompt = build_user_prompt(question, retrieved)
        parsed = None
        for attempt in range(2):
            prompt = user_prompt if attempt == 0 else f"{user_prompt}\n{RETRY_REMINDER}"
            raw = self.provider.generate(SYSTEM_PROMPT, prompt, temperature=self.temperature,
                                         max_tokens=self.max_tokens)
            parsed = parse_llm_json(raw)
            if parsed is not None:
                break
        return validate_answer(parsed, retrieved)
