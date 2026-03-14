from agents.llm import LLMClient
from config import settings
from prompts.templates import ANALYSIS_SYSTEM_PROMPT, ANALYSIS_USER_PROMPT


class AnalysisAgent:
    """Produces grounded, cited answers from retrieved contract chunks."""

    def __init__(self):
        self.llm = LLMClient()
        self.temperature = settings.TEMPERATURE["analysis"]

    def analyze(self, query: str, context: str) -> str:
        """
        Generate an answer grounded in the provided contract excerpts.

        Args:
            query: user's question (or reformulated query from orchestrator)
            context: formatted chunk text from the retrieval agent
        """
        user_prompt = ANALYSIS_USER_PROMPT.format(context=context, query=query)
        return self.llm.call(
            system_prompt=ANALYSIS_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=self.temperature,
        )
