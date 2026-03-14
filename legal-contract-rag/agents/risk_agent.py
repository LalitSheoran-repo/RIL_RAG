"""
Risk agent: identifies legal and financial risks from Acme Corp's perspective.

Invoked selectively for queries classified as RISK_ANALYSIS by the orchestrator.
Uses low temperature (0.1) for consistent, reliable risk identification.
Output: structured risk flags (SEVERITY: description [citation]) + summary paragraph.
"""

from agents.llm import LLMClient
from config import settings
from prompts.templates import RISK_SYSTEM_PROMPT, RISK_USER_PROMPT


class RiskAgent:
    """Identifies and rates legal/financial risks in contract clauses."""

    def __init__(self):
        self.llm = LLMClient()
        self.temperature = settings.TEMPERATURE["risk"]

    def assess_risks(self, query: str, context: str) -> str:
        """
        Analyze contract excerpts for risks to Acme Corp.

        Args:
            query: user's risk-related question
            context: formatted chunk text from the retrieval agent
        """
        user_prompt = RISK_USER_PROMPT.format(context=context, query=query)
        return self.llm.call(
            system_prompt=RISK_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=self.temperature,
        )
