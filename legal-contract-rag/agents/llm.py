import openai

from config import settings


class LLMClient:
    """Shared OpenAI Chat Completions client used by all agents."""

    def __init__(self):
        if not settings.OPENAI_API_KEY:
            raise ValueError("OPENAI_API_KEY not set. Add it to your .env file.")

        self.client = openai.OpenAI(api_key=settings.OPENAI_API_KEY)
        self.model = settings.OPENAI_MODEL

    def call(self, system_prompt: str, user_prompt: str, temperature: float = 0.2) -> str:
        """
        Send a system + user message to the LLM and return the response text.

        Args:
            system_prompt: agent's role, instructions, and examples
            user_prompt: per-query context and question
            temperature: controls randomness (each agent uses its own value)
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
            )
            return response.choices[0].message.content
        except openai.AuthenticationError:
            raise ValueError("Invalid OpenAI API key. Check your .env file.")
        except openai.APIError as e:
            raise RuntimeError(f"OpenAI API error: {e}") from e
        except Exception as e:
            raise RuntimeError(f"LLM call failed: {e}") from e
