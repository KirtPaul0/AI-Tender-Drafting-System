"""
Gemini LLM Client
=================

Reusable Google Gemini API client for tender drafting and RAG generation.
Replaces the local Ollama LLM configuration.
"""

import json
from typing import Optional, Type, TypeVar

from google import genai
from google.genai import types
from pydantic import BaseModel

from app.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)
T = TypeVar("T", bound=BaseModel)


class GeminiLLMClient:
    """
    Wrapper around the official Google GenAI SDK (`google-genai`).
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ):
        self.api_key = (api_key if api_key is not None else settings.GEMINI_API_KEY).strip()
        if not self.api_key:
            raise ValueError(
                "GEMINI_API_KEY is not set. Add GEMINI_API_KEY=<your_key> to your .env file "
                "(get a free key from Google AI Studio: https://aistudio.google.com/apikey)."
            )

        self.model = model or settings.GEMINI_MODEL
        self.temperature = (
            temperature if temperature is not None else settings.LLM_TEMPERATURE
        )
        self.max_output_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else settings.LLM_MAX_OUTPUT_TOKENS
        )

        self.client = genai.Client(api_key=self.api_key)
        logger.info(f"Initialized GeminiLLMClient with model: {self.model}")

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> str:
        """
        Generate text from a prompt using the configured Gemini model.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=(
                temperature if temperature is not None else self.temperature
            ),
            max_output_tokens=(
                max_output_tokens
                if max_output_tokens is not None
                else self.max_output_tokens
            ),
        )

        logger.info(f"Sending request to Gemini model '{self.model}'...")
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )

        text = (response.text or "").strip()
        if not text:
            raise RuntimeError("Gemini API returned an empty response.")

        return text

    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> T:
        """
        Generate a schema-validated Pydantic object from Gemini JSON output.
        Uses JSON mode + client-side Pydantic validation for fast, reliable responses.
        """
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        schema_json = json.dumps(response_schema.model_json_schema(), indent=2)
        schema_guidance = (
            "Return valid JSON matching this JSON Schema exactly (no markdown fences, no extra text):\n"
            f"{schema_json}"
        )
        full_system = (
            f"{system_instruction.strip()}\n\n{schema_guidance}"
            if system_instruction
            else schema_guidance
        )

        config = types.GenerateContentConfig(
            system_instruction=full_system,
            temperature=(
                temperature if temperature is not None else self.temperature
            ),
            max_output_tokens=(
                max_output_tokens
                if max_output_tokens is not None
                else self.max_output_tokens
            ),
            response_mime_type="application/json",
        )

        logger.info(
            f"Sending structured request ({response_schema.__name__}) to Gemini model '{self.model}'..."
        )
        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=config,
        )

        text = (response.text or "").strip()
        if not text:
            raise RuntimeError("Gemini API returned an empty structured response.")
        if text.startswith("```"):
            text = text.strip("`").removeprefix("json").strip()
        return response_schema.model_validate_json(text)

    def generate_with_context(
        self,
        query: str,
        context: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> str:
        """
        Generate a response grounded in retrieved GCC/procurement/template context.
        """
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")

        default_system = (
            "You are an expert public procurement and tender drafting assistant. "
            "Draft accurate, well-structured tender sections grounded strictly in "
            "the provided GCC, procurement manual, and reference template context."
        )

        prompt = (
            "### Retrieved Reference Context\n"
            f"{context.strip() if context else 'No context provided.'}\n\n"
            "### Task / Query\n"
            f"{query.strip()}"
        )

        return self.generate(
            prompt=prompt,
            system_instruction=system_instruction or default_system,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        )
