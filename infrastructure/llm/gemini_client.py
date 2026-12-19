import json
import logging
from typing import Iterator, List, Optional

from google import genai
from google.genai import types
from openai import OpenAI
from openai.types.chat import ChatCompletion

from application.ports.llm_client import LlmClient
from dotenv import load_dotenv
import os

from domain.llm.llm_request import LlmRequest, Message
from domain.llm.llm_response import LlmResponse
from domain.llm.llm_response_chunk import LlmResponseChunk
from domain.tools import ToolDefinition, ToolCall


class GeminiLlmClient(LlmClient):

    def __init__(self):
        load_dotenv()
        GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
        self._client = genai.Client()
        self.model = os.getenv("GEMINI_MODEL")

    def generate(self, request: LlmRequest, tools: Optional[List[ToolDefinition]] = None):
        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=[msg.content for msg in request.messages if msg.role == "user"][0],
                config=genai.types.GenerateContentConfig(
                    system_instruction=[msg.content for msg in request.messages if msg.role == "system"][0],
                    response_mime_type="application/json",
                    tools=self.parse_tools(tools)
                ))
            tool_calls: List[ToolCall] = []
            for fc in response.function_calls or []:
                tool_calls.append(
                    ToolCall(
                        id=fc.id,
                        name=fc.name,
                        arguments=dict(fc.args or {}),  # Already a dict (do NOT use json.loads)
                    )
                )
            return LlmResponse(
                content=response.text,
                tokens=response.usage_metadata.total_token_count,
                tool_calls=tool_calls
            )

        except Exception as e:
            logger = logging.getLogger("myDigitalTranslator")
            logger.error(f"Gemini failed: {e}")

    @staticmethod
    def parse_tools(tools: Optional[List[ToolDefinition]] = None):
        if not tools:
            return None

        return [types.Tool(function_declarations=[
            types.FunctionDeclaration(
                name=tool.name,
                description=tool.description,
                parameters_json_schema=tool.parameters,
            )
            for tool in tools
        ])]

    def stream(self, request: LlmRequest, tools: Optional[List[ToolDefinition]] = None)-> Iterator[LlmResponseChunk]:
        try:
            response = self._client.models.generate_content_stream(
                model=self.model,
                contents=[msg.content for msg in request.messages if msg.role == "user"][0],
                config=genai.types.GenerateContentConfig(
                    system_instruction=[msg.content for msg in request.messages if msg.role == "system"][0],
                    response_mime_type="application/json" if request.json_output else None,
                    tools=self.parse_tools(tools)
                )
            )

            for chunk in response:
                partial_text = chunk.text

                if partial_text:
                    yield LlmResponseChunk(
                        content=partial_text
                    )

        except Exception as e:
            logger = logging.getLogger("myDigitalTranslator")
            logger.error(f"Gemini failed: {e}")