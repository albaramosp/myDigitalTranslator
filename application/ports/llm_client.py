import json
from abc import ABC, abstractmethod
from typing import Iterator, List, Optional

from domain.llm.llm_request import LlmRequest, Message
from domain.llm.llm_response import LlmResponse
from domain.llm.llm_response_chunk import LlmResponseChunk
from domain.tools import ToolDefinition


class LlmClient(ABC):
    @property
    def model(self) -> str:
        return self._model

    @model.setter
    def model(self, model: str):
        self._model = model

    @abstractmethod
    def generate(self, request: LlmRequest, tools: Optional[List[ToolDefinition]] = None) -> LlmResponse:
        pass

    @abstractmethod
    def stream(self, request: LlmRequest, tools: Optional[List[ToolDefinition]] = None) -> Iterator[LlmResponseChunk]:
        ...

    @staticmethod
    def parse_message(message: Message) -> dict:
        if message.role == "assistant" and message.tool_calls:
            return {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments)
                        }
                    }
                    for tc in message.tool_calls
                ]
            }

        if message.role == "tool":
            return {
                "role": "tool",
                "tool_call_id": message.tool_call_id,
                "content": message.content
            }

        return {
            "role": message.role,
            "content": message.content
        }

    @staticmethod
    def parse_tools(tools: Optional[List[ToolDefinition]] = None):
        if not tools:
            return None

        x =  [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters
                }
            } for t in tools
        ]

        return x