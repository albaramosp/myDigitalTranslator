import dataclasses
from typing import List

from domain.tools import ToolCall


@dataclasses.dataclass
class LlmResponse:
    content: str
    tokens: int
    tool_calls: List[ToolCall]