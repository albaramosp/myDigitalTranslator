import dataclasses
from typing import Optional


@dataclasses.dataclass
class Message:
    role: str
    content: Optional[str] = None
    tool_calls: Optional[list] = None
    tool_call_id: Optional[str] = None


@dataclasses.dataclass
class LlmRequest:
    messages: Optional[list[Message]] = None
    json_output: bool = True