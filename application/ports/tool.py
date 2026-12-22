import abc
from dataclasses import dataclass
from domain.tools import ToolDefinition


@dataclass
class ToolResult:
    id: str
    content: str
    data: dict


class Tool(abc.ABC):
    @abc.abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        ...

    @abc.abstractmethod
    def get_definition(self) -> ToolDefinition:
        pass