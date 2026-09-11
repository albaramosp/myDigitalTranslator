from application.ports.tool import Tool
from application.use_cases.semantic_search import SemanticSearch
from domain.semantic_chunk import SemanticChunk
from domain.tools import ToolDefinition


class SemanticSearchTool(Tool):
    def __init__(self,
                 semantic_search: SemanticSearch,
                 index: list[SemanticChunk]):
        self._semantic_search = semantic_search
        self._index = index

    def get_definition(self) -> ToolDefinition:
        return ToolDefinition(
            name="answer_user_question_related_to_index",
            description="Performs a semantic search to retrieve information from a context",
            parameters={
                "type": "object",
                "properties": {
                    "user_input": {
                        "type": "string",
                        "description": "User query for the LLM model"
                    }
                },
                "required": ["user_input"]
            }
        )

    def execute(self, **kwargs) -> str:
        return (self._semantic_search.
                semantic_search(kwargs['user_input'], self._index))
