import unittest
from unittest import mock
from unittest.mock import Mock

from application.use_cases.tools.semantic_search_tool import SemanticSearchTool
from domain.tools import ToolDefinition


class SemanticSearchToolTests(unittest.TestCase):
    def setUp(self):
        self._semantic_search = Mock()
        self._semantic_search.semantic_search.return_value = "result"

        self._sut = SemanticSearchTool(self._semantic_search, [])

    def test_get_definition(self):
        result = self._sut.get_definition()
        self.assertEqual(
            ToolDefinition(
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
            ),
            result
        )

    def test_execute(self):
        result = self._sut.execute(**{
            "user_input": "a query",
            "chunks": []
        })

        self.assertEqual("result", result)
        self._semantic_search.semantic_search.assert_called_once_with(
            "a query",
            []
        )