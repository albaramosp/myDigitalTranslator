import unittest
from unittest.mock import Mock

from application.ports.tool import Tool, ToolResult
from application.use_cases.autonomous_agent import AutonomousAgent, AgentResult
from application.use_cases.semantic_search import SemanticSearch
from domain.llm.llm_request import Message
from domain.llm.llm_response import LlmResponse
from domain.tools import ToolCall, ToolDefinition


class AutonomousAgentTests(unittest.TestCase):
    def setUp(self):
        self._mocked_llm_client = Mock()
        self._mocked_semantic_search = Mock(SemanticSearch)
        self._mocked_semantic_search.retrieve_relevant_context.return_value = []
        self._mocked_tool = Mock(Tool)
        self._mocked_tool.get_definition.return_value = ToolDefinition(
            name="mocked_tool",
            description="mock",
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
        self._mocked_tool.execute.return_value = ToolResult(
            id="my_tool",
            content="Test result",
            data={}
        )
        self._mocked_tools = [self._mocked_tool]
        self._sut = AutonomousAgent(
            self._mocked_llm_client,
            self._mocked_tools,
            self._mocked_semantic_search
        )

    def test_run_without_using_tools(self):
        self._mocked_llm_client.generate.side_effect = [
            LlmResponse(
                content='{"content": "Model final answer."}',
                tokens=435,
                tool_calls=[])
        ]

        result = self._sut.run("Text", [])

        assert self._mocked_llm_client.generate.call_count == 1
        assert result.answer == '{"content": "Model final answer."}'

    def test_run(self):
        self._mocked_llm_client.generate.side_effect = [
            LlmResponse(
                content=None,
                tokens=435,
                tool_calls=[
                    ToolCall(
                        id='cz2f54jwc',
                        name='mocked_tool',
                        arguments={
                            'user_input': 'Text'
                        }
                    )
                ]),
            LlmResponse(
                content='{"content": "Model final answer."}',
                tokens=435,
                tool_calls=[])
        ]

        result = self._sut.run("Text", [])

        assert self._mocked_llm_client.generate.call_count == 2
        expected_result = AgentResult(
            answer="Model final answer.",
            tool_results=[ToolResult(
                id="my_tool",
                content="Test result",
                data={}
            )]
        )
        assert result.answer == '{"content": "Model final answer."}'
        assert len(result.tool_results) == 1
        assert result.tool_results[0].id == "my_tool"
        assert result.tool_results[0].content == "Test result"

        calls = self._mocked_llm_client.generate.call_args_list
        for call in calls:
            assert Message(
                role='assistant',
                content=None,
                tool_calls=[
                    ToolCall(
                        id='cz2f54jwc',
                        name='mocked_tool',
                        arguments={'user_input': 'Text'})
                ],
                tool_call_id=None
            ) in call.args[0].messages

            assert Message(
                role='tool',
                content="Test result",
                tool_calls=None,
                tool_call_id="cz2f54jwc"
            ) in call.args[0].messages
