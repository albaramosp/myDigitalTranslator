import unittest
from unittest.mock import Mock

from application.use_cases.execute_prompt import ExecutePrompt
from domain.llm.llm_request import LlmRequest, Message
from domain.llm.llm_response import LlmResponse


class ExecutePromptTests(unittest.TestCase):
    def setUp(self):
        self._mocked_llm_client = Mock()
        self._mocked_prompt_builder = Mock()
        self._sut = ExecutePrompt(
            self._mocked_llm_client,
            self._mocked_prompt_builder,
        )


    def test_should_build_prompt_and_send_it_to_llm(self):
        request = LlmRequest(
            messages=[
                Message(
                    role="system",
                    content="system"
                ),
                Message(
                    role="user",
                    content="adapted"
                )
            ]
        )

        response = LlmResponse(
            content="answer",
            tokens=10,
            tool_calls=[]
        )

        self._mocked_prompt_builder.build.return_value = request
        self._mocked_llm_client.generate.return_value = response

        result = self._sut.execute("original")

        # Assert
        assert result == "answer"

        self._mocked_prompt_builder.build.assert_called_once_with("original")
        self._mocked_llm_client.generate.assert_called_once_with(request)