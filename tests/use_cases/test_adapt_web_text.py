import unittest
from unittest.mock import Mock

from application.use_cases.adapt_single_web_text import AdaptSingleWebText
from domain.llm.llm_request import Message
from domain.llm.llm_response import LlmResponse


class AdaptWebTextTests(unittest.TestCase):
    def setUp(self):
        self._mocked_llm_client = Mock()
        self._sut = AdaptSingleWebText(
            self._mocked_llm_client
        )

    def test_adapt_web_text(self):
        self._mocked_llm_client.generate.side_effect = [
            LlmResponse(
                content='{"type": "news", "confidence": 0.95}',
                tokens=100,
                tool_calls=[]
            ),
            LlmResponse(
                content='{"content": "A test news"}',
                tokens=150,
                tool_calls=[]
            )
        ]

        result = self._sut.execute("Text")

        assert self._mocked_llm_client.generate.call_count == 2
        assert result == '{"content": "A test news"}'

        calls = self._mocked_llm_client.generate.call_args_list

        user_messages = [
            message.content
            for message in calls[0].args[0].messages
            if message.role == "user"
        ]

        self.assertEqual(
            ["Text"],
            user_messages,
        )

        user_messages = [
            message.content
            for message in calls[1].args[0].messages
            if message.role == "user"
        ]

        self.assertEqual(
            ["Text"],
            user_messages,
        )