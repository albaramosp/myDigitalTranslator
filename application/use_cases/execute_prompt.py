from typing import Any, Generator, Optional, List

from application.ports.llm_client import LlmClient
from domain.llm.llm_response_chunk import LlmResponseChunk
from domain.prompts import Prompt
import logging

from domain.tools import ToolDefinition


class ExecutePrompt:

    def __init__(
            self,
            llm: LlmClient,
            prompt_builder: Prompt
    ):
        self._llm = llm
        self._prompt_builder = prompt_builder

    def execute(self, user_input: str) -> str:
        llm_request = self._prompt_builder.build(user_input)
        llm_response = self._llm.generate(llm_request)
        logger = logging.getLogger("mydigitaltranslator")
        logger.debug(f"Tokens: {llm_response.tokens}")
        return llm_response.content

    def stream(self,
               user_input: str,
               json_output: bool = True,
               tools: Optional[List[ToolDefinition]] = None) -> Generator[LlmResponseChunk, Any, None]:
        llm_request = self._prompt_builder.build(user_input)
        llm_request.json_output = json_output

        for chunk in self._llm.stream(llm_request, tools):
            yield chunk