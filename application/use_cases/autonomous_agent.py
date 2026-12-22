import logging
from typing import List
from dataclasses import dataclass

from application.ports.llm_client import LlmClient
from application.ports.tool import Tool, ToolResult
from application.use_cases.semantic_search import SemanticSearch
from domain.llm.llm_request import Message
from domain.prompts import AutonomousAgentPrompt


@dataclass
class AgentResult:
    answer: str
    tool_results: list[ToolResult]


class AutonomousAgent:
    def __init__(self,
                 llm_client: LlmClient,
                 tools: List[Tool],
                 semantic_search: SemanticSearch):
        self._llm_client = llm_client
        self._semantic_search = semantic_search
        self._tools = {tool.get_definition().name: tool for tool in tools}
        self._tool_definitions = [tool.get_definition() for tool in tools]
        self._chunks = []


    def run(self, user_query: str, urls: List[str]) -> AgentResult:
        prompt = AutonomousAgentPrompt()
        context_block = "\n---\n".join(urls)
        compound_query = f"Context: {context_block}\n User query: {user_query}"
        llm_request = prompt.build(compound_query)

        # Turn 1: the model decides
        llm_response = self._llm_client.generate(llm_request, self._tool_definitions)
        logger = logging.getLogger("mydigitaltranslator")
        logger.debug(f"Tokens: {llm_response.tokens}")
        tool_results = []

        if llm_response.tool_calls:
            llm_request.messages.append(Message(
                role="assistant",
                content=llm_response.content,
                tool_calls=llm_response.tool_calls
            ))

            # Turn 2: code execution
            for tool_call in llm_response.tool_calls:
                name = tool_call.name
                args = tool_call.arguments

                result = self._tools[name].execute(**args)
                tool_results.append(result)

                llm_request.messages.append(Message(
                    role="tool",
                    content=result.content,
                    tool_call_id=tool_call.id
                ))

            # Turn 3: final answer
            llm_response = self._llm_client.generate(llm_request)

        return AgentResult(
            answer = llm_response.content,
            tool_results=tool_results
        )

