import logging
from typing import List

from application.ports.llm_client import LlmClient
from application.ports.tool import Tool
from application.use_cases.semantic_search import SemanticSearch
from domain.llm.llm_request import Message
from domain.prompts import AutonomousAgentPrompt
from domain.semantic_chunk import SemanticChunk


class AutonomousAgent:
    def __init__(self,
                 llm_client: LlmClient,
                 tools: List[Tool],
                 semantic_search: SemanticSearch):
        self._llm_client = llm_client
        self._semantic_search = semantic_search
        self._tools = {tool.get_definition().name: tool for tool in tools}
        self._tool_definitions = [tool.get_definition() for tool in tools]


    def run(self, user_query: str, index: List[SemanticChunk]):
        prompt = AutonomousAgentPrompt()
        relevant_chunks = self._semantic_search.retrieve_relevant_context(user_query, index, 3)
        context_block = "\n---\n".join(relevant_chunks)
        compound_query = f"Context: {context_block}\n User query: {user_query}"
        llm_request = prompt.build(compound_query)

        # Turn 1: the model decides
        llm_response = self._llm_client.generate(llm_request, self._tool_definitions)
        logger = logging.getLogger("mydigitaltranslator")
        logger.debug(f"Tokens: {llm_response.tokens}")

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

                llm_request.messages.append(Message(
                    role="tool",
                    content=result,
                    tool_call_id=tool_call.id
                ))

            # Turn 3: final answer
            llm_response = self._llm_client.generate(llm_request)

        return llm_response.content

