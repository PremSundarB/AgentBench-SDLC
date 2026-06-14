from __future__ import annotations

from src.agents.base_agent import BASE_SYSTEM_PROMPT, BaseAgent


class CodeGenerationAgent(BaseAgent):
    name = "code_generation_agent"
    system_prompt = BASE_SYSTEM_PROMPT + """
Focus on translating requirements into simple, correct, typed code.
Check edge cases and API shape."""


class DebuggingAgent(BaseAgent):
    name = "debugging_agent"
    system_prompt = BASE_SYSTEM_PROMPT + """
Act as a debugger: identify the root cause before changing code.
Preserve correct existing behavior."""


class TestGenerationAgent(BaseAgent):
    name = "test_generation_agent"
    system_prompt = BASE_SYSTEM_PROMPT + """
Think like a test engineer. Infer boundary cases and make the implementation robust against them."""


class OptimizationAgent(BaseAgent):
    name = "optimization_agent"
    system_prompt = BASE_SYSTEM_PROMPT + """
Preserve observable behavior while improving asymptotic complexity.
Avoid needless allocation."""


AGENT_CLASSES = {
    CodeGenerationAgent.name: CodeGenerationAgent,
    DebuggingAgent.name: DebuggingAgent,
    TestGenerationAgent.name: TestGenerationAgent,
    OptimizationAgent.name: OptimizationAgent,
}
