"""
AI Agent 核心模块 - 基于 LangChain 构建的智能体

功能:
- 思维链推理 (Chain-of-Thought)
- 多轮对话记忆 (Conversation Memory)
- 工具调用与任务拆解 (Tool Use & Task Decomposition)
- 支持多种模型后端 (GGUF / OpenAI / Ollama)
"""

import logging
from typing import Any, AsyncIterator, Dict, List, Optional

from langchain.agents import AgentExecutor, create_react_agent
from langchain.callbacks.base import BaseCallbackHandler
from langchain.prompts import PromptTemplate
from langchain_core.language_models import BaseLLM
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import BaseTool

from config.settings import settings
from src.agent.memory import MemoryManager
from src.agent.tools import get_agent_tools

logger = logging.getLogger(__name__)


# ============================================
# ReAct Agent Prompt 模板（中英双语）
# ============================================

REACT_PROMPT_TEMPLATE = """你是一个智能AI助手。请严格按照以下格式思考和回答。

可用工具:
{tools}

工具名称: {tool_names}

严格遵循以下格式（非常重要）:

Question: 用户的问题
Thought: 我需要做什么
Action: the tool name (must be one of: {tool_names})
Action Input: the input to the tool
Observation: 工具返回的结果
... (这个 Thought/Action/Action Input/Observation 可以重复多次)
Thought: 我现在知道最终答案了
Final Answer: 对用户问题的最终回答

注意:
- Action 行只能写工具名称，不能包含任何输入参数
- Action Input 行写工具的输入参数
- 这两个必须分开写在两行
- Final Answer 必须用中文回答

开始!

{chat_history}
Question: {input}
{agent_scratchpad}"""


class AgentCallbackHandler(BaseCallbackHandler):
    """Agent 执行回调处理器 - 用于日志和调试"""

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.current_thoughts: List[str] = []
        self.tool_calls: List[Dict[str, Any]] = []

    def on_agent_action(self, action, **kwargs):
        """Agent 调用工具时的回调"""
        if self.verbose:
            logger.info(
                f"🤔 Thought: {action.log.split('Action:')[0].strip() if 'Action:' in action.log else action.log[:200]}"
            )
            logger.info(f"🔧 Tool Call: {action.tool} | Input: {action.tool_input}")
        self.tool_calls.append({
            "tool": action.tool,
            "input": action.tool_input,
            "log": action.log,
        })

    def on_tool_end(self, output, **kwargs):
        """工具执行完成的回调"""
        if self.verbose:
            # 截断过长输出
            output_str = str(output)[:300] + "..." if len(str(output)) > 300 else str(output)
            logger.info(f"📋 Observation: {output_str}")

    def on_agent_finish(self, finish, **kwargs):
        """Agent 完成推理的回调"""
        if self.verbose:
            logger.info(f"✅ Final Answer: {finish.return_values.get('output', '')[:200]}")


class AIAgent:
    """
    AI 智能体主类

    集成了:
    - LangChain ReAct Agent（思维链推理 + 行动）
    - 对话记忆管理
    - 工具调用（RAG搜索、任务拆解等）

    使用示例:
        agent = AIAgent(llm=my_llm, tools=my_tools)
        response = agent.chat("请帮我分析这份文档")
    """

    def __init__(
        self,
        llm: BaseLLM,
        tools: Optional[List[BaseTool]] = None,
        memory_manager: Optional[MemoryManager] = None,
        verbose: bool = None,
    ):
        """
        初始化 AI Agent

        Args:
            llm: LangChain 兼容的大语言模型
            tools: 可选工具列表（默认加载内置工具）
            memory_manager: 可选对话记忆管理器
            verbose: 是否输出详细日志（默认读取配置）
        """
        self.llm = llm
        self.verbose = verbose if verbose is not None else settings.VERBOSE

        # 工具
        self.tools = tools or get_agent_tools()

        # 对话记忆
        self.memory_manager = memory_manager or MemoryManager()

        # 回调处理器
        self.callback = AgentCallbackHandler(verbose=self.verbose)

        # 构建 Prompt
        self.prompt = PromptTemplate.from_template(REACT_PROMPT_TEMPLATE)

        # 构建 Agent
        self.agent = create_react_agent(
            llm=self.llm,
            tools=self.tools,
            prompt=self.prompt,
        )

        # 构建 Agent 执行器
        # 注: verbose=False 避免 LangChain 0.2.x 的 StdOutCallbackHandler bug
        # 日志输出由自定义 AgentCallbackHandler 处理
        self.executor = AgentExecutor(
            agent=self.agent,
            tools=self.tools,
            memory=self.memory_manager.conversation_memory,
            verbose=False,
            handle_parsing_errors=True,
            max_iterations=settings.MAX_ITERATIONS,
            callbacks=[self.callback],
            return_intermediate_steps=True,
        )

        logger.info(f"AI Agent 初始化完成 | 模型后端: {settings.MODEL_BACKEND}")
        logger.info(f"已加载 {len(self.tools)} 个工具")
        logger.info(f"记忆类型: {settings.MEMORY_TYPE} | 最大轮次: {settings.MAX_ITERATIONS}")

    def chat(self, query: str) -> Dict[str, Any]:
        """
        执行单轮对话

        Args:
            query: 用户输入问题

        Returns:
            {
                "query": str,           # 原始问题
                "answer": str,          # Agent 最终回答
                "intermediate_steps": list,  # 中间推理步骤
                "tool_calls": list,     # 工具调用记录
            }
        """
        logger.info(f"📝 User Query: {query}")

        try:
            result = self.executor.invoke({"input": query})
            answer = result.get("output", "")
            tool_calls = self.callback.tool_calls

            # 自动保存本轮对话到 SQLite
            try:
                self.memory_manager.add_exchange(query, answer, tool_calls)
            except Exception as e:
                logger.debug(f"保存对话到 SQLite 失败: {e}")

            return {
                "query": query,
                "answer": answer,
                "intermediate_steps": result.get("intermediate_steps", []),
                "tool_calls": tool_calls,
            }
        except Exception as e:
            logger.error(f"Agent 执行出错: {e}")
            error_answer = f"抱歉，处理您的问题时出现了错误: {str(e)}"
            # 保存错误信息
            try:
                self.memory_manager.add_exchange(query, error_answer)
            except Exception:
                pass
            return {
                "query": query,
                "answer": error_answer,
                "intermediate_steps": [],
                "tool_calls": [],
            }
        finally:
            # 重置工具调用记录
            self.callback.tool_calls = []

    async def achat(self, query: str) -> Dict[str, Any]:
        """异步对话接口"""
        logger.info(f"📝 User Query (async): {query}")

        try:
            result = await self.executor.ainvoke({"input": query})
            answer = result.get("output", "")
            tool_calls = self.callback.tool_calls

            # 自动保存本轮对话到 SQLite
            try:
                self.memory_manager.add_exchange(query, answer, tool_calls)
            except Exception as e:
                logger.debug(f"保存对话到 SQLite 失败: {e}")

            return {
                "query": query,
                "answer": answer,
                "intermediate_steps": result.get("intermediate_steps", []),
                "tool_calls": tool_calls,
            }
        except Exception as e:
            logger.error(f"Agent 执行出错: {e}")
            error_answer = f"处理出错: {str(e)}"
            try:
                self.memory_manager.add_exchange(query, error_answer)
            except Exception:
                pass
            return {
                "query": query,
                "answer": error_answer,
                "intermediate_steps": [],
                "tool_calls": [],
            }
        finally:
            self.callback.tool_calls = []

    def chat_stream(self, query: str):
        """流式对话（生成器）"""
        # 注: 当前 ReAct Agent 不原生支持流式输出
        # 对于流式需求，建议直接使用 LLM chain 而非 Agent
        result = self.chat(query)
        # 按句子分块模拟流式
        answer = result["answer"]
        for sentence in answer.replace("。", "。\n").split("\n"):
            if sentence.strip():
                yield sentence.strip()

    def reset_memory(self):
        """重置对话记忆"""
        self.memory_manager.clear()
        logger.info("对话记忆已重置")

    def get_memory_summary(self) -> str:
        """获取对话记忆摘要"""
        return self.memory_manager.get_summary()

    @property
    def conversation_history(self) -> List[Dict[str, str]]:
        """获取对话历史"""
        return self.memory_manager.get_history()

    @property
    def session_id(self) -> Optional[str]:
        """获取当前 SQLite 会话 ID"""
        return self.memory_manager.session_id

    def get_db(self):
        """获取数据库实例（供 CLI 使用）"""
        return self.memory_manager.db


__all__ = ["AIAgent", "AgentCallbackHandler"]
