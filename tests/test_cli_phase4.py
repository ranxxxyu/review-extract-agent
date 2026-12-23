"""
第四阶段测试 — 交互式 REPL

测试内容：
1. REPL 内置命令解析逻辑
2. session 历史记录
3. mode 切换
4. interactive 命令 --help
"""

from unittest.mock import patch, MagicMock, PropertyMock

import pytest
from typer.testing import CliRunner

from extract_agent.cli.commands.interactive import (
    _handle_command,
    _cmd_mode,
    _cmd_full,
    _ReplContext,
)
from extract_agent.cli.session import CLISession
from extract_agent.cli.main import app
from extract_agent.config import AgentConfig

runner = CliRunner()


def _make_ctx(session: CLISession) -> _ReplContext:
    """REPL 命令操作的是上下文；这里放入一个已创建的 session"""
    ctx = _ReplContext(config=session.config, mode=session.mode, full=session.full_output)
    ctx.set_session(session)
    return ctx

MOCK_RESULT = {
    "original_text": "测试评论",
    "cleaned_text": "测试评论",
    "keywords": [
        {"keyword": "测试", "reasoning": "测试", "score": 0.9},
    ],
    "sentiment": {"label": "neutral", "confidence": 0.8, "reasoning": "中性"},
    "analysis_complete": True,
    "elapsed_ms": 100,
    "steps": 3,
    "mode": "fast",
}


class TestInteractiveHelp:
    """测试 interactive --help"""

    def test_interactive_help(self):
        result = runner.invoke(app, ["interactive", "--help"])
        assert result.exit_code == 0
        assert "交互" in result.output or "REPL" in result.output


class TestReplCommands:
    """测试 REPL 内置命令"""

    @patch("extract_agent.cli.session.ReviewAnalysisAgent")
    def _make_repl_ctx(self, mock_cls):
        mock_agent = MagicMock()
        mock_agent.run.return_value = MOCK_RESULT
        mock_cls.return_value = mock_agent
        return _make_ctx(CLISession(config=AgentConfig(), mode="agent"))

    def test_exit_command(self):
        ctx = self._make_repl_ctx()
        assert _handle_command("/exit", ctx) is True

    def test_quit_command(self):
        ctx = self._make_repl_ctx()
        assert _handle_command("/quit", ctx) is True

    def test_help_command(self):
        ctx = self._make_repl_ctx()
        assert _handle_command("/help", ctx) is False

    def test_unknown_command(self):
        ctx = self._make_repl_ctx()
        assert _handle_command("/unknown", ctx) is False

    def test_history_command_empty(self):
        ctx = self._make_repl_ctx()
        assert _handle_command("/history", ctx) is False

    def test_session_command(self):
        ctx = self._make_repl_ctx()
        assert _handle_command("/session", ctx) is False

    def test_commands_before_session_created(self):
        """尚未分析时没有 session，命令应正常返回，设置写入上下文"""
        ctx = _ReplContext(config=AgentConfig(), mode="agent", full=False)
        for command in ("/history", "/session", "/mode fast", "/full on"):
            assert _handle_command(command, ctx) is False
        assert ctx.session is None
        assert ctx.mode == "fast"
        assert ctx.full is True


class TestModeSwitch:
    """测试 /mode 命令"""

    @patch("extract_agent.cli.session.ReviewAnalysisAgent")
    def test_switch_to_fast(self, mock_cls):
        mock_cls.return_value = MagicMock()
        session = CLISession(config=AgentConfig(), mode="agent")

        ctx = _make_ctx(session)
        _cmd_mode("fast", ctx)
        assert ctx.mode == "fast"
        assert session.mode == "fast"

    @patch("extract_agent.cli.session.ReviewAnalysisAgent")
    def test_switch_to_agent(self, mock_cls):
        mock_cls.return_value = MagicMock()
        session = CLISession(config=AgentConfig(), mode="fast")

        ctx = _make_ctx(session)
        _cmd_mode("agent", ctx)
        assert ctx.mode == "agent"
        assert session.mode == "agent"

    @patch("extract_agent.cli.session.ReviewAnalysisAgent")
    def test_invalid_mode(self, mock_cls):
        mock_cls.return_value = MagicMock()
        session = CLISession(config=AgentConfig(), mode="agent")

        ctx = _make_ctx(session)
        _cmd_mode("invalid", ctx)
        assert ctx.mode == "agent"
        assert session.mode == "agent"  # 不应改变


class TestFullSwitch:
    """测试 /full 命令"""

    @patch("extract_agent.cli.session.ReviewAnalysisAgent")
    def test_full_on(self, mock_cls):
        mock_cls.return_value = MagicMock()
        session = CLISession(config=AgentConfig(), mode="fast")
        assert session.full_output is False

        ctx = _make_ctx(session)
        _cmd_full("on", ctx)
        assert ctx.full is True
        assert session.full_output is True

    @patch("extract_agent.cli.session.ReviewAnalysisAgent")
    def test_full_off(self, mock_cls):
        mock_cls.return_value = MagicMock()
        session = CLISession(config=AgentConfig(), mode="fast", full_output=True)

        ctx = _make_ctx(session)
        _cmd_full("off", ctx)
        assert ctx.full is False
        assert session.full_output is False

    @patch("extract_agent.cli.session.ReviewAnalysisAgent")
    def test_full_invalid(self, mock_cls):
        mock_cls.return_value = MagicMock()
        session = CLISession(config=AgentConfig(), mode="fast")

        ctx = _make_ctx(session)
        _cmd_full("maybe", ctx)
        assert ctx.full is False
        assert session.full_output is False  # 不应改变


class TestSessionHistory:
    """测试 session 历史记录"""

    @patch("extract_agent.cli.session.ReviewAnalysisAgent")
    def test_history_after_analyze(self, mock_cls):
        mock_agent = MagicMock()
        mock_agent.run.return_value = MOCK_RESULT
        mock_cls.return_value = mock_agent

        session = CLISession(config=AgentConfig(), mode="fast")
        session.analyze("第一条评论")
        session.analyze("第二条评论")

        history = session.get_history_summary()
        assert len(history) == 2
        assert history[0]["index"] == 1
        assert history[1]["index"] == 2
        assert "第一条" in history[0]["text_preview"]

    @patch("extract_agent.cli.session.ReviewAnalysisAgent")
    def test_history_empty(self, mock_cls):
        mock_cls.return_value = MagicMock()
        session = CLISession(config=AgentConfig(), mode="fast")

        history = session.get_history_summary()
        assert len(history) == 0

    @patch("extract_agent.cli.session.ReviewAnalysisAgent")
    def test_session_info_reflects_count(self, mock_cls):
        mock_agent = MagicMock()
        mock_agent.run.return_value = MOCK_RESULT
        mock_cls.return_value = mock_agent

        session = CLISession(config=AgentConfig(), mode="fast")
        session.analyze("评论")
        session.analyze("评论")

        info = session.get_session_info()
        assert info["total_analyzed"] == 2
