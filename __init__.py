"""Hermes Postmortem - blameless incident reports for Hermes Agent sessions.

/postmortem reads a session transcript read-only, asks the active model for a report
that cites and quotes real transcript lines, checks every quote against the transcript,
saves a Markdown one-pager, and offers one durable rule that the user applies with
/postmortem apply <n>.
"""

from __future__ import annotations

import logging

from . import schemas
from .service import PostmortemService

logger = logging.getLogger(__name__)

TOOL_NAME = "postmortem"
COMMAND_NAME = "postmortem"
TOOLSET = "postmortem"


def register(ctx) -> None:
    """Wire the postmortem tool and /postmortem command into a Hermes PluginContext."""
    service = PostmortemService(ctx)

    def postmortem_tool(args, *, session_id="", **kwargs):
        try:
            return service.tool(
                args or {},
                session_id=session_id or "",
                platform=kwargs.get("platform") or "",
                source=kwargs.get("source"),
                session_key=kwargs.get("session_key") or "",
            )
        except Exception as exc:  # a plugin bug must not take down the agent loop
            logger.exception("hermes-postmortem: tool error: %s", exc)
            return f"Postmortem failed: {type(exc).__name__}: {exc}"

    def _handle_postmortem(
        raw_args: str, *, session_id: str = "", platform: str = "", source=None, session_key: str = ""
    ) -> str:
        try:
            return service.command(
                raw_args or "",
                session_id=session_id or "",
                platform=platform,
                source=source,
                session_key=session_key or "",
            )
        except Exception as exc:
            logger.exception("hermes-postmortem: command error: %s", exc)
            return f"Postmortem failed: {type(exc).__name__}: {exc}"

    ctx.register_tool(
        name=TOOL_NAME,
        toolset=TOOLSET,
        schema=schemas.POSTMORTEM,
        handler=postmortem_tool,
    )
    ctx.register_command(
        COMMAND_NAME,
        handler=_handle_postmortem,
        description="Write a blameless incident report (postmortem) from a session transcript",
        args_hint="[last | <session-id> | sessions | list | show N | apply N | forget N | help]",
        argument_mode="mixed",
    )
    logger.info("hermes-postmortem: registered tool '%s' and command /%s", TOOL_NAME, COMMAND_NAME)
