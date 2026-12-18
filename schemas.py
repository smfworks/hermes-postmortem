"""Tool schema for the postmortem tool."""

POSTMORTEM: dict = {
    "name": "postmortem",
    "description": (
        "Write a blameless postmortem (incident report) for a Hermes session. It reads the "
        "session transcript read-only, cites real transcript lines with [Ln], checks every quote "
        "against the transcript, saves a Markdown one-pager, and offers one durable rule. "
        "Actions: report (draft and save), list (saved reports), show (reprint one). The tool is "
        "read-only: saving the rule to memory (/postmortem apply N) and deleting a report "
        "(/postmortem forget N) run only when the user types them."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["report", "list", "show"],
                "description": "What to do. Default is report.",
            },
            "session_id": {
                "type": "string",
                "description": (
                    "For action=report: a session id or unambiguous prefix from the current chat, or "
                    "'last' for the most recently active session in this chat. Leave it out to report "
                    "on the current session."
                ),
            },
            "report_id": {
                "type": "integer",
                "description": "Saved postmortem number for show.",
            },
        },
        "required": ["action"],
    },
}
