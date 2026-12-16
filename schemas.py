"""Tool schema for the postmortem tool."""

POSTMORTEM: dict = {
    "name": "postmortem",
    "description": (
        "Write a blameless postmortem (incident report) for a Hermes session. It reads the "
        "session transcript read-only, cites real transcript lines with [Ln], checks every quote "
        "against the transcript, saves a Markdown one-pager, and offers one durable rule. "
        "Actions: report (draft and save), list (saved reports), show (reprint one), apply "
        "(save that report's rule to memory - only after the user read and approved it), "
        "forget (delete a saved report)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["report", "list", "show", "apply", "forget"],
                "description": "What to do. Default is report.",
            },
            "session_id": {
                "type": "string",
                "description": (
                    "For action=report: a session id or unambiguous prefix, or 'last' for the "
                    "most recently active session. Leave it out to report on the current session."
                ),
            },
            "report_id": {
                "type": "integer",
                "description": "Saved postmortem number for show, apply or forget.",
            },
        },
        "required": ["action"],
    },
}
