import unittest
from contextlib import redirect_stdout
from io import StringIO

from langchain_core.messages import AIMessage

from subagents.observability import log_model_response


class ModelResponseLoggingTests(unittest.TestCase):
    def test_logs_visible_text_and_tool_arguments_together(self):
        response = AIMessage(
            content="I will check a recent source for this claim.",
            tool_calls=[
                {
                    "name": "search",
                    "args": {"query": "recent source"},
                    "id": "call-1",
                    "type": "tool_call",
                }
            ],
        )
        output = StringIO()

        with redirect_stdout(output):
            log_model_response("RESEARCHER", response)

        logged = output.getvalue()
        self.assertIn("I will check a recent source for this claim.", logged)
        self.assertIn('"query": "recent source"', logged)

    def test_logs_when_tool_call_has_no_visible_text(self):
        response = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "search",
                    "args": {"query": "claim"},
                    "id": "call-2",
                    "type": "tool_call",
                }
            ],
        )
        output = StringIO()

        with redirect_stdout(output):
            log_model_response("RESEARCHER", response)

        self.assertIn("<no user-visible text>", output.getvalue())


if __name__ == "__main__":
    unittest.main()
