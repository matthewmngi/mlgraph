import unittest
from unittest.mock import AsyncMock, patch

from subagents import builder
from subagents.builder import _apply_source_edits, edit_experiment


class ApplySourceEditsTests(unittest.TestCase):
    def test_applies_multiple_exact_replacements(self):
        source = "epochs = 2\nbatch_size = 8\n"

        updated = _apply_source_edits(
            source,
            [
                {"old_text": "epochs = 2", "new_text": "epochs = 3"},
                {"old_text": "batch_size = 8", "new_text": "batch_size = 16"},
            ],
        )

        self.assertEqual(updated, "epochs = 3\nbatch_size = 16\n")

    def test_rejects_a_snippet_that_does_not_match_exactly_once(self):
        source = "value = 1\nvalue = 1\n"

        with self.assertRaisesRegex(ValueError, "matched 2 times"):
            _apply_source_edits(
                source,
                [{"old_text": "value = 1", "new_text": "value = 2"}],
            )

    def test_edit_tool_requires_replacement_payload(self):
        schema = edit_experiment.args_schema.model_json_schema()

        self.assertIn("edits", schema["required"])


class BuilderEntryPointTests(unittest.IsolatedAsyncioTestCase):
    async def test_main_returns_agent_and_recursion_limit_config(self):
        expected_agent = object()
        with patch.object(
            builder, "create_builder_agent", new=AsyncMock(return_value=expected_agent)
        ):
            agent, config = await builder.main()

        self.assertIs(agent, expected_agent)
        self.assertEqual(config["recursion_limit"], builder.MAX_GRAPH_STEPS)
        self.assertTrue(config["configurable"]["thread_id"])


if __name__ == "__main__":
    unittest.main()
