"""Regression tests for Converge ordering-inefficiency detection."""

import unittest

from agent_trajviz.converge.alignment import align_trajectories
from agent_trajviz.converge.canonical import CanonicalAction
from agent_trajviz.converge.divergence import classify_divergences


def _actions(*targets: str) -> list[CanonicalAction]:
    return [
        CanonicalAction(
            step_index=index,
            action_type="COMMAND",
            target=target,
            effect_label="survived",
        )
        for index, target in enumerate(targets)
    ]


def _classify(
    reference: list[CanonicalAction],
    compared: list[CanonicalAction],
) -> list[dict]:
    alignment = align_trajectories(reference, compared)
    extra = [compared[index] for index in alignment["extra"]]
    matched = [compared[index] for _, index in alignment["matched_pairs"]]
    return classify_divergences(
        extra,
        matched,
        compared,
        matched_pairs=alignment["matched_pairs"],
        reference_actions=reference,
    )


class OrderingInefficiencyTests(unittest.TestCase):
    def test_substantial_reordering_is_detected_after_monotonic_alignment(self):
        reference = _actions("a", "b", "c", "d", "e")
        compared = _actions("e", "d", "c", "b", "a")

        patterns = _classify(reference, compared)
        ordering = [p for p in patterns if p["type"] == "ordering_inefficiency"]

        self.assertEqual(len(ordering), 1)
        self.assertIn("10 inversions", ordering[0]["evidence"][0])
        self.assertIn("5 unique common actions", ordering[0]["evidence"][0])

    def test_minor_reordering_stays_below_threshold(self):
        reference = _actions("a", "b", "c", "d", "e")
        compared = _actions("a", "c", "b", "d", "e")

        patterns = _classify(reference, compared)

        self.assertNotIn("ordering_inefficiency", {p["type"] for p in patterns})

    def test_reordering_at_thirty_percent_threshold_is_detected(self):
        reference = _actions("a", "b", "c", "d", "e")
        compared = _actions("b", "c", "d", "a", "e")

        patterns = _classify(reference, compared)
        ordering = next(p for p in patterns if p["type"] == "ordering_inefficiency")

        self.assertIn("3 inversions", ordering["evidence"][0])
        self.assertIn("threshold 3", ordering["evidence"][0])

    def test_duplicate_actions_count_once(self):
        reference = _actions("a", "b", "c", "d")
        compared = _actions("d", "d", "c", "b", "a", "a")

        patterns = _classify(reference, compared)
        ordering = next(p for p in patterns if p["type"] == "ordering_inefficiency")

        self.assertIn("6 inversions", ordering["evidence"][0])
        self.assertIn("4 unique common actions", ordering["evidence"][0])
        self.assertEqual(len(ordering["steps"]), 4)

    def test_reference_actions_remains_optional_for_legacy_callers(self):
        compared = _actions("c", "b", "a")

        patterns = classify_divergences([], [], compared, matched_pairs=[])

        self.assertNotIn("ordering_inefficiency", {p["type"] for p in patterns})


class WeightedAlignmentTests(unittest.TestCase):
    """Recall and precision are cost-weighted, so the matching must maximise matched cost."""

    @staticmethod
    def _run(*calls):
        import agent_trajviz as tv

        return tv.Trajectory.from_steps([
            {"role": "user", "text_preview": "fix it"},
            *({"role": "assistant", "tokens": {"input": tokens, "output": 0},
               "tool_calls": [{"tool_name": tool, "input": inp, "output": "ok", "status": "success"}]}
              for tool, inp, tokens in calls),
        ])

    def test_alignment_f1_does_not_depend_on_which_run_is_the_reference(self):
        import agent_trajviz as tv

        read = ("Read", {"file_path": "/repo/app.py"}, 100)
        test = ("Bash", {"command": "pytest -q"}, 10000)
        first, second = self._run(read, test), self._run(test, read)
        # Only one pair can match in order; the 10,000-token test run is the one to keep.
        for reference, compared in ((first, second), (second, first)):
            with self.subTest(reference=reference is first):
                alignment = tv.compare(reference, compared)["alignment"]
                self.assertEqual(alignment["alignment_f1"], 0.9901)

    def test_equal_matched_cost_ties_are_symmetric(self):
        import agent_trajviz as tv

        def read(path, tokens):
            return "Read", {"file_path": f"/repo/{path}.py"}, tokens

        first = self._run(read("b", 5), read("a", 10))
        second = self._run(read("a", 5), read("b", 10), read("c", 5))
        # Either a or b has matched cost 15. Directional DP tie-breaking used
        # to choose different matches, producing F1 0.4 versus 0.3636.
        forward = tv.compare(first, second)["alignment"]
        backward = tv.compare(second, first)["alignment"]
        self.assertEqual(forward["alignment_f1"], backward["alignment_f1"])
        self.assertEqual(forward["reference_recall"], backward["behavioral_precision"])
        self.assertEqual(forward["behavioral_precision"], backward["reference_recall"])

    def test_weighted_matching_transposes_when_runs_are_swapped(self):
        from random import Random

        from agent_trajviz.converge.canonical import ActionCost

        rng = Random(26)
        for _ in range(200):
            def actions():
                return [CanonicalAction(
                    action_type="FILE_READ", target=rng.choice("abc"),
                    cost=ActionCost(token_share=rng.choice([0, 1, 2, 5, 10])),
                ) for _ in range(rng.randint(1, 6))]

            first, second = actions(), actions()
            forward = align_trajectories(first, second)
            backward = align_trajectories(second, first)
            self.assertEqual(forward["matched_pairs"], [(j, i) for i, j in backward["matched_pairs"]])
            self.assertEqual(forward["unrecovered"], backward["extra"])


if __name__ == "__main__":
    unittest.main()
