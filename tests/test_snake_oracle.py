"""Oracle, prompt-perturbation, and split-policy tests for snake.v1."""

from __future__ import annotations

import random
import unittest

from data.generators import snake
from data.perturb import number_words


def _representations(x: int, y: int) -> set[str]:
    return {
        f"({x}, {y})",
        f"x={x}, y={y}",
        f"{x}, {y}",
        f"{x} by {y}",
        f"(0x{x:02x}, 0x{y:02x})",
        f"({number_words(x)}, {number_words(y)})",
        f"col {x}, row {y}",
        f"{x}/{y}",
        f"[{x}, {y}]",
        f"x {x}, y {y}",
    }


class SnakeOracleTests(unittest.TestCase):
    def test_make_state_deterministic(self) -> None:
        a = snake.make_state(random.Random("seed"))
        b = snake.make_state(random.Random("seed"))
        self.assertEqual(a, b)

    def test_states_are_solvable_and_well_formed(self) -> None:
        rng = random.Random(123)
        for _ in range(300):
            state = snake.make_state(rng)
            self.assertTrue(snake.in_bounds(state.head))
            self.assertTrue(snake.in_bounds(state.apple))
            self.assertNotIn(state.head, state.body)
            self.assertNotIn(state.apple, state.body)
            self.assertNotEqual(state.head, state.apple)
            self.assertGreaterEqual(len(state.body), snake.BODY_MIN)
            self.assertLessEqual(len(state.body), snake.BODY_MAX)
            self.assertEqual(len(set(state.body)), len(state.body))
            # Body is contiguous and the neck is directly behind the head.
            chain = (state.head,) + state.body
            for a, b in zip(chain, chain[1:]):
                self.assertEqual(snake.manhattan(a, b), 1)
            self.assertEqual(
                state.body[0],
                snake.step(state.head, snake.OPPOSITE[state.direction]),
            )
            self.assertGreaterEqual(len(snake.legal_candidates(state)), 1)
            move, cell = snake.greedy_move(state)
            self.assertIn(move, snake.MOVE_OPTIONS)
            self.assertTrue(snake.in_bounds(cell))
            self.assertNotIn(cell, state.body)

    def test_greedy_move_minimizes_distance_and_breaks_ties(self) -> None:
        rng = random.Random(456)
        for _ in range(300):
            state = snake.make_state(rng)
            candidates = snake.legal_candidates(state)
            best_distance = min(
                snake.manhattan(cell, state.apple) for _, cell in candidates
            )
            move, cell = snake.greedy_move(state)
            self.assertEqual(snake.manhattan(cell, state.apple), best_distance)
            tied = [
                candidate_move
                for candidate_move, candidate_cell in candidates
                if snake.manhattan(candidate_cell, state.apple) == best_distance
            ]
            preference = {"forward": 0, "left": 1, "right": 2}
            self.assertEqual(move, min(tied, key=lambda m: preference[m]))

    def test_sprint_rule(self) -> None:
        rng = random.Random(789)
        for _ in range(300):
            state = snake.make_state(rng)
            expected = (
                snake.manhattan(state.head, state.apple)
                >= snake.SPRINT_MIN_DISTANCE
                and len(snake.legal_candidates(state)) >= snake.SPRINT_MIN_SAFE_MOVES
            )
            self.assertEqual(snake.sprint_target(state), expected)

    def test_oracle_shape_and_ranges(self) -> None:
        rng = random.Random(999)
        for _ in range(100):
            state = snake.make_state(rng)
            values = snake.oracle_values(state)
            self.assertEqual(list(values), ["move", "sprint", "target_x", "target_y"])
            self.assertIn(values["move"], snake.MOVE_OPTIONS)
            self.assertIsInstance(values["sprint"], bool)
            self.assertEqual(values["target_x"], state.apple[0])
            self.assertEqual(values["target_y"], state.apple[1])
            self.assertTrue(0 <= values["target_x"] < 64)
            self.assertTrue(0 <= values["target_y"] < 64)


class PromptTests(unittest.TestCase):
    def test_eight_distinct_paraphrases(self) -> None:
        state = snake.make_state(random.Random("prompt-state"))
        families = snake.prompt_families()
        for family in families[:5]:
            rng = random.Random(f"prompt:{family.family_id}")
            prompts = [
                snake.render_prompt(state, rng, family, variant_index=variant)
                for variant in range(8)
            ]
            self.assertEqual(len(set(prompts)), 8)
            for prompt in prompts:
                self.assertLessEqual(len(prompt), 4096)
                self.assertIn("east", prompt)
                self.assertIn("south", prompt)
                self.assertTrue(
                    any(token in prompt for token in ("32", "thirty-two", "0x20"))
                )
                # Head and apple must be recoverable from a known surface form.
                self.assertTrue(
                    any(rep in prompt for rep in _representations(*state.head))
                )
                self.assertTrue(
                    any(rep in prompt for rep in _representations(*state.apple))
                )

    def test_option_alias_legend(self) -> None:
        state = snake.make_state(random.Random("alias-state"))
        family = snake.prompt_families()[0]
        prompt = snake.render_prompt(
            state,
            random.Random("alias-prompt"),
            family,
            option_labels=snake.OPTION_ALIASES,
        )
        self.assertIn("port means left", prompt)
        self.assertIn("starboard means right", prompt)
        self.assertIn("ahead means forward", prompt)

    def test_schema(self) -> None:
        schema = snake.snake_schema()
        self.assertEqual(schema["schema_id"], "snake.v1")
        self.assertEqual(
            [field["name"] for field in schema["fields"]],
            ["move", "sprint", "target_x", "target_y"],
        )
        self.assertEqual(
            schema["fields"][0]["options"], ["left", "right", "forward"]
        )


class SplitTests(unittest.TestCase):
    def test_family_splits_are_disjoint_and_complete(self) -> None:
        families = snake.prompt_families(24)
        assignment = snake.assign_family_splits(families, 123)
        self.assertEqual(set(assignment), {f.family_id for f in families})
        self.assertEqual(set(assignment.values()), {"train", "val", "test"})
        self.assertEqual(len([v for v in assignment.values() if v == "train"]), 19)
        self.assertEqual(len([v for v in assignment.values() if v == "val"]), 2)
        self.assertEqual(len([v for v in assignment.values() if v == "test"]), 3)

    def test_thirty_families_give_exact_eighty_ten_ten(self) -> None:
        families = snake.prompt_families(30)
        assignment = snake.assign_family_splits(families, 123)
        counts = {
            split: sum(1 for value in assignment.values() if value == split)
            for split in ("train", "val", "test")
        }
        self.assertEqual(counts, {"train": 24, "val": 3, "test": 3})

    def test_interleave_covers_every_split_early(self) -> None:
        families = snake.prompt_families(24)
        assignment = snake.assign_family_splits(families, 123)
        sequence = snake.interleave_families(families, assignment)
        first_three = {
            assignment[family.family_id] for family in sequence[:3]
        }
        self.assertEqual(first_three, {"train", "val", "test"})
        self.assertEqual(len(sequence), 24)


if __name__ == "__main__":
    unittest.main()
