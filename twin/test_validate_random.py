import unittest

from twin.rc_engine.tasks import tabletop
from twin.validate_random import MATCHES, _scene


class RandomSceneTest(unittest.TestCase):
    def test_default_seeds_cover_goal_counts_and_matching_seats(self):
        counts, placements = set(), set()
        for seed in range(36):
            task, goals = _scene(seed, tabletop)
            self.assertEqual(_scene(seed, tabletop), (task, goals))
            self.assertEqual(len(task.parts), len(goals) + 1)
            self.assertEqual(task.decoys[0].part, task.parts[-1].name)
            self.assertTrue(task.clutter)
            self.assertEqual([(task.part(g.part).part.part_id, g.seat) for g in task.goals], goals)
            self.assertTrue(all(seat in (MATCHES[kind], "tray") for kind, seat in goals))
            counts.add(len(goals))
            placements.update(seat for _, seat in goals)
        self.assertEqual(counts, {1, 2, 3})
        self.assertEqual(placements, set(MATCHES.values()))
