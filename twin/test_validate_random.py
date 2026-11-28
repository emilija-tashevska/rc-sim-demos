import unittest

from twin.rc_engine.tasks import tabletop
from twin.validate_random import MATCHES, _scene, _trial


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

    def test_m24_releases_into_bore_in_varied_fixture_pose(self):
        goals, met, status, peak, _, _, _ = _trial(24, tabletop)
        self.assertIn(("bolt_m24x70", "bore_m24"), goals)
        self.assertEqual(met, [True, True])
        self.assertEqual(status, "success")
        self.assertLessEqual(peak, 0.45)
