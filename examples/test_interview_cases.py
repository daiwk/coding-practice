"""社招手写命题回归，包括应当拒绝的输入。"""
import unittest
from examples import interview_cases as lab


class InterviewCases(unittest.TestCase):
    def test_prompt_examples(self):
        for case in ['auc', 'tokens', 'attention', 'batch', 'sql', 'sampling', 'dag']:
            with self.subTest(case=case):
                self.assertEqual(lab.check(case)['assertions'], 'passed')

    def test_rejections(self):
        for function, args in [(lab.auc, ([(1, 2)],)), (lab.token_loss, ([[0]], [1])),
                               (lab.attend, ([[0]], [], [])), (lab.batches, ([10], 2, 9)),
                               (lab.nucleus, ([.3, .3], .7)), (lab.makespan, ([1], [(0, 2)])),
                               (lab.conversion, ([('u', 'A', 0), ('u', 'B', 0)], [], 604800))]:
            with self.subTest(function=function.__name__), self.assertRaises(ValueError):
                function(*args)

    def test_batch_optimality(self):
        # 小规模穷举所有保序切分，避免只检查几个手写答案。
        from itertools import product
        for lengths in product(range(1, 5), repeat=5):
            possible = []
            for cuts in product((False, True), repeat=4):
                groups = [[]]
                for i, length in enumerate(lengths):
                    groups[-1].append(length)
                    if i < 4 and cuts[i]:
                        groups.append([])
                if all(len(g) <= 3 and len(g) * max(g) <= 7 for g in groups):
                    possible.append(len(groups))
            self.assertEqual(len(lab.batches(lengths, 3, 7)), min(possible))

    def test_auc_pair_reference(self):
        rows = [(0, 0), (1, 0), (1, 1), (2, 1), (2, 0)]
        pairs = [float(p > n) + .5 * (p == n) for p, y in rows if y == 1 for n, z in rows if z == 0]
        self.assertEqual(lab.auc(rows), sum(pairs) / len(pairs))


if __name__ == '__main__':
    unittest.main()
