"""社招手写命题回归，包括应当拒绝的输入。"""
import unittest
from examples import interview_cases as lab


class InterviewCases(unittest.TestCase):
    """社招题的无共享状态回归；每个test只接收self，断言成功返回None、不打印。"""

    def test_prompt_examples(self):
        """逐项运行七个内置题设算例，断言返回字典的assertions均为passed。"""
        for case in ['auc', 'tokens', 'attention', 'batch', 'sql', 'sampling', 'dag']:
            with self.subTest(case=case):
                self.assertEqual(lab.check(case)['assertions'], 'passed')

    def test_rejections(self):
        """构造非法标签、维度、预算、概率、节点和SQL跨组分流，均须ValueError。"""
        for function, args in [(lab.auc, ([(1, 2)],)), (lab.token_loss, ([[0]], [1])),
                               (lab.attend, ([[0]], [], [])), (lab.batches, ([10], 2, 9)),
                               (lab.nucleus, ([.3, .3], .7)), (lab.makespan, ([1], [(0, 2)])),
                               (lab.conversion, ([('u', 'A', 0), ('u', 'B', 0)], [], 604800))]:
            with self.subTest(function=function.__name__), self.assertRaises(ValueError):
                function(*args)

    def test_batch_optimality(self):
        """穷举5项长度各1..4及16种保序切分，核验最多3项/7槽的贪心批数最小。"""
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
        """对5条含同分样本显式枚举正负配对，核验扫描AUC等于逐对计半胜均值。"""
        rows = [(0, 0), (1, 0), (1, 1), (2, 1), (2, 0)]
        pairs = [float(p > n) + .5 * (p == n) for p, y in rows if y == 1 for n, z in rows if z == 0]
        self.assertEqual(lab.auc(rows), sum(pairs) / len(pairs))


if __name__ == '__main__':
    unittest.main()
