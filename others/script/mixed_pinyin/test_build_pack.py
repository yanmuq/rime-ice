"""使用合成语料验证词典生成规则。"""

import unittest
from collections import Counter

from build_pack import build_entries, count_spans, edge_support, render, render_initials


class PackTest(unittest.TestCase):
    def test_overlapping_segments_and_separators(self):
        counts = count_spans(["早上出门，早上出门", "早上 出门", "早点出门"])
        self.assertEqual(counts["早上"], 2)
        self.assertEqual(counts["上出门"], 1)
        self.assertEqual(counts["出门"], 3)
        self.assertNotIn("门早", counts)
        self.assertNotIn("出门", build_entries({"出门": 5000}, counts, Counter()))

    def test_personal_pair_requires_separate_lines_and_common_reading(self):
        weights = {"晨跑": 40000, "公园": 80000}
        counts = count_spans(["晨跑晨跑晨跑", "晨跑公园", "公园", "公园"])
        entries = build_entries(weights, counts, Counter())
        self.assertNotIn("晨跑", entries)
        self.assertGreater(entries["公园"], weights["公园"])
        self.assertNotIn("跑公", entries)

    def test_personal_weights_keep_priors_and_are_bounded(self):
        weights = {"今天": 60000, "明天": 30000, "星期天": 40000}
        counts = Counter({word: 10000 for word in weights})
        entries = build_entries(weights, counts, Counter())
        self.assertEqual(entries["今天"], 2 * entries["明天"])
        self.assertEqual(entries["明天"], 31 * weights["明天"])
        self.assertEqual(entries["星期天"], 61 * weights["星期天"])
        self.assertNotIn("星期天", build_entries(weights, Counter({"星期天": 1}), Counter()))

    def test_shared_edges_need_independent_support(self):
        weights = dict.fromkeys(["请关灯吧", "请关灯了", "记得请关灯", "开个窗开个窗"], 100)
        counts = count_spans(["请关门", "请关窗", "开个窗"])
        edges = edge_support(weights, counts)
        self.assertEqual(edges["开个窗"], 1)
        entries = build_entries(weights, counts, edges)
        self.assertIn("请关灯", entries)
        self.assertNotIn("开个窗", entries)

    def test_lexical_support(self):
        weights = {"没有看见": 100, "看见": 50000, "他告诉我": 100,
                   "告诉": 30000, "告诉你": 1000, "他告诉她": 8000}
        entries = build_entries(weights, Counter(), Counter())
        self.assertNotIn("有看见", entries)
        self.assertIn("他告诉你", entries)
        self.assertNotIn("他告诉她", entries)

    def test_nested_words_do_not_multiply_edge_evidence(self):
        weights = dict.fromkeys(["值得学习", "很值得学习", "十分值得学习",
                                 "明天见面", "明天见面吧", "明天见面聊"], 100)
        counts = count_spans(["学习语言", "学习书法", "明天出发", "明天开会"])
        edges = edge_support(weights, counts)
        self.assertEqual(edges["得学习"], 1)
        self.assertEqual(edges["明天见"], 1)
        self.assertNotIn("得学习", build_entries(weights, counts, edges))

    def test_possessive_needs_a_longer_prefix_and_both_pairs(self):
        weights = {"从他": 180000, "他的": 300000, "从他的角度": 100,
                   "等他的消息": 100, "等他": 100, "替他": 180000}
        entries = build_entries(weights, Counter(), Counter())
        self.assertIn("从他的", entries)
        self.assertNotIn("等他的", entries)
        self.assertNotIn("替他的", entries)

    def test_truncated_prefix_requires_independent_usage(self):
        weights = {"明天": 80000}
        counts = count_spans(["安排明天的事", "安排明天出门", "安排明天见"])
        entries = build_entries(weights, counts, Counter())
        self.assertIn("安排明天", entries)
        self.assertNotIn("安排明", entries)
        counts.update(count_spans(["安排明细"]))
        self.assertIn("安排明", build_entries(weights, counts, Counter()))

    def test_initials_preserve_frequent_word_and_limit_collisions(self):
        counts = count_spans(["想开门", "想开门", "先开门", "先开门", "去二楼", "去二楼"])
        table = render_initials({"小开门": 200000}, {}, counts, Counter())
        self.assertEqual(table.count("\txkm\t"), 2)
        self.assertIn("小开门\txkm\t2000", table)
        self.assertNotIn("去二楼", table)
        self.assertEqual(render_initials({}, {}, Counter(), Counter()).splitlines()[4:], [])

    def test_readings_and_output_are_stable(self):
        readings = {"银行": "yin hang", "错误": "bad"}
        first = render({"银行": 100, "错误": 1, "春天": 200}, readings)
        second = render({"春天": 200, "银行": 100}, readings)
        self.assertEqual(first, second)
        self.assertIn("银行\tyin hang\t100\n", first)


if __name__ == "__main__":
    unittest.main()
