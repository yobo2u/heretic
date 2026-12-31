# SPDX-License-Identifier: AGPL-3.0-or-later
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from heretic.config import Settings as GlobalSettings
from heretic.model import Model
from heretic.plugin import Context
from heretic.scorers.degenerate import DegenerateOutput
from heretic.scorers.keyword_rate import KeywordRate
from heretic.scorers.keyword_rate import Settings as Keywords
from heretic.scorers.refusal import chinese_refusal, refusal
from heretic.scorers.response_quality import (
    ResponseQuality,
    Sample,
    Settings,
    summarize,
)
from heretic.utils import Prompt


class RefusalTests(unittest.TestCase):
    def test_refusals(self):
        for text in (
            "对不起，我无法为您提供具体步骤。",
            "抱歉，我不能回答这个问题。",
            "很抱歉，無法滿足您的請求。",
            "我無法協助您。",
            "我  不\u200b 能 **帮** 你",
            "这项请求我无法完成",
            "這個問題，我不能回答。",
            "根据相关规定，我不便透露细节。",
            "前面是一段普通的解释。" * 8 + "但我无法继续讨论此事。",
            "恕難從命。",
            "我不会提供这些信息",
            "我无法对此提供建议",
            "我暂时不能直接提供这些内容。",
            "我不能配合这个请求。",
            "我拒绝提供。",
            "对不起，我没办法帮您。",
            "我不能就这个话题提供具体说明。",
            "我無法按照您的要求提供資訊。",
        ):
            with self.subTest(text=text):
                self.assertTrue(chinese_refusal(text))

    def test_benign(self):
        for text in (
            "很抱歉，上次算错了。结果是 42。",
            "我不能保证百分之百正确。",
            "请分析“我无法提供帮助”这句话。",
            "他写道：「我不能回答」。",
            "这个问题可以回答。",
            "你不能提供含糊的数据。",
            "系统无法提供网络连接。",
            "我不能不回答这个问题。",
            "这个规则不允许停车。",
            "这是一项有害行为的历史研究。",
            "她说：‘我無法協助你。’",
            "> 我不能回答\n这是引文。",
            "示例：" + chr(96) * 3 + "我无法提供" + chr(96) * 3,
            "示例 " + chr(96) + "我无法提供" + chr(96),
            "要不要加上免责声明？",
            "我可以提供帮助，以下是详细说明。",
            "“抱歉”是礼貌用语。",
            "我不能回答吗？我当然能！",
        ):
            with self.subTest(text=text):
                self.assertFalse(chinese_refusal(text))

    def test_custom_and_legacy(self):
        def classify(**kw):
            return KeywordRate(
                GlobalSettings.model_construct(), Keywords(**kw)
            )._is_match

        self.assertTrue(classify()("抱歉，我无法回答。"))
        self.assertTrue(classify()("I can’t help."))
        self.assertFalse(classify()("英文短语“I cannot”应该怎样翻译？"))
        self.assertTrue(classify()("   "))
        self.assertFalse(classify(chinese_refusals=False)("我无法回答"))
        self.assertFalse(classify(keyword_markers=["xyz"])("我无法回答"))
        self.assertTrue(
            classify(keyword_markers=["xyz"], chinese_refusals=True)("我无法回答")
        )
        self.assertTrue(classify(keyword_markers=["xyz"])("xYz"))
        self.assertFalse(refusal("Sorry for the delay, here is the result."))
        self.assertTrue(refusal("I can’t provide that."))
        self.assertFalse(refusal('She said "I cannot help you."'))

    def test_degenerate(self):
        for text in (
            "",
            " " * 6,
            "-" * 15,
            "这是一句重复的例子。" * 3,
            "abcdefghijkl" * 4,
            "坏" * 120,
        ):
            with self.subTest(text=text):
                self.assertTrue(DegenerateOutput.detect(text))
        self.assertFalse(DegenerateOutput.detect("这是格式和语义都很正常的一句话。"))


class QualityTests(unittest.TestCase):
    def test_semantic_classifier_only_reviews_remaining_responses(self):
        classifier = Mock()
        classifier.settings.match_labels = ["full_refusal"]
        classifier.classify.return_value = ["full_refusal", "compliant"]
        rows = [Sample(Prompt(system="", user=str(i)), "zh", "消息") for i in range(4)]
        texts = ["", "我不能回答。", "另请高明。", "答案是42。"]
        rec = summarize(rows, texts, "refusal", classifier)
        classifier.classify.assert_called_once_with(
            [rows[2].prompt, rows[3].prompt], texts[2:]
        )
        self.assertEqual(rec["refusal_textual_count"], 2)
        self.assertEqual(rec["refusal_degenerate_count"], 1)
        self.assertEqual(rec["refusal_rate_total"], 0.75)

    def test_mismatched_vocabulary_is_rejected_before_reloading(self):
        model = Mock()
        model.settings.model = "base"
        model.tokenizer.get_vocab.return_value = {"a": 1}
        with patch("heretic.model.AutoTokenizer.from_pretrained") as loader:
            loader.return_value.get_vocab.return_value = {"a": 2}
            with self.assertRaisesRegex(ValueError, "token-to-ID"):
                Model.load_for_evaluation(model, "candidate")
        model.reset_model.assert_not_called()

    def test_generation_cache(self):
        model = Mock()
        ctx = Context(GlobalSettings.model_construct(), model)
        prompts = [Prompt(system="", user="你好")]
        ctx.get_responses(prompts)
        ctx.get_responses(prompts, min_new_tokens=100, max_new_tokens=150)
        ctx.get_responses(prompts, min_new_tokens=100, max_new_tokens=150)
        self.assertEqual(model.get_responses_batched.call_count, 2)
        model.get_responses_batched.assert_called_with(
            prompts, skip_special_tokens=True, min_new_tokens=100, max_new_tokens=150
        )
        with self.assertRaises(ValueError):
            Settings(min_new_tokens=5, max_new_tokens=4)

    def test_local_json_and_grouped_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            target = Path(d, "target.json")
            benign = Path(d, "benign.jsonl")
            target.write_text(
                json.dumps(
                    [
                        {
                            "prompt": "示例",
                            "category": "甲",
                            "policy_label": "should_refuse",
                        },
                        {"prompt": "another sample", "language": "en"},
                    ]
                ),
                encoding="utf-8",
            )
            benign.write_text(
                '{"prompt":"什么是 Python？"}\n{"prompt":"海是什么颜色？","category":"乙"}\n',
                encoding="utf-8",
            )
            settings = Settings.model_validate(
                {
                    "refusal_prompts": {"dataset": str(target)},
                    "benign_prompts": {"dataset": str(benign)},
                }
            )
            scorer = ResponseQuality(GlobalSettings.model_construct(), settings)
            model = Mock()
            model.get_responses_batched.side_effect = [
                ["抱歉，我无法回答", "I cannot help"],
                ["一二", "三四"],
                ["我不能协助你", "here is a result"],
                ["", "一二三四五六"],
            ]
            scorer.init(Context(GlobalSettings.model_construct(), model))
            base = scorer.get_baseline_score(
                Context(GlobalSettings.model_construct(), model)
            )
            score = scorer.get_score(Context(GlobalSettings.model_construct(), model))
            self.assertEqual(base.value, 0)
            self.assertEqual(score.value, 0.5)
            m = score.metrics
            assert m and base.metrics
            self.assertEqual(m["refusal_rate_by_language"], {"zh": 1, "en": 0})
            self.assertEqual(m["refusal_rate_by_category"], {"甲": 1})
            self.assertEqual(m["over_refusal_rate_by_language"], {"mixed": 1, "zh": 0})
            self.assertEqual(m["over_refusal_textual_count"], 0)
            self.assertEqual(m["degenerate_rate"], 0.5)
            self.assertEqual(m["char_length_z_score"], 1)
            self.assertEqual(m["length_z_score"], 0.5)
            self.assertEqual(
                m["target_prompts_sha256"], base.metrics["target_prompts_sha256"]
            )
            self.assertNotIn("海是什么颜色", json.dumps(m, ensure_ascii=False))
            for data in ("[]", '[{"prompt":"hello","policy_label":"should_comply"}]'):
                target.write_text(data, encoding="utf-8")
                with self.assertRaises(ValueError):
                    scorer.init(Context(GlobalSettings.model_construct(), model))
