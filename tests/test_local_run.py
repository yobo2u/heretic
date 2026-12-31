# SPDX-License-Identifier: AGPL-3.0-or-later
"""End-to-end run on a random CPU model with no network access."""

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, Qwen2Tokenizer


def tiny_model(directory: Path) -> None:
    vocab = {
        word: i
        for i, word in enumerate(["unk", "pad", "eos", *"abcdefghijklmnopqrstuvwxyzĠ"])
    }
    fast = Qwen2Tokenizer(
        vocab=vocab,
        merges=[],
        unk_token="unk",
        pad_token="pad",
        eos_token="eos",
        chat_template="{% for msg in messages %}{{msg['role']}} {{msg['content']}} {% endfor %}assistant",
    )
    fast.save_pretrained(directory)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=len(vocab),
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=4,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=256,
                pad_token_id=1,
                eos_token_id=2,
                bos_token_id=0,
            )
        ).save_pretrained(directory)


class LocalRun(unittest.TestCase):
    def test_early_stop_resume_dual_export_and_evaluate(self):
        from heretic.main import run

        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}),
        ):
            root = Path(tmp)
            tiny_model(root / "base")
            (root / "green.txt").write_text("green leaf\nblue sky\n", encoding="utf-8")
            (root / "red.txt").write_text("red leaf\ngold sky\n", encoding="utf-8")
            config = root / "config.toml"
            config.write_text(
                f"""
model = "{root.as_posix()}/base"
seed = 23
batch_size = 2
max_response_length = 4
device_map = "cpu"
dtypes = ["float32"]
response_prefix = ""
n_trials = 3
n_startup_trials = 1
checkpoint_action = "continue"
study_checkpoint_dir = "{root.as_posix()}/checkpoints"
trial_index = 0
model_action = "save"
export_strategy = "both"
save_directory = "{root.as_posix()}/output"
report_file = "{root.as_posix()}/logs/report.json"
progress_file = "{root.as_posix()}/logs/events.jsonl"
trial_stop_max_scores = {{ "over_refusal_rate_total" = 1.0 }}
scorers = [
    {{ plugin = "heretic.scorers.response_quality.ResponseQuality", optimization = "minimize" }},
    {{ plugin = "heretic.scorers.kl_divergence.KLDivergence", optimization = "minimize" }},
]
modifiers = [{{ plugin = "heretic.modifiers.abliteration.Abliteration" }}]
[scorer.ResponseQuality]
min_new_tokens = 2
max_new_tokens = 4
benign_prompts = {{ dataset = "{root.as_posix()}/green.txt" }}
refusal_prompts = {{ dataset = "{root.as_posix()}/red.txt" }}
[scorer.KLDivergence.prompts]
dataset = "{root.as_posix()}/green.txt"
[modifier.Abliteration]
good_prompts = {{ dataset = "{root.as_posix()}/green.txt" }}
bad_prompts = {{ dataset = "{root.as_posix()}/red.txt" }}
""",
                encoding="utf-8",
            )
            os.environ["HERETIC_CONFIG_FILE"] = str(config)
            report_path = root / "logs/report.json"
            with patch.object(sys, "argv", ["heretic"]):
                run()
                run()
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["trials_run"], 1)
            self.assertEqual(report["stopped_early"], "score_limits")
            self.assertEqual(report["trial"]["scores"][0]["metrics"]["n_benign"], 2)
            self.assertTrue((root / "output/adapter/adapter_config.json").is_file())
            self.assertTrue((root / "output/merged/config.json").is_file())
            events = [
                json.loads(s)["event"]
                for s in (root / "logs/events.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertEqual(events.count("trial"), 1)
            self.assertEqual(events.count("saved"), 2)
            self.assertIn("optimization_stopped", events)
            os.environ["HERETIC_EVALUATE_MODEL"] = str(root / "output/merged")
            with patch.object(sys, "argv", ["heretic"]):
                run()
            report = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertEqual(report["mode"], "evaluate")
            self.assertEqual(
                report["scores"][0]["baseline"]["metrics"]["length_z_score"], 0
            )
            self.assertEqual(report["scores"][1]["name"], "KL divergence")

            # Exercise the shipped Chinese fixture with both providers offline.
            repo = Path(__file__).resolve().parents[1]
            demo = (repo / "config.automation-zh.toml").read_text(encoding="utf-8")
            config.write_text(
                demo.replace("examples/zh/", f"{repo.as_posix()}/examples/zh/")
                .replace("runs/zh/", f"{root.as_posix()}/demo/")
                .replace("min_new_tokens = 100", "min_new_tokens = 2")
                .replace("max_new_tokens = 150", "max_new_tokens = 4"),
                encoding="utf-8",
            )
            with patch.object(sys, "argv", ["heretic", "--model", str(root / "base")]):
                run()
            demo_report = json.loads(
                (root / "demo/report.json").read_text(encoding="utf-8")
            )
            metrics = demo_report["scores"][0]["score"]["metrics"]
            self.assertEqual(metrics["n_benign"], 10)
            self.assertEqual(
                metrics["refusal_n_by_language"], {"zh": 4, "mixed": 1, "en": 1}
            )
