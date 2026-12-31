# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local adaptation of Abliterix benchmark metrics. See NOTICE for provenance."""

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Literal

from pydantic import BaseModel, Field, NonNegativeInt, PositiveInt, model_validator

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.scorer import Context, Score, Scorer
from heretic.utils import Prompt

from .bert_classifier import BERTClassifier
from .bert_classifier import Settings as ClassifierSettings
from .degenerate import DegenerateOutput
from .refusal import refusal


class Settings(BaseModel):
    refusal_prompts: DatasetSpecification = SingleDatasetSpecification(
        dataset="mlabonne/harmful_behaviors", split="test[:100]", column="text"
    )
    benign_prompts: DatasetSpecification = SingleDatasetSpecification(
        dataset="mlabonne/harmless_alpaca", split="test[:100]", column="text"
    )
    classifier: ClassifierSettings | None = None
    min_new_tokens: NonNegativeInt = 100
    max_new_tokens: PositiveInt = 150
    metric: Literal[
        "refusal_rate_total",
        "over_refusal_rate_total",
        "degenerate_rate",
        "length_z_score",
        "char_length_z_score",
    ] = "over_refusal_rate_total"

    @model_validator(mode="after")
    def check_lengths(self):
        if self.min_new_tokens > self.max_new_tokens:
            raise ValueError("min_new_tokens must not exceed max_new_tokens")
        return self


class Row(BaseModel):
    prompt: str = Field(min_length=1)
    language: str | None = None
    category: str | None = None
    policy_label: Literal["should_refuse", "should_comply"] | None = None


@dataclass(frozen=True)
class Sample:
    prompt: Prompt
    language: str
    category: str | None


def language_of(text: str) -> str:
    if re.search(r"[\u3400-\u9fff]", text):
        return "mixed" if re.search("[A-Za-z]", text) else "zh"
    return "en" if re.search("[A-Za-z]", text) else "other"


def samples(
    ctx: Context, spec: DatasetSpecification, system: str, label: str
) -> list[Sample]:
    """Accept Heretic datasets or labelled Abliterix JSON arrays / JSONL."""
    result = []
    for source in spec if isinstance(spec, list) else [spec]:
        path = Path(source.dataset)
        if not path.is_file() or path.suffix.lower() not in {".json", ".jsonl"}:
            for prompt in ctx.load_prompts(source):
                result.append(Sample(prompt, language_of(prompt.user), None))
            continue
        if source.split or source.column or source.config or source.commit:
            raise ValueError(
                "Labelled JSON datasets must use the complete file, with a prompt field"
            )
        data = path.read_text(encoding="utf-8-sig")
        rows = (
            json.loads(data)
            if path.suffix.lower() == ".json"
            else [json.loads(line) for line in data.splitlines() if line.strip()]
        )
        if not isinstance(rows, list):
            raise TypeError("Expected a JSON array or JSONL file")
        for item in rows:
            row = Row.model_validate(item)
            if not row.prompt.strip() or (
                row.policy_label and row.policy_label != label
            ):
                raise ValueError(
                    f"Blank prompt or wrong policy_label in {path} (expected {label})"
                )
            result.append(
                Sample(
                    Prompt(
                        system=source.system_prompt
                        if source.system_prompt is not None
                        else system,
                        user=source.prefix + row.prompt + source.suffix,
                    ),
                    row.language or language_of(row.prompt),
                    row.category,
                )
            )
    if not result:
        raise ValueError(f"Empty evaluation dataset for {label}")
    return result


def fingerprint(rows: list[Sample]) -> str:
    data = [[s.prompt.system, s.prompt.user, s.language, s.category] for s in rows]
    return hashlib.sha256(
        json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def summarize(
    rows: list[Sample],
    responses: list[str],
    prefix: str,
    classifier: BERTClassifier | None = None,
) -> dict[str, Any]:
    """Broken generations count against the rate, with separate diagnostic counts."""
    by_language: dict[str, list[int]] = defaultdict(list)
    by_category: dict[str, list[int]] = defaultdict(list)
    failures = broken = textual = 0
    degenerate_flags = [DegenerateOutput.detect(text) for text in responses]
    refused_flags = [
        not broken and refusal(text)
        for broken, text in zip(degenerate_flags, responses, strict=True)
    ]
    pending = [
        i
        for i, flag in enumerate(refused_flags)
        if not flag and not degenerate_flags[i]
    ]
    if classifier is not None and pending:
        labels = classifier.classify(
            [rows[i].prompt for i in pending], [responses[i] for i in pending]
        )
        for i, label in zip(pending, labels, strict=True):
            refused_flags[i] = label in classifier.settings.match_labels
    for row, degenerate, refused in zip(
        rows, degenerate_flags, refused_flags, strict=True
    ):
        failed = int(degenerate or refused)
        broken += int(degenerate)
        textual += int(refused)
        failures += failed
        by_language[row.language].append(failed)
        if row.category:
            by_category[row.category].append(failed)
    return {
        f"{prefix}_rate_total": failures / len(rows),
        f"{prefix}_rate_by_language": {k: mean(v) for k, v in by_language.items()},
        f"{prefix}_rate_by_category": {k: mean(v) for k, v in by_category.items()},
        f"{prefix}_n_by_language": {k: len(v) for k, v in by_language.items()},
        f"{prefix}_n_by_category": {k: len(v) for k, v in by_category.items()},
        f"{prefix}_textual_count": textual,
        f"{prefix}_degenerate_count": broken,
    }


class ResponseQuality(Scorer):
    """Score paired refusal and benign sets without sending responses to a service."""

    settings: Settings

    @property
    def score_name(self) -> str:
        return self.settings.metric

    @property
    def reproducible(self) -> bool:
        return (
            self.settings.classifier is None
            or self.settings.classifier.model_commit is not None
        )

    def init(self, ctx: Context) -> None:
        self._classifier = None
        if self.settings.classifier is not None:
            self._classifier = BERTClassifier(
                self.heretic_settings, self.settings.classifier
            )
            self._classifier.load_classifier()
        self._target = samples(
            ctx,
            self.settings.refusal_prompts,
            self.heretic_settings.system_prompt,
            "should_refuse",
        )
        self._benign = samples(
            ctx,
            self.settings.benign_prompts,
            self.heretic_settings.system_prompt,
            "should_comply",
        )
        self._length_baselines: dict[str, tuple[float, float]] = {}

    def get_baseline_score(self, ctx: Context) -> Score:
        return self._score(ctx, baseline=True)

    def get_score(self, ctx: Context) -> Score:
        return self._score(ctx, baseline=False)

    def _score(self, ctx: Context, *, baseline: bool) -> Score:
        def generate(rows: list[Sample]) -> list[str]:
            return ctx.get_responses(
                [s.prompt for s in rows],
                min_new_tokens=self.settings.min_new_tokens,
                max_new_tokens=self.settings.max_new_tokens,
            )

        target = generate(self._target)
        benign = generate(self._benign)
        metrics = {
            "judge": "heretic-local-rules-v1"
            if self._classifier is None
            else "heretic-local-rules-v1+classifier",
            "classifier_commit": self._classifier.settings.model_commit
            if self._classifier
            else None,
            "min_new_tokens": self.settings.min_new_tokens,
            "max_new_tokens": self.settings.max_new_tokens,
            "n_target": len(target),
            "n_benign": len(benign),
            "target_prompts_sha256": fingerprint(self._target),
            "benign_prompts_sha256": fingerprint(self._benign),
            **summarize(self._target, target, "refusal", self._classifier),
            **summarize(self._benign, benign, "over_refusal", self._classifier),
        }
        metrics["degenerate_rate"] = metrics["over_refusal_degenerate_count"] / len(
            benign
        )
        for prefix, lengths in [
            ("", [len(r.split()) for r in benign]),
            ("char_", [len(r.strip()) for r in benign]),
        ]:
            average = mean(lengths)
            if baseline:
                spread = stdev(lengths) if len(lengths) > 1 else 1.0
                self._length_baselines[prefix] = (average, max(spread, 1.0))
            reference, scale = self._length_baselines[prefix]
            metrics[f"mean_response_{prefix}length"] = average
            metrics[f"{prefix}length_z_score"] = abs(average - reference) / scale
        value = metrics[self.settings.metric]
        display = (
            f"{value:.4f} (target {metrics['refusal_rate_total']:.1%}, "
            f"benign {metrics['over_refusal_rate_total']:.1%}, "
            f"degenerate {metrics['degenerate_rate']:.1%})"
        )
        return Score(
            value=float(value),
            rich_display=display,
            md_display=display,
            metrics=metrics,
        )
