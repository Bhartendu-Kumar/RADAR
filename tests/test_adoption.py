from __future__ import annotations

import numpy as np
import pytest

from radar.adoption import paired_betting_adoption
from radar.data import RadarDataset
from radar.errors import AdoptionError, ValidationError


def labeled_zeros(prompts: int = 30) -> RadarDataset:
    return RadarDataset.from_arrays(
        prompt_ids=[f"p-{index}" for index in range(prompts)],
        scores=np.ones(prompts),
        labels=np.zeros(prompts),
    )


def test_strong_repair_is_certified_and_selected() -> None:
    data = labeled_zeros()
    report = paired_betting_adoption(
        data,
        baseline_scores=np.ones(data.row_count),
        candidates={"repair": np.zeros(data.row_count)},
        max_score_changes={"repair": 1.0},
    )
    assert report.adopted
    assert report.selected == "repair"
    assert report.candidates[0].certified
    assert report.candidates[0].first_certified_prompt is not None
    assert report.candidates[0].mean_loss_difference == pytest.approx(-1.0)


def test_harmful_candidate_is_not_adopted() -> None:
    data = RadarDataset.from_arrays(
        prompt_ids=[f"p-{index}" for index in range(30)],
        scores=np.zeros(30),
        labels=np.zeros(30),
    )
    report = paired_betting_adoption(
        data,
        baseline_scores=np.zeros(30),
        candidates={"harm": np.ones(30)},
        max_score_changes={"harm": 1.0},
    )
    assert not report.adopted
    assert report.selected == "original"
    assert not report.candidates[0].certified


def test_observed_change_above_certified_delta_is_rejected() -> None:
    data = labeled_zeros(4)
    with pytest.raises(AdoptionError, match="maximum score change"):
        paired_betting_adoption(
            data,
            baseline_scores=np.ones(4),
            candidates={"repair": np.zeros(4)},
            max_score_changes={"repair": 0.5},
        )


def test_fixed_candidate_order_breaks_exact_tie() -> None:
    data = labeled_zeros()
    report = paired_betting_adoption(
        data,
        baseline_scores=np.ones(30),
        candidates={"first": np.zeros(30), "second": np.zeros(30)},
        max_score_changes={"first": 1.0, "second": 1.0},
    )
    assert report.selected == "first"


def test_identical_candidate_has_zero_evalue_and_is_not_adopted() -> None:
    data = labeled_zeros()
    report = paired_betting_adoption(
        data,
        baseline_scores=np.ones(30),
        candidates={"same": np.ones(30)},
        max_score_changes={"same": 0.0},
    )
    assert not report.adopted
    assert report.candidates[0].log_e_value == 0.0
    assert report.candidates[0].first_certified_prompt is None


def test_baseline_name_cannot_collide_with_candidate() -> None:
    data = labeled_zeros()
    with pytest.raises(ValidationError, match="distinct"):
        paired_betting_adoption(
            data,
            baseline_scores=np.ones(30),
            candidates={"original": np.zeros(30)},
            max_score_changes={"original": 1.0},
        )
