"""A direction reversal is inferred on tuning, never on audit or the target at scoring."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import mifsift as ms
from mifsift.auto_report import render
from mifsift.auto_search import Tournament
from mifsift.reversal import _mature, protect


def _case():
    rng = np.random.default_rng(728)
    frame = pd.DataFrame(
        rng.normal(size=(6000, 7)), columns=["old", "steady", "a", "b", "c", "d", "e"]
    )
    direction = np.where(np.arange(6000) < 4160, 1, -1)
    p = 1 / (1 + np.exp(1.7 - 1.1 * frame.steady - 2 * frame.old * direction))
    y = (rng.random(6000) < p).to_numpy(int)
    return frame, y


def _fit(x, y, review="auto"):
    return ms.auto_select(x, y, effort="light", generation="off", review=review)


def test_replace_on_tuning_only_and_explain():
    data, y = _case()
    op = _fit(data, y)
    assert op.reversal_.accepted.item()
    assert op.reversal_.supported.item() == 2
    assert op.selected_features_ == ["steady"]
    assert op.report_.set_index("feature").reason.old == "reversal_removed"
    assert op.audit_.decision.item() == "confirmed"
    assert "Смена направления связи" in render(op)
    y[-900:] = 1 - y[-900:]
    with pytest.warns(ms.UnconfirmedSelectionWarning):
        again = _fit(data, y)
    assert again.selected_features_ == op.selected_features_
    pd.testing.assert_frame_equal(again.reversal_, op.reversal_)
    assert again.audit_.decision.item() == "provisional"


@pytest.mark.parametrize("mode,reason", [("report", "report_only"), ("off", "disabled")])
def test_review_controls_direction_guard(mode, reason):
    data, y = _case()
    with pytest.warns(ms.UnconfirmedSelectionWarning):
        op = _fit(data, y, review=mode)
    assert not op.reversal_.accepted.item()
    assert op.reversal_.reason.item() == reason
    assert "old" in op.selected_features_


def test_ties_maturity_and_disabled_cases():
    data, y = _case()
    t = np.arange(len(y)) // 5

    def inspect(labels, *, with_policy=False, released=None, exclude=(), weights=None):
        game = Tournament(data, labels, 3600, 5100, 128 << 20, t[3600:5100], weights=weights)
        return protect(
            game,
            ["old", "steady"],
            dict.fromkeys(data, "input"),
            set(exclude),
            "auto",
            t,
            released,
            operating=with_policy,
        )

    assert inspect(y)[0] == ["steady"]
    assert inspect(y, with_policy=True)[1].reason.item() == "policy"
    assert inspect(y, exclude=["steady"])[1].reason.item() == "no_alternative"
    assert inspect(y, weights=np.ones(len(y)))[1].reason.item() == "limited"
    late = t.copy()
    late[4600:4850] = t[4850]
    assert inspect(y, released=late)[1].reason.item() == "limited"
    late[4849] -= 1
    game = Tournament(data, y, 3600, 5100, 128 << 20, t[3600:5100])
    np.testing.assert_array_equal(_mature(np.arange(1000, 1250), game.probe, late), [1249])
    y[4850:5100] = 0
    assert inspect(y)[1].reason.item() in ("limited", "no_loss")


def test_late_signal_without_historical_replication_cannot_replace():
    data, y = _case()
    # Strong tuning correlation constructed after the putative discovery period.
    data.loc[:3599, "steady"] = np.random.default_rng(42).normal(size=3600)
    game = Tournament(data, y, 3600, 5100, 128 << 20)
    live, report = protect(game, ["old"], dict.fromkeys(data, "input"), set(), "auto", None, None)
    assert live == ["old"]
    assert report.reason.item() == "no_alternative"
    assert report.supported.item() == 1
