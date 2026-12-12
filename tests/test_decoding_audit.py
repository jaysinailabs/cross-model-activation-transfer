"""Check that prompt-boundary collisions are distinct from internal gold trigrams."""

from pathlib import Path

import pytest


@pytest.fixture
def collisions(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "papers/h1_activation_transfer/scripts"
    monkeypatch.syspath_prepend(str(scripts))
    from decoding_audit import trigram_collisions

    return trigram_collisions


def test_internal_collision_can_occur_late_in_the_answer(collisions):
    assert collisions([1, 2, 3, 4, 5], [7, 1, 2, 3]) == (True, True)
    assert collisions([1, 2, 3, 4, 5], [7, 1, 2, 8]) == (False, False)


def test_immediate_continuation_also_checks_the_prompt_boundary(collisions):
    assert collisions([1, 2, 3, 1, 2], [3]) == (False, True)
    assert collisions([1, 2, 3, 1], [2, 3]) == (False, True)
    assert collisions([1, 2, 3, 1], [2, 4]) == (False, False)
