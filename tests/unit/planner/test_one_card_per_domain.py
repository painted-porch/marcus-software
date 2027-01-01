"""
Unit tests: the model's cards are sorted, whatever form it gives them.

What a whole plan makes of it is in ``test_nothing_is_dropped.py``.
"""

from typing import Any, Dict

import pytest

from marcus_software.planner.one_card_per_domain import one_card_per_domain

pytestmark = pytest.mark.unit


def _contracts(*slugs: str) -> Dict[str, Any]:
    return {
        slug.replace("-", " ").title(): {
            "artifacts": [{"relative_path": f"docs/api/{slug}-api-contracts.md"}]
        }
        for slug in slugs
    }


def _card(name: str, slug: str = "", **more: Any) -> Dict[str, Any]:
    file = f"docs/api/{slug}-api-contracts.md" if slug else None
    return {"name": name, "description": name, "contract_file": file, **more}


def test_values_of_a_wrong_form_are_left_out() -> None:
    """A schema is asked for, and is not always kept to."""
    cards = [
        _card("One", "a", estimated_minutes="soon", acceptance_criteria=5),
        _card("Two", "a", estimated_minutes=4, acceptance_criteria=[None, 7, " "]),
    ]
    (card,) = one_card_per_domain(cards, _contracts("a")).domains

    assert (card["estimated_minutes"], card["acceptance_criteria"]) == (4, ["7"])


def test_what_differs_by_one_sign_is_asked_twice() -> None:
    """Two buttons of a calculator, or two keys, are two things to check."""
    cards = [
        _card(f"Key {key}", "a", acceptance_criteria=[f"'{key}' works", "It adds."])
        for key in ("+", "-", "e", "E")
    ]
    cards.append(_card("Key +", "a", acceptance_criteria=["It  adds"]))
    (card,) = one_card_per_domain(cards, _contracts("a")).domains

    assert card["acceptance_criteria"] == [
        "'+' works",
        "It adds.",
        "'-' works",
        "'e' works",
        "'E' works",
    ]
    assert "in 4 parts" in card["description"]


@pytest.mark.parametrize("field", ["name", "responsibility", "product_intent"])
def test_cards_that_differ_in_one_field_are_two_parts(field: str) -> None:
    """Two can say "people manage their account", for creating and deleting."""
    card = _card("Accounts", "a", responsibility="API", product_intent="Order")
    cards = [{**card, field: "create"}, {**card, field: "delete"}]
    (whole,) = one_card_per_domain(cards, _contracts("a")).domains

    assert "in 2 parts" in whole["description"]
    assert "create" in str(whole) and "delete" in str(whole)


def test_a_part_is_listed_with_all_it_says() -> None:
    """For the card that joins the parts nothing else would say it."""
    more = {"responsibility": "owns AccountAPI.delete", "product_intent": "Leave"}
    cards = [_card("A", "a"), _card("B", "a", **more)]
    (whole,) = one_card_per_domain(cards, _contracts("a")).domains

    assert "2. B: B (owns AccountAPI.delete) Why: Leave" in whole["description"]


def test_one_domain_takes_the_card_that_names_none() -> None:
    """There is no other place for it, and nobody else to wait for."""
    given = one_card_per_domain([_card("One", "a"), _card("Two")], _contracts("a"))

    assert "2. Two: Two" in given.domains[0]["description"]
    assert given.apart == []


def test_a_card_is_tied_to_a_document_that_is_there() -> None:
    """By its path: with another one it did not wait for its design."""
    contracts = _contracts("a", "b")
    cards = [_card("One", "a"), {**_card("Two"), "contract_file": "b-data-models.md"}]
    given = one_card_per_domain(cards, contracts)

    assert [card["contract_file"] for card in given.domains] == [
        "docs/api/a-api-contracts.md",
        "docs/api/b-api-contracts.md",
    ]


def test_cards_that_all_name_no_domain_wait_for_nothing() -> None:
    """There is no card of a domain that could finish first."""
    given = one_card_per_domain([_card("One"), _card("Two")], _contracts("a", "b"))

    assert ([card["name"] for card in given.domains], given.apart) == (
        ["One", "Two"],
        [],
    )


def test_work_with_another_product_is_not_joining_the_domains() -> None:
    """Its name says "integrate", and no other domain is in it."""
    cards = [
        _card("Implement Orders", "orders"),
        _card("Integrate the payment provider", "orders"),
        _card("Implement Reports", "reports"),
    ]
    given = one_card_per_domain(cards, _contracts("orders", "reports"))

    assert given.joining == []
    assert "Integrate the payment provider" in given.domains[0]["description"]


def test_a_domain_whose_only_card_joins_it_to_another_keeps_the_card() -> None:
    """Without it nobody would build that domain."""
    cards = [
        _card("Connect the screen to the engine", "screen"),
        _card("Implement Engine", "engine"),
    ]
    given = one_card_per_domain(cards, _contracts("screen", "engine"))

    assert [card["name"] for card in given.domains] == [card["name"] for card in cards]
    assert (given.joining, given.joined) == ([], [])


def test_the_cards_of_the_model_are_not_edited() -> None:
    """The caller counts them afterwards."""
    cards = [_card("One", "a"), _card("Two", "a")]
    one_card_per_domain(cards, _contracts("a"))

    assert cards == [_card("One", "a"), _card("Two", "a")]
