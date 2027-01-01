"""
One card for each domain of a design, without losing what the others ask for.

A design divides a product into domains, parts with an agreed interface. Two
cards of one domain are built side by side and write the same files, so a domain
gets one card. A model asked for that still writes more, and those were dropped
with all they asked for (painted-porch/marcus#1211).
"""

import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Sequence, Set, Tuple

logger = logging.getLogger(__name__)

#: A card as the model wrote it.
Written = Dict[str, Any]

#: Source type of what the plan asks of the card that joins the parts.
JOINING = "joining"

#: Kinds of document a domain has. Its files are ``<domain>-<kind>.md``.
_KINDS = ("-interface-contracts", "-api-contracts", "-data-models", "-architecture")

#: What a card says besides its criteria. Two that differ here are two pieces of
#: work, however alike the rest is.
_SAYS = ("name", "description", "responsibility", "product_intent")

_JOINS = re.compile(
    r"\b(integrat\w+|wir(e|es|ing)|connect\w*|compos\w+|assembl\w+|join\w*)\b", re.I
)
_VERB = re.compile(r"^(implement|build|create|develop|add)\s+(the\s+)?", re.I)


@dataclass
class Sorted:
    """
    The model's cards, by where their work belongs.

    Attributes
    ----------
    domains : List[Written]
        One for each domain, with everything the model asked of it.
    apart : List[Written]
        Those that name no domain. They may touch any of them, so they wait.
    joining : List[Written]
        Those that join domains, which is the work of the card that joins the
        parts.
    joined : List[str]
        The names of the cards that are a part of another one now.
    """

    domains: List[Written] = field(default_factory=list)
    apart: List[Written] = field(default_factory=list)
    joining: List[Written] = field(default_factory=list)
    joined: List[str] = field(default_factory=list)


def domain_slug(contract_file: str) -> str:
    """
    Return the domain a design document is of, as its file name has it.

    Two cards can name one domain by two of its documents, so the names of the
    files are not enough to tell domains apart.

    Parameters
    ----------
    contract_file : str
        The document's path, such as ``docs/api/game-engine-api-contracts.md``.

    Returns
    -------
    str
        Such as ``game-engine``. A name of another form is returned whole,
        without its ending; no path gives an empty string.
    """
    base = os.path.basename(contract_file.strip())
    if "." in base:
        base = base.rsplit(".", 1)[0]
    for kind in _KINDS:
        if base.endswith(kind):
            return base[: -len(kind)]
    return base


def one_card_per_domain(
    written: Sequence[Written], contracts: Mapping[str, Mapping[str, Any]]
) -> Sorted:
    """
    Sort the model's cards so that each domain has one.

    Parameters
    ----------
    written : Sequence[Written]
        The cards of the model, each a dictionary. They are not edited.
    contracts : Mapping[str, Mapping[str, Any]]
        The design documents by domain, as ``_generate_contracts_by_domain``
        returns them.

    Returns
    -------
    Sorted
        Every card, or what it asks for.
    """
    names: Dict[str, str] = {}
    files: Dict[str, List[str]] = {}
    for domain, payload in contracts.items():
        for document in payload.get("artifacts", []):
            file = str(document.get("relative_path") or "")
            if domain_slug(file):
                names[domain_slug(file)] = domain
                files.setdefault(domain_slug(file), []).append(file)
    # With one domain there is no other place for a card.
    only = next(iter(names)) if len(contracts) == 1 and names else ""
    groups: Dict[str, List[Written]] = {}
    for card in written:
        slug = only or domain_slug(_text(card, "contract_file"))
        groups.setdefault(slug, []).append(card)

    result = Sorted(apart=groups.pop("", []))
    for slug, cards in groups.items():
        others = _words(groups, names) - _words([slug], names)
        joining = [card for card in cards if _joins(card, others)]
        if len(joining) < len(cards):
            result.joining += joining
            result.joined += [_text(card, "name") for card in joining]
            cards = [card for card in cards if card not in joining]
        whole = _whole(cards, names.get(slug, ""))
        if slug in files:
            # The card is tied to its design by the path, letter for letter.
            named = [_text(card, "contract_file") for card in cards]
            right = [file for file in named if file in files[slug]] or files[slug]
            whole = {**whole, "contract_file": right[0]}
        result.domains.append(whole)
        result.joined += [_text(card, "name") for card in cards[1:]]
    if not result.domains:
        # There is nothing they could wait for.
        result.domains, result.apart = result.apart, []
    if result.joined:
        logger.warning(
            "[decompose_by_contract] the model wrote %d cards for %d domain(s); "
            "a part of another card now: %s",
            len(written),
            len(contracts),
            ", ".join(result.joined),
        )
    return result


def listed(cards: Sequence[Written]) -> str:
    """
    Return what cards ask for as numbered lines, to put in another card.

    Parameters
    ----------
    cards : Sequence[Written]
        The model's cards.

    Returns
    -------
    str
        For each all it says (``_SAYS``). Its criteria are not in it.
    """
    lines = []
    for n, card in enumerate(cards, 1):
        name, description, owns, why = (_text(card, key) for key in _SAYS)
        lines.append(
            f"{n}. {name}: {description}"
            + (f" ({owns})" if owns else "")
            + (f" Why: {why}" if why else "")
        )
    return "\n".join(lines)


def criteria_of(cards: Sequence[Written]) -> List[str]:
    """
    Return the acceptance criteria of cards, each once.

    Parameters
    ----------
    cards : Sequence[Written]
        The model's cards. Criteria of another form than a list are left out.

    Returns
    -------
    List[str]
        In the order of the cards.
    """
    found: Dict[str, str] = {}
    for card in cards:
        given = card.get("acceptance_criteria")
        for criterion in given if isinstance(given, list) else []:
            text = str(criterion).strip() if criterion is not None else ""
            if text:
                found.setdefault(_plain(text), text)
    return list(found.values())


def _whole(cards: List[Written], domain: str) -> Written:
    """Return one card that asks for all that ``cards`` of a domain ask for."""
    parts: List[Written] = []
    told: Set[Tuple[str, ...]] = set()
    for card in cards:
        says = tuple(_plain(_text(card, key)) for key in _SAYS)
        known = set(map(_plain, criteria_of(parts)))
        if says not in told or not known.issuperset(map(_plain, criteria_of([card]))):
            parts.append(card)
            told.add(says)
    if len(parts) < 2:
        return cards[0]
    names = [_VERB.sub("", _text(part, "name")) for part in parts]
    minutes = [_minutes(part) for part in parts]
    return {
        **parts[0],
        "name": f"Implement {domain}" if domain else _text(parts[0], "name"),
        # The first line is what other cards are told of this one.
        "description": f"All of {domain or 'this part of the design'}, in "
        f"{len(parts)} parts: {', '.join(names)}.\n\n"
        "One builder does them all, because they share their code:\n"
        f"{listed(parts)}",
        "responsibility": _once(parts, "responsibility"),
        "product_intent": _once(parts, "product_intent"),
        "estimated_minutes": sum(minutes) or None,
        "acceptance_criteria": criteria_of(parts),
    }


def _joins(card: Written, others: Set[str]) -> bool:
    """Say whether a card is about putting its domain and another together."""
    if not _JOINS.search(_text(card, "name")):
        return False
    told = " ".join(_text(card, key) for key in ("name", "description", "requires"))
    return bool(others & set(re.findall(r"[a-z]+", told.lower())))


def _words(slugs: Any, names: Mapping[str, str]) -> Set[str]:
    """Return the words of the domains' names."""
    text = " ".join(f"{slug} {names.get(slug, '')}" for slug in slugs)
    return {word for word in re.findall(r"[a-z]+", text.lower()) if len(word) > 3}


def _text(card: Written, key: str) -> str:
    """Return a field as text, whatever the model put there."""
    value = card.get(key)
    return str(value).strip() if value is not None else ""


def _plain(text: str) -> str:
    """Return a text without its spacing and last period, which say nothing."""
    return " ".join(text.split()).rstrip(".")


def _once(cards: Sequence[Written], key: str) -> str:
    """Return the different values of a field as sentences, on one line."""
    values = (" ".join(_text(card, key).split()).rstrip(".") for card in cards)
    return ". ".join(dict.fromkeys(filter(None, values))) + "."


def _minutes(card: Written) -> float:
    """Return a card's estimate, or 0 when it has none that can be read."""
    try:
        return float(card.get("estimated_minutes") or 0)
    except (TypeError, ValueError):
        return 0.0
