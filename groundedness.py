"""Conservative, local estimate of answer support from retrieved evidence."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal


@dataclass(frozen=True)
class Evidence:
    text: str
    source: str


_SOURCE_MARKER = re.compile(r"\[Source:\s*([^\]]+)\]")
_CITATION = re.compile(r"\[Source:[^\]]+\]", re.IGNORECASE)
_TOKEN = re.compile(r"\b(?:ORD\d{4}|[a-z]+|\d+(?:[.,]\d+)?)\b", re.IGNORECASE)
_MEASURE = re.compile(
    r"(?<!\w)(\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|"
    r"ten|eleven|twelve|fifteen|twenty|thirty)\s*[- ]?\s*"
    r"(business\s+days?|days?|weeks?|months?|hours?|minutes?)\b",
    re.IGNORECASE,
)
_MONEY = re.compile(r"(?:Rs\.?|₹)\s*([\d,]+(?:\.\d{1,2})?)", re.IGNORECASE)
_PERCENT = re.compile(
    r"(?<!\w)(\d+(?:\.\d+)?)\s*(?:percentage|percent|%)(?!\w)",
    re.IGNORECASE,
)
_DATE_ISO = re.compile(r"\b(20\d{2})[-/](\d{1,2})[-/](\d{1,2})\b")
_DATE_TEXT = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+(\d{1,2}),?\s+(20\d{2})\b",
    re.IGNORECASE,
)

_STOP_WORDS = {
    "a", "an", "and", "any", "are", "as", "at", "be", "been", "being",
    "but", "by", "can", "could", "did", "do", "does", "for", "from",
    "had", "has", "have", "he", "her", "here", "hers", "him", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "let", "me",
    "might", "must", "of", "on", "or", "our", "please", "she", "should",
    "that", "the", "their", "them", "there", "these", "they", "this",
    "those", "to", "us", "was", "we", "were", "what", "when", "where",
    "which", "who", "will", "with", "would", "you", "your",
    "policy",
}
_TOKEN_NORMALIZATION = {
    "arrive": "deliver",
    "arrives": "deliver",
    "arrival": "deliver",
    "delayed": "delay",
    "delays": "delay",
    "days": "day",
    "delivered": "deliver",
    "deliveries": "deliver",
    "delivery": "deliver",
    "eligible": "eligibility",
    "headphones": "headphone",
    "laptops": "laptop",
    "phones": "phone",
    "policies": "policy",
    "refunds": "refund",
    "returned": "return",
    "returning": "return",
    "returns": "return",
    "shoe": "footwear",
    "shoes": "footwear",
    "clothes": "clothing",
    "shipping": "ship",
    "shipped": "ship",
    "ships": "ship",
    "windows": "window",
}
_PRODUCT_CATEGORIES = {
    "card", "clothing", "customized", "electronics", "footwear", "gift",
    "headphone", "laptop", "license", "mobile", "personal", "perishable",
    "phone", "sim", "software",
}
_RETURN_DETAIL_TERMS = {
    "fee", "initiate", "inspection", "packaging", "pickup", "process",
    "quality", "refund", "start", "upi",
}
_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
    "eleven": "11", "twelve": "12", "fifteen": "15", "twenty": "20",
    "thirty": "30",
}


def policy_evidence_from_context(context: str) -> list[Evidence]:
    """Split the already-retrieved, source-labelled policy context into chunks."""
    matches = list(_SOURCE_MARKER.finditer(context))
    evidence: list[Evidence] = []
    previous_end = 0
    for match in matches:
        text = context[previous_end:match.start()].strip()
        if text:
            evidence.append(Evidence(text=text, source=match.group(1).strip()))
        previous_end = match.end()
    return evidence


def unavailable_assessment() -> dict:
    return {
        "groundedness_score": None,
        "assessment_status": "Assessment unavailable",
        "assessment_explanation": "Unable to verify this answer from available sources.",
        "evidence_available": False,
    }


def _normalize_token(token: str) -> str:
    token = token.lower().replace(",", "")
    token = _NUMBER_WORDS.get(token, token)
    return _TOKEN_NORMALIZATION.get(token, token)


def _content_tokens(text: str) -> list[str]:
    return [
        normalized
        for token in _TOKEN.findall(_CITATION.sub("", text))
        if (normalized := _normalize_token(token)) not in _STOP_WORDS
    ]


def _measures(text: str) -> dict[str, set[str]]:
    measures: dict[str, set[str]] = {}
    for value, unit in _MEASURE.findall(text):
        value = _NUMBER_WORDS.get(value.lower(), value).replace(",", "")
        normalized_unit = " ".join(unit.lower().split())
        if normalized_unit.endswith("s"):
            normalized_unit = normalized_unit[:-1]
        measures.setdefault(normalized_unit, set()).add(value.replace(",", ""))
    return measures


def _number_value(value: str) -> str:
    return format(Decimal(value.replace(",", "")).normalize(), "f")


def _factual_values(text: str) -> dict[tuple[str, str], set[str]]:
    facts: dict[tuple[str, str], set[str]] = {
        ("duration", unit): values for unit, values in _measures(text).items()
    }
    amounts = {
        _number_value(value) for value in _MONEY.findall(text)
    }
    percentages = {
        _number_value(value) for value in _PERCENT.findall(text)
    }
    dates = set()
    for year, month, day in _DATE_ISO.findall(text):
        try:
            dates.add(date(int(year), int(month), int(day)).isoformat())
        except ValueError:
            dates.add(f"{year}-{int(month):02d}-{int(day):02d}")
    for month_name, day, year in _DATE_TEXT.findall(text):
        month = datetime.strptime(month_name, "%B").month
        try:
            dates.add(date(int(year), month, int(day)).isoformat())
        except ValueError:
            dates.add(f"{year}-{month:02d}-{int(day):02d}")
    if amounts:
        facts[("amount", "rupees")] = amounts
    if percentages:
        facts[("percentage", "percent")] = percentages
    if dates:
        facts[("date", "date")] = dates
    return facts


def _relevant_evidence(question: str, evidence: list[Evidence]) -> list[Evidence]:
    question_tokens = set(_content_tokens(question))
    if not question_tokens:
        return []
    segments = []
    for item in evidence:
        for segment in re.split(r"\n\s*\n", item.text):
            segment = segment.strip()
            if segment and question_tokens.intersection(_content_tokens(segment)):
                segments.append(Evidence(segment, item.source))
    return segments


def _uses_general_return_rule(question: str) -> bool:
    tokens = set(_content_tokens(question))
    return (
        "return" in tokens
        and not tokens.intersection(_PRODUCT_CATEGORIES)
        and not tokens.intersection(_RETURN_DETAIL_TERMS)
    )


def _status_for_score(score: int) -> str:
    if score >= 90:
        return "Highly supported"
    if score >= 75:
        return "Mostly supported"
    if score >= 50:
        return "Partially supported"
    return "Poorly supported"


def _format_measure(value: str, unit: str) -> str:
    plural_unit = unit if value == "1" or unit.endswith("s") else f"{unit}s"
    return f"{value} {plural_unit}"


def _format_fact(value: str, fact_type: str, unit: str) -> str:
    if fact_type == "duration":
        return _format_measure(value, unit)
    if fact_type == "amount":
        return f"Rs. {value}"
    if fact_type == "percentage":
        return f"{value}%"
    return value


def assess_groundedness(
    question: str,
    answer: str,
    evidence: list[Evidence],
) -> dict:
    """Score answer-token support using only relevant supplied evidence.

    This deliberately avoids an additional model call. It is an evidence-match
    estimate, not semantic entailment or a guarantee of factual accuracy.
    """
    relevant = _relevant_evidence(question, evidence)
    if not relevant:
        return unavailable_assessment()
    if _uses_general_return_rule(question):
        general_segments = [
            item
            for item in relevant
            if {"general", "most"}.intersection(_content_tokens(item.text))
        ]
        if general_segments:
            relevant = general_segments

    conflicts = []
    unsupported_facts = []
    question_tokens = set(_content_tokens(question))
    answer_claims = re.split(
        r"(?<=[!?])\s+|(?<=\.)\s+(?=[A-Z])|\n+",
        _CITATION.sub("", answer),
    )
    total_tokens = 0
    matched_tokens = 0

    for claim in answer_claims:
        claim_tokens = _content_tokens(claim)
        if not claim_tokens:
            continue
        total_tokens += len(claim_tokens)
        ranked_segments = []
        for item in relevant:
            segment_tokens = set(_content_tokens(item.text))
            question_overlap = len(question_tokens.intersection(segment_tokens))
            answer_overlap = len(set(claim_tokens).intersection(segment_tokens))
            ranked_segments.append((question_overlap, answer_overlap, item))
        best_relevance = max((rank[0], rank[1]) for rank in ranked_segments)
        selected = [
            item
            for question_overlap, answer_overlap, item in ranked_segments
            if (question_overlap, answer_overlap) == best_relevance
        ]
        claim_evidence_tokens = {
            token
            for item in selected
            for token in _content_tokens(item.text)
        }
        matched_tokens += sum(token in claim_evidence_tokens for token in claim_tokens)

        answer_facts = _factual_values(claim)
        evidence_facts: dict[tuple[str, str], set[str]] = {}
        for item in selected:
            for kind, values in _factual_values(item.text).items():
                evidence_facts.setdefault(kind, set()).update(values)
        for (fact_type, unit), values in answer_facts.items():
            supported_values = evidence_facts.get((fact_type, unit), set())
            for value in sorted(values - supported_values):
                if supported_values:
                    conflicts.append(
                        (value, fact_type, unit, sorted(supported_values))
                    )
                else:
                    unsupported_facts.append((value, fact_type, unit))

    score = round(100 * matched_tokens / total_tokens) if total_tokens else 0

    if conflicts:
        score = min(score, 49)
    elif unsupported_facts:
        score = min(score, 74)

    score = max(0, min(100, score))
    status = _status_for_score(score)

    if conflicts:
        value, fact_type, unit, supported_values = conflicts[0]
        alternatives = ", ".join(
            _format_fact(supported, fact_type, unit)
            for supported in supported_values
        )
        explanation = (
            f"The answer states {_format_fact(value, fact_type, unit)}, while "
            f"relevant evidence lists "
            f"{alternatives}. This text-match estimate is not guaranteed "
            "factual accuracy."
        )
    elif unsupported_facts:
        explanation = (
            "A specific fact in the answer is not present in the relevant "
            "evidence. This text-match estimate is not guaranteed factual accuracy."
        )
    elif score >= 90:
        explanation = (
            "Most answer terms and specific details match relevant retrieved "
            "evidence. This text-match estimate is not guaranteed factual accuracy."
        )
    elif score >= 75:
        explanation = (
            "The answer substantially overlaps relevant evidence, but some "
            "details are not directly matched. This is not guaranteed factual accuracy."
        )
    elif score >= 50:
        explanation = (
            "Only part of the answer overlaps relevant evidence; some claims "
            "may be unsupported."
        )
    else:
        explanation = (
            "Little of the answer is matched by relevant evidence; treat its "
            "claims as unsupported."
        )

    return {
        "groundedness_score": score,
        "assessment_status": status,
        "assessment_explanation": explanation,
        "evidence_available": True,
    }
