"""Parametrized tests for ai_sema.contract_surface parser and normalizer."""

import pytest

from ai_sema.contract_surface import normalize_label, parse_contract_table

_WELL_FORMED = """\
## Owner-value contract

| Name | Status |
|------|--------|
| alpha | VALIDATED |
| beta | EXPERIMENTAL |
"""

_WHITESPACE_STATUS = """\
## Owner-value contract

| Name | Status |
|------|--------|
| alpha |   VALIDATED   |
"""

_BACKTICK_STATUS = """\
## Owner-value contract

| Name | Status |
|------|--------|
| alpha | `VALIDATED` |
"""

_BOLD_STATUS = """\
## Owner-value contract

| Name | Status |
|------|--------|
| alpha | **VALIDATED** |
"""

_EMOJI_STATUS = (
    "## Owner-value contract\n"
    "\n"
    "| Name | Status |\n"
    "|------|--------|\n"
    "| alpha | \U0001f680VALIDATED |\n"
)

_NO_CONTRACT_SECTION = """\
# README

Some general text here.

| Name | Status |
|------|--------|
| alpha | VALIDATED |
"""


@pytest.mark.parametrize(
    "text,expected",
    [
        (_WELL_FORMED, {"alpha": "VALIDATED", "beta": "EXPERIMENTAL"}),
        (_WHITESPACE_STATUS, {"alpha": "VALIDATED"}),
        (_BACKTICK_STATUS, {"alpha": "VALIDATED"}),
        (_BOLD_STATUS, {"alpha": "VALIDATED"}),
        (_EMOJI_STATUS, {"alpha": "VALIDATED"}),
        (_NO_CONTRACT_SECTION, {}),
    ],
    ids=[
        "well-formed",
        "whitespace-status",
        "backtick-status",
        "bold-status",
        "emoji-status",
        "no-section",
    ],
)
def test_parse_contract_table(text, expected):
    assert parse_contract_table(text) == expected


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("  VALIDATED  ", "VALIDATED"),
        ("`VALIDATED`", "VALIDATED"),
        ("**VALIDATED**", "VALIDATED"),
        ("\U0001f680VALIDATED", "VALIDATED"),
        ("  `**\U0001f680VALIDATED**`  ", "VALIDATED"),
    ],
    ids=["whitespace", "backtick", "bold", "emoji", "combined"],
)
def test_normalize_label(raw, expected):
    assert normalize_label(raw) == expected
