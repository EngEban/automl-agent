"""Single email-normalization rule for the whole backend (CR2-28).

Registration, login lookup, Google sign-in and email change must all
agree on one canonical form; previously schemas/crud used ``casefold``
while Google/account used ``lower``, so addresses whose casefold and
lower forms differ (e.g. containing ``ß``) could be stored under one
form and looked up under another.
"""
from __future__ import annotations


def normalize_email(value: str) -> str:
    return value.strip().casefold()
