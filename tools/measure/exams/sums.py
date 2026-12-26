"""How the answers to the sums are marked. lm-eval's own way takes the last number of a text and compares its letters, so that it calls
"$26.00" wrong where 26 is right, and "$75 in 30 days" too."""

import re
import unicodedata

NUMBER = r"-?\d[\d,]*(?:\.\d+)?"


def number(text):
    """The number on the line that we asked for, or else the last one. None if there is none."""
    text = unicodedata.normalize("NFKC", text).replace("\\", "").replace("{,}", ",")
    asked_for = re.findall(rf"(?:Answer|答え)[\s*]*:[^\d\n-]*({NUMBER})", text, re.IGNORECASE)
    found = asked_for or re.findall(NUMBER, text)
    return float(found[-1].replace(",", "")) if found else None


def english(doc, results):
    return {"right": number(results[0]) == number(doc["answer"].split("####")[-1])}


def japanese(doc, results):
    return {"right": number(results[0]) == float(doc["answer_number"])}
