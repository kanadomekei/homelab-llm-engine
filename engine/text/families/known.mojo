"""All families, by the names that models/shared/tokens.py gives them."""

from text.families.family import Family
from text.families.gemma import gemma
from text.families.gpt_oss import gpt_oss
from text.families.inkling import inkling
from text.families.lfm import lfm
from text.families.qwen import qwen


def family_of(name: String) raises -> Family:
    if name == "gpt-oss":
        return gpt_oss()
    if name == "gemma":
        return gemma()
    if name == "qwen":
        return qwen()
    if name == "lfm":
        return lfm()
    if name == "inkling":
        return inkling()
    raise Error("this engine does not know models of the family ", name)
