"""Selective evidence routing for simple binary clauses, research only.
No polarity decision or NLI label is made here. Unsupported forms abstain.
"""
import re

ACTIVE = re.compile(r'the (\w+) is (?:not )?([a-z]+ing) the (\w+)\.')
PASSIVE = re.compile(r'the (\w+) is (?:not )?being ([a-z]+ed) by the (\w+)\.')


def roles(text):
    text = text.lower().strip()
    active = ACTIVE.fullmatch(text)
    passive = PASSIVE.fullmatch(text)
    if not (active or passive):
        return None
    left,verb,right = (active or passive).groups()
    if left == right:
        return None
    if passive:
        return right,verb[:-2],left
    return left,verb[:-3],right


def select(clauses, hypothesis):
    goal = roles(hypothesis)
    edges = [roles(s) for s in clauses]
    if goal is None or None in edges or edges.count(goal)!=1:
        return None
    return edges.index(goal)
