import numpy as np

from .schema import LABELS, transition_masks

# BIO legality is immutable for all three variants.
_START_ALLOWED, _TRANS_ALLOWED = (np.asarray(x, dtype=bool) for x in transition_masks())


def viterbi(emissions, start, end, transitions):
    if len(emissions) == 0:
        return []
    start = np.where(_START_ALLOWED, start, -np.inf)
    transitions = np.where(_TRANS_ALLOWED, transitions, -np.inf)
    score = start + emissions[0]
    back = []
    for row in emissions[1:]:
        candidates = score[:, None] + transitions
        back.append(candidates.argmax(axis=0))
        score = candidates.max(axis=0) + row
    path = [int((score + end).argmax())]
    for bp in reversed(back):
        path.append(int(bp[path[-1]]))
    return [LABELS[i] for i in reversed(path)]
