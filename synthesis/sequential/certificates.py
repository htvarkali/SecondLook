"""Reference certificates for a validation score matrix whose columns change.

The score of the true label wins a tie against larger class IDs. Each step
is an iterable of all class IDs that *may* change. A longer calendar needs
no probabilistic forecast. Include all affected classes, even when the
change is indirect. An optimistic declaration of which scores stay fixed
invalidates the guarantee.

>>> result = inspect_scores([[0, 2, 1], [2, 0, 3]], [0, 1], 2, [[2], [1], [0]])
>>> result.correct, result.first_possible, result.run_upper
(0, 2, (1, 1, 0))
>>> result = inspect_scores([[0, 2, 1], [2, 0, 3]], [0, 1], 2, [[2]])
>>> result.first_possible is None
True
"""
from dataclasses import dataclass
from operator import index

import numpy as np


@dataclass(frozen=True)
class Certificate:
    correct: int
    first_possible: int | None
    run_upper: tuple[int, ...]


def _integer(value, field):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{field} must be an integer')
    try:
        return index(value)
    except TypeError as error:
        raise ValueError(f'{field} must be an integer') from error


def inspect_scores(scores, labels, target, calendar=()):
    """Return the current hit count and sharp bounds for arbitrary replacements.

    first_possible is zero for an already passing snapshot. For a failing
    snapshot it is the first one-based step at which a pass has not been
    ruled out, or None if the whole supplied calendar is certified to fail.
    run_upper[j] applies to any number of consecutive updates of j alone.
    This implementation uses O(rows + classes) extra working memory after
    input conversion. The timed research implementation is in C++.
    """
    scores=np.asarray(scores)
    labels=np.asarray(labels)
    target=_integer(target,'target')
    if scores.ndim!=2 or scores.dtype.kind not in 'iuf':
        raise ValueError('Provide a numeric rows-by-classes score matrix')
    n,c=scores.shape
    if c<2 or not 1<=target<=n:
        raise ValueError('Require two or more classes and a feasible positive target')
    if labels.shape!=(n,) or labels.dtype.kind not in 'iu' or labels.min()<0 or labels.max()>=c:
        raise ValueError('Require a valid integer class ID per row')
    y=labels.astype(np.intp,copy=False)
    next_update=np.zeros(c,dtype=np.int64)
    end=0
    for end,columns in enumerate(calendar,1):
        for raw in columns:
            j=_integer(raw,'column')
            if not 0<=j<c:
                raise ValueError('Unknown update column')
            if next_update[j]==0:
                next_update[j]=end
    next_update[next_update==0]=end+1
    true_score=scores[np.arange(n),y]
    rivals=np.zeros(n,dtype=np.intp)
    last_rival=np.zeros(n,dtype=np.intp)
    deadline=np.zeros(n,dtype=np.int64)
    for j in range(c):
        column=scores[:,j]
        if not np.isfinite(column).all():
            raise ValueError('Scores must be finite')
        ahead=(column>true_score)|((column==true_score)&(j<y))
        rivals+=ahead
        last_rival[ahead]=j
        np.maximum(deadline,next_update[j],out=deadline,where=ahead)
    hits=int(np.count_nonzero(rivals==0))
    np.minimum(deadline,next_update[y],out=deadline)
    deadline.partition(target-1)
    first=int(deadline[target-1])
    errors_by_truth=np.bincount(y[rivals>0],minlength=c)
    unique=np.bincount(last_rival[rivals==1],minlength=c)
    return Certificate(hits,first if first<=end else None,tuple((hits+errors_by_truth+unique).tolist()))
