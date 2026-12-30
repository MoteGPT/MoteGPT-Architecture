"""Fail-closed lifecycle helpers for the maintained RC entry points."""
from contextlib import contextmanager


def require_usable(*objects):
    if any(getattr(obj,"_nexus_rc_unusable",False) for obj in objects):
        raise ValueError("Discard unusable RC state; reload the last verified checkpoint in fresh objects")


@contextmanager
def commit_guard(*objects):
    """Once an in-memory commit starts, a failed/partial write must not be reused."""
    require_usable(*objects)
    try:
        yield
    except BaseException:
        for obj in objects:
            if obj is not None:
                obj._nexus_rc_unusable=True
        raise


MAX_QUESTION_CHARS=16_000
MAX_CONTEXT_CHARS=24_000
MAX_ANSWER_CHARS=24_000
MAX_TURNS=16


def validate_chat_input(question,context,turns):
    """Bound raw text before the tokenizer can materialize large token lists."""
    if type(question) is not str or len(question)>MAX_QUESTION_CHARS:
        raise ValueError("Question must be text of at most 16000 characters")
    if type(context) is not str or len(context)>MAX_CONTEXT_CHARS:
        raise ValueError("Context must be text of at most 24000 characters")
    if type(turns) not in (tuple,list) or len(turns)>MAX_TURNS:
        raise ValueError("History must contain at most 16 question/answer pairs")
    for turn in turns:
        if (type(turn) not in (tuple,list) or len(turn)!=2 or
            type(turn[0]) is not str or len(turn[0])>MAX_QUESTION_CHARS or
            type(turn[1]) is not str or len(turn[1])>MAX_ANSWER_CHARS):
            raise ValueError("Malformed or oversized chat history")
