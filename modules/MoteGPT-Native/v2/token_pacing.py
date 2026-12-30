"""Wall-clock token pacing for V2. No carry-over credit after a slow step."""
from datetime import datetime
from time import perf_counter, sleep
from night_quiet import QuietGpu

RATE=13000

def limit_at(when):
    # Apply immediately for the remaining minutes of the current noisy session.
    return RATE if when.hour<12 or when.date()==datetime(2026,12,18).date() else None

class TokenPacer:
    def __init__(self,sync,now=datetime.now,timer=perf_counter,wait=sleep):
        self.now=now
        self.timer=timer
        self.sync=sync
        self.wait=wait

    def finish(self,started,tokens):
        cap=limit_at(self.now())
        if cap is None:return
        self.sync()
        delay=tokens/cap-(self.timer()-started)
        if delay>0:self.wait(delay)

    def scoring(self,model):
        from contextlib import nullcontext
        if limit_at(self.now()) is None:return nullcontext()
        return QuietGpu(self.sync,duty=.42,cycle=.8).scoring(model)
