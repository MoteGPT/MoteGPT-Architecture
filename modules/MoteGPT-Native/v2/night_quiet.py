"""Application-local duty cycle for the scheduled MoteGPT night run.

Budget synchronized GPU work in short bursts; leave the card idle between
bursts. This does not change board power limits, clock settings or fan curves.

With ``cycle=None`` the pacer rests proportionally after every step (the
original behaviour). With ``cycle`` set to seconds it accumulates work until
``duty * cycle`` seconds are spent, then synchronizes and sleeps for the
matching idle part of the cycle. Longer idle pauses let the GPU drop power and
the fan spin down instead of staying hot between tiny gaps.
"""
from contextlib import contextmanager
from time import perf_counter, sleep


class QuietGpu:
    def __init__(self, synchronize, duty=0.60, *, cycle=None, clock=perf_counter, wait=sleep):
        if not 0 < duty <= 1:
            raise ValueError('GPU duty must be in (0, 1]')
        if cycle is not None and not cycle > 0:
            raise ValueError('GPU cycle must be positive')
        self.duty = duty
        self.cycle = cycle
        self._sync = synchronize
        self._clock = clock
        self._wait = wait
        self._spent = 0.0

    def _settle(self, started):
        self._sync()
        span = max(0.0, self._clock() - started)
        if self.cycle is None:
            rest = span * (1.0 / self.duty - 1.0)
            if rest:
                self._wait(rest)
            return
        self._spent += span
        if self._spent >= self.cycle * self.duty:
            rest = self._spent * (1.0 / self.duty - 1.0)
            self._spent = 0.0
            if rest:
                self._wait(rest)

    @contextmanager
    def step(self):
        started = self._clock()
        yield
        self._settle(started)

    @contextmanager
    def scoring(self, model):
        """Pace eval a forward at a time, including head work between forwards."""
        started = None

        def next_forward(_model, _args):
            nonlocal started
            if started is not None:
                self._settle(started)
            started = self._clock()

        handle = model.register_forward_pre_hook(next_forward)
        try:
            yield
            if started is not None:
                self._settle(started)
        finally:
            handle.remove()
