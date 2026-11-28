"""Rate limiting for the public server, so one visitor (or a bot) can't burn the free LLM quota.

sliding window: for each key we keep the timestamps of its recent requests.
"6 per minute" = if there are already 6 timestamps newer than 60 seconds ago, say no.

  analogy: a bouncer with a notepad. he writes down when each person came in, crosses out
  entries older than a minute, and stops you if your name is already on the pad 6 times.

everything lives in memory (a dict), which is fine for one small server. with several servers
you'd move this to Redis so they share one notepad.
"""

import threading
import time
from collections import defaultdict, deque


class SlidingWindowLimiter:
    def __init__(self, clock=time.monotonic):
        self.clock = clock                      # swappable so tests don't have to sleep
        self.events = defaultdict(deque)        # key -> timestamps (seconds), oldest first
        self.lock = threading.Lock()

    def check(self, key, limit, window_seconds, cost=1):
        """try to spend `cost` requests for `key`.
            returns (allowed, retry_after_seconds). when not allowed nothing is recorded"""
        now = self.clock()
        with self.lock:
            timestamps = self.events[key]
            while timestamps and timestamps[0] <= now - window_seconds:
                timestamps.popleft()            # forget everything that fell out of the window

            if len(timestamps) + cost > limit:
                if timestamps:
                    # the oldest entry leaving the window is when a slot frees up
                    retry_after = max(1, int(timestamps[0] + window_seconds - now) + 1)
                else:
                    retry_after = int(window_seconds)
                return False, retry_after

            for _ in range(cost):
                timestamps.append(now)
            return True, 0

    def forget_old_keys(self, max_age_seconds=86400):
        """drop keys with no recent activity so the dict doesn't grow forever"""
        now = self.clock()
        with self.lock:
            stale = [key for key, timestamps in self.events.items()
                     if not timestamps or timestamps[-1] <= now - max_age_seconds]
            for key in stale:
                del self.events[key]
