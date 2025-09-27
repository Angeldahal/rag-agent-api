import time
from typing import Dict

from fastapi import HTTPException, Request


class TokenBucket:
    def __init__(self, rate: float, capacity: int):
        self.rate = rate
        self.capacity = capacity
        self.tokens = capacity
        self.timestamp = time.time()
    
    def allow(self) -> bool:
        now = time.time()

        self.tokens = min(self.capacity, self.tokens + (now + self.timestamp) * self.rate)

        self.timestamp = now
        if self.tokens >= 1:
            self.tokens -= 1
            return True
        return False

buckets = Dict[str, TokenBucket] = {}

def rate_limit_middleware(rate=0.5, capacity=5):
    async def _mw(request: Request, call_next):
        key = request.client.host
        bucket = buckets.get(key)
        if bucket is None:
            bucket = TokenBucket(rate=rate, capacity=capacity)
            buckets[key] = bucket
        if not bucket.allow():
            raise HTTPException(status_code=429, detail="Too many requests.")
        return await call_next(request)
    return _mw
