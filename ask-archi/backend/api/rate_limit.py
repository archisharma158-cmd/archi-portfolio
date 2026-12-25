from slowapi import Limiter
from slowapi.util import get_remote_address

# Shared rate limiter keyed by client IP
limiter = Limiter(key_func=get_remote_address)
