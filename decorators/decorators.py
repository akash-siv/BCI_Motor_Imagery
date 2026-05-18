import time
from datetime import datetime
from functools import wraps


# Decorator 1 — @timer
# Logs how long a function takes:
def timer(func):  # decorator — takes a function as input
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)  # calls the original function
        end = time.time()
        print(f"[TIMER] {func.__name__} completed in {end - start:.2f}s")
        return result

    return wrapper  # returns the wrapper function


# Decorator 2 — @logger
# Logs when a function starts and ends:
def logger(func):  # decorator — takes a function as input
    @wraps(func)
    def wrapper(*args, **kwargs):
        print(f"[LOG] {datetime.now()} - {func.__name__} STARTED")
        result = func(*args, **kwargs)  # calls the original function
        print(f"[LOG] {datetime.now()} - {func.__name__} COMPLETED")
        return result

    return wrapper  # returns the wrapper function


# Decorator 3 — @retry(max_attempts=3, delay=1)
# Retries a function up to N times if it raises an exception:
def retry(max_attempts=3, delay=1):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(1, max_attempts + 1):
                try:
                    result = func(*args, **kwargs)
                    if attempt != 1:
                        print(f"[RETRY] {func.__name__} succeeded on attempt {attempt}")
                    return result
                except Exception as e:
                    print(
                        f"[RETRY] {func.__name__} failed " f"(attempt {attempt}/{max_attempts}). " f"Retrying in {delay}s...")
                    if attempt == max_attempts:
                        raise
                    time.sleep(delay)

        return wrapper

    return decorator


# Decorator 4 — @validate_output(expected_type)
# Checks that the function returns the expected type:

def validate_output(expected_type: type):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            result = func(*args, **kwargs)
            if isinstance(result, expected_type):
                print(f"[VALIDATE] {func.__name__} returned {expected_type.__name__} ✅")
                return result
            else:
                print(
                    f"[VALIDATE] {func.__name__} returned {type(result).__name__} ❌ expected {expected_type.__name__}")
                raise TypeError(
                    f"{func.__name__} returned {type(result).__name__}, "
                    f"expected {expected_type.__name__}"
                )

        return wrapper

    return decorator


# Stretch goal: @cache decorator
# Build a simple cache decorator that stores function results and returns cached result if called again with same arguments:
def cache(func):  # decorator — takes a function as input
    cache_store = {}

    @wraps(func)
    def wrapper(*args, **kwargs):
        try:
            key = (args, tuple(sorted(kwargs.items())))
        except TypeError:
            return func(*args, **kwargs)
        if key in cache_store:
            return cache_store[key]
        result = func(*args, **kwargs)
        cache_store[key] = result
        return result

    return wrapper  # returns the wrapper function
