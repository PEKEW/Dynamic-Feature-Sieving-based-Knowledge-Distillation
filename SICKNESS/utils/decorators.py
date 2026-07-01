
import inspect
from functools import wraps
from typing import Callable


def trace_property_access(
    message: str = "Property accessed",
    max_depth: int = 4
) -> Callable:
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            stack = inspect.stack()
            if len(stack) > 1:
                caller_frame = stack[1]
                caller_file = caller_frame.filename.split('/')[-1]
                caller_line = caller_frame.lineno
                caller_func = caller_frame.function
                print(f">>> Warning: {message}")
                print(f"    Called by: {caller_func}() in {caller_file}:{caller_line}")
                if len(stack) > 2:
                    print(f"    Call chain:")
                    for i in range(1, min(max_depth, len(stack))):
                        frame = stack[i]
                        file = frame.filename.split('/')[-1]
                        print(f"      [{i}] {frame.function}() at {file}:{frame.lineno}")
            return func(*args, **kwargs)
        return wrapper
    return decorator
