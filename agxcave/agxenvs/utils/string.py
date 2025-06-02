import ast
import re
import importlib
from collections.abc import Callable, Sequence

"""
String <-> Callable operations.
"""
def is_lambda_expression(name: str) -> bool:
    """Checks if the input string is a lambda expression.

    Args:
        name: The input string.

    Returns:
        Whether the input string is a lambda expression.
    """
    try:
        ast.parse(name)
        return isinstance(ast.parse(name).body[0], ast.Expr) and isinstance(ast.parse(name).body[0].value, ast.Lambda)
    except SyntaxError:
        return False


def string_to_callable(name: str) -> Callable:
    """Resolves the module and function names to return the function.

    Args:
        name: The function name. The format should be 'module:attribute_name' or a
            lambda expression of format: 'lambda x: x'.

    Raises:
        ValueError: When the resolved attribute is not a function.
        ValueError: When the module cannot be found.

    Returns:
        Callable: The function loaded from the module.
    """
    try:
        if is_lambda_expression(name):
            callable_object = eval(name)
        else:
            mod_name, attr_name = name.split(":")
            mod = importlib.import_module(mod_name)
            callable_object = getattr(mod, attr_name)
        # check if attribute is callable
        if callable(callable_object):
            return callable_object
        else:
            raise AttributeError(f"The imported object is not callable: '{name}'")
    except (ValueError, ModuleNotFoundError) as e:
        msg = (
            f"Could not resolve the input string '{name}' into callable object."
            " The format of input should be 'module:attribute_name'.\n"
            f"Received the error:\n {e}."
        )
        raise ValueError(msg)


"""
Regex operations.
"""

def resolve_matching_names(patterns, names):
    """
    patterns: str | list[str]   (regular expressions)
    names   : list[str]         (candidate names)
    returns : list[str]         (names that matched, in same order)
    """
    if isinstance(patterns, str):
        patterns = [patterns]
    matched = []
    for pat in patterns:
        rx = re.compile(pat)
        matched += [n for n in names if rx.fullmatch(n)]
    # uniquify while preserving order
    seen = set(); out = []
    for n in matched:
        if n not in seen:
            out.append(n); seen.add(n)
    return out