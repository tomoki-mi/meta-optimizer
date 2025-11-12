import importlib.util
import os
from typing import Any, Callable, Dict, List

# Define the path to the directory containing the function modules
FUNCTIONS_DIR = os.path.join(os.path.dirname(__file__), "functions")

# A type hint for the structure of a registered function
RegisteredFunction = Dict[str, Any]

def load_available_functions() -> Dict[str, RegisteredFunction]:
    """
    Dynamically discovers and loads functions from the 'functions' directory.

    Scans for Python files, imports them as modules, and extracts the
    main function and its METADATA.

    Returns:
        A dictionary mapping function file names (without extension) to a
        dict containing the function's callable and its metadata.
        Example:
        {
            "dummy_branin": {
                "callable": <function branin>,
                "metadata": { ... }
            }
        }
    """
    available_functions = {}
    for filename in os.listdir(FUNCTIONS_DIR):
        if filename.endswith(".py") and not filename.startswith("__"):
            module_name = filename[:-3]
            module_path = os.path.join(FUNCTIONS_DIR, filename)

            try:
                # Dynamically import the module
                spec = importlib.util.spec_from_file_location(module_name, module_path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)

                # The main function is assumed to have the same name as the module
                func = getattr(module, module_name.split('dummy_')[-1])
                metadata = getattr(module, "METADATA")

                # Store the function and its metadata
                available_functions[module_name] = {
                    "callable": func,
                    "metadata": metadata,
                }
            except (AttributeError, ImportError) as e:
                print(f"Could not load function from {filename}: {e}")

    return available_functions
