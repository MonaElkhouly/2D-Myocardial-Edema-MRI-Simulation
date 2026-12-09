
import inspect

from cmrsim.bloch import GeneralBlochOperator

methods = [
    "__init__",
    "_call_seq",
    "_call_par",
    "_call_core",
]

for method_name in methods:
    method = getattr(GeneralBlochOperator, method_name, None)

    if method is None:
        continue

    print("\n" + "=" * 70)
    print(f"METHOD: {method_name}")
    print("=" * 70)

    try:
        print(inspect.getsource(method))
    except (OSError, TypeError) as error:
        print("Could not retrieve source:", error)
