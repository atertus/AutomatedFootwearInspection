"""The one error type the shoe scanner raises for problems you can fix
(a missing folder, a model file not trained yet, an output folder in use).
Command-line runs print its message and stop; in a notebook it shows as a
normal error under the cell, and the notebook keeps running."""


class ShoeError(RuntimeError):
    pass
