# MLX handles mixed precision natively through its lazy evaluation and Metal GPU backend.
# No explicit mixed precision management is needed — model parameters are kept in the
# dtype they were loaded with (e.g. bfloat16) and MLX handles the rest automatically.


def prepare_mixed_precision(*args, **kwargs):
    pass


def upcast_mixed_precision(*args, **kwargs):
    pass


def downcast_mixed_precision(*args, **kwargs):
    pass
