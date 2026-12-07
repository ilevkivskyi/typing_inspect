import typing

from typing_inspect import get_args, get_origin


def test_rebuild_typing_iterable():
    annotation = typing.Iterable[int]
    try:
        origin = get_origin(annotation, normalize=False)
    except TypeError:
        # Older releases only expose the normalized origin.
        origin = get_origin(annotation)

    assert origin is typing.Iterable
    assert origin[get_args(annotation)[0]] == annotation
