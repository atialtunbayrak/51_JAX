from __future__ import annotations

import dataclasses
from typing import TypeVar

import jax
import numpy as np

T = TypeVar("T")


def dataclass(cls: type[T]) -> type[T]:
    for name in list(getattr(cls, "__annotations__", {})):
        if name in cls.__dict__:
            default = cls.__dict__[name]
            if isinstance(default, (jax.Array, np.ndarray)):
                setattr(cls, name,
                        dataclasses.field(default_factory=lambda d=default: d))

    cls = dataclasses.dataclass(eq=False)(cls)
    field_names = [f.name for f in dataclasses.fields(cls)]

    def replace(self, **changes):
        return dataclasses.replace(self, **changes)

    cls.replace = replace
    jax.tree_util.register_dataclass(cls, data_fields=field_names, meta_fields=[])
    return cls
