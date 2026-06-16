from __future__ import annotations

from typing import Union

from pydantic import Field

from ..base import FrigateBaseModel

__all__ = ["EncodeHardwareConfig"]


class EncodeHardwareConfig(FrigateBaseModel):
    hwaccel_args: Union[str, list[str]] = Field(
        default="auto",
        title="Encode hwaccel args",
        description="Hardware acceleration args to use for video encoding."
        " Set to 'auto' to auto-detect, or specify a preset like"
        " 'preset-nvidia'.",
    )
    gpu: int = Field(
        default=0,
        ge=0,
        title="GPU index",
        description="GPU index to use for encoding when multiple GPUs are available.",
    )
