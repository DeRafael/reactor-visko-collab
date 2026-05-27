# Intentionally empty.
#
# Originally:
#
#   from . import configs, distributed, modules
#   from .image2video import WanI2V
#   from .text2video import WanT2V
#
# That eager-import chain pulled in `easydict` (via wan.configs),
# `torch.distributed.fsdp` (via wan.distributed), and `tqdm` (via
# wan.image2video / wan.text2video) every time *any* `wan.*`
# submodule was imported — including the `wan.modules.*` submodules
# the Reactor runtime port relies on. The runtime install
# (`requirements-runtime.txt`) deliberately omits those training-only
# deps because they were never actually used at inference, so the
# eager imports broke `reactor schema` / `reactor run` for no benefit.
#
# Submodules continue to work via fully-qualified imports
# (`from wan.modules.causal_model import CausalWanModel`, etc.).
# Code on the offline path that wants the legacy short forms can
# still do `from wan.image2video import WanI2V` directly.
