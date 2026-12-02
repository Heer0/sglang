# SPDX-License-Identifier: Apache-2.0
"""SOMA file-mode hand-off between standalone, one-shot disaggregated roles.

The roles (encoder -> denoiser -> decoder) run as separate `sglang generate`
processes chained by a shell script, each exiting before the next starts, so
only one component is resident at a time. A role hands its transfer fields to
the next through a file instead of the DiffusionServer-mediated transport; the
field selection and the tensor codec are the ones that transport uses.

  SOMA_DUMP_PAYLOAD=<path>   write this role's transfer fields after its stages
  SOMA_LOAD_PAYLOAD=<path>   read the previous role's fields before its stages
"""

from __future__ import annotations

import os
import struct

import torch
from sglang.multimodal_gen.runtime.disaggregation.extra_tensors import (
    restore_extra_tensors,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.disaggregation.transport.codec import (
    pack_tensors,
    unpack_tensors,
)
from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_MAGIC = b"SOMApl01"

# Output and reporting targets belong to the role that consumes the payload:
# each role reads them from its own CLI, never from the previous role's.
_ROLE_LOCAL_FIELDS = frozenset(
    {
        "output_file_path",
        "output_file_paths",
        "output_path",
        "output_file_name",
        "save_output",
        "perf_dump_path",
        "output_quality",
        "output_compression",
    }
)


def _write_parts(path: str, parts: list[bytes]) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp_path = path + ".tmp"
    with open(tmp_path, "wb") as f:
        f.write(_MAGIC)
        f.write(struct.pack("<I", len(parts)))
        for part in parts:
            f.write(struct.pack("<Q", len(part)))
            f.write(part)
    os.replace(tmp_path, path)


def _read_parts(path: str) -> list[bytes]:
    with open(path, "rb") as f:
        if f.read(len(_MAGIC)) != _MAGIC:
            raise ValueError(f"{path}: not a SOMA payload file")
        (count,) = struct.unpack("<I", f.read(4))
        parts = []
        for _ in range(count):
            (length,) = struct.unpack("<Q", f.read(8))
            parts.append(f.read(length))
    return parts


def execute_role(scheduler, reqs: list[Req]):
    """Run this role's stages between the payload it reads and the one it writes."""
    load_path = os.environ.get("SOMA_LOAD_PAYLOAD")
    dump_path = os.environ.get("SOMA_DUMP_PAYLOAD")
    if load_path:
        _load_payload(scheduler, reqs[0], load_path)
    if not dump_path:
        # last role: the regular path saves and returns the output
        return scheduler.worker.execute_forward(reqs)
    # like the transport roles, keep the raw Req: it carries the tensors to hand off
    result = scheduler.worker.execute_forward(reqs, return_req=True)
    if isinstance(result, Req):
        _dump_payload(result, dump_path)
    return scheduler.worker._to_output_batch(result)


def _dump_payload(req: Req, path: str) -> None:
    from sglang.multimodal_gen.runtime.disaggregation.scheduler_mixin import (
        extract_transfer_fields,
    )

    tensor_fields, scalar_fields = extract_transfer_fields(req)
    metadata, buffers = pack_tensors(tensor_fields, scalar_fields)
    _write_parts(path, [metadata, *(bytes(buffer._view) for buffer in buffers)])
    logger.info(
        "SOMA dump: %d tensor field(s), %d scalar(s) -> %s",
        len(tensor_fields),
        len(scalar_fields),
        path,
    )


def _load_payload(scheduler, req: Req, path: str) -> None:
    """Overlay the previous role's transfer fields onto this role's CLI request."""
    from sglang.multimodal_gen.runtime.disaggregation.scheduler_mixin import (
        _init_disagg_request_scheduler,
    )

    tensor_fields, scalar_fields = unpack_tensors(
        _read_parts(path), device=get_local_torch_device()
    )
    scalar_fields.pop("_trace_state", None)
    restore_extra_tensors(req.extra, tensor_fields, scalar_fields)
    for key in [key for key in scalar_fields if key.startswith("_extra_")]:
        req.extra[key[len("_extra_") :]] = scalar_fields.pop(key)
    for key, value in scalar_fields.items():
        if key not in _ROLE_LOCAL_FIELDS:
            setattr(req, key, value)
    for key, value in tensor_fields.items():
        setattr(req, key, value)

    # Neither object crosses the hop: the generator is rebuilt from the seed,
    # the request scheduler from the transferred sigmas / timesteps.
    seed = scalar_fields.get("seed")
    if isinstance(seed, list):
        req.generator = [
            torch.Generator(device="cpu").manual_seed(int(item)) for item in seed
        ]
    elif seed is not None:
        req.generator = torch.Generator(device="cpu").manual_seed(int(seed))
    if scheduler._disagg_role == RoleType.DENOISER:
        _init_disagg_request_scheduler(scheduler, req)

    logger.info(
        "SOMA load: %d tensor field(s), %d scalar(s) <- %s",
        len(tensor_fields),
        len(scalar_fields),
        path,
    )
