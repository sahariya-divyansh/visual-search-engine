"""onnxruntime sessions for the serving path."""

from __future__ import annotations

import os
from pathlib import Path


def open_session(path: str | Path, threads: int | None = None):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads or os.cpu_count() or 1
    # After each run, onnxruntime's worker threads spin for a while waiting for the next
    # one. That suits a small model called back to back, but here a model call is followed
    # by NumPy and OpenCV work (resizing, search, verification), and spinning threads take
    # the cores away from it. Turning it off cut the p50 query time on the demo index from
    # 128 to 82 ms; see "Threads" in docs/design.md.
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
