"""`hb_mapper` without hmct's per-node similarity report, which was OOM-killed at ~25 GB after the compile.

Runs inside the OpenExplorer image (build_bpu_model.py).
"""

import sys

import horizon_nn.builder.model_builder as model_builder  # hb_mapper's copy; hmct.* is a separate module object
from horizon_tc_ui.hb_mapper import main

assert hasattr(model_builder, 'calculate_similarity'), 'toolchain changed: patch run_hb_mapper.py'
model_builder.calculate_similarity = lambda *_, **__: ({}, {})

if __name__ == '__main__':
    sys.argv[0] = 'hb_mapper'
    sys.exit(main())
