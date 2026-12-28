#
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#

import os
from pathlib import Path


def default_dataset_path():
    """Use the benchmark CLI's dataset directory for both commands."""
    return os.environ.get(
        "RAPIDS_DATASET_ROOT_DIR",
        os.path.join(Path(__file__).parent, "run", "datasets/"),
    )
