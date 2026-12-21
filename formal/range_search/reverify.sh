#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Compares every source file the proofs and models transcribe with verified-code.txt, by content
# (see reverify.py): "unchanged" or "comments only" files carry their results over; a "CODE
# CHANGED" file names the models to re-check.
#   usage: sh formal/range_search/reverify.sh [--record] [commit]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
exec "${PYTHON:-python3}" -I "$here/reverify.py" "$@"
