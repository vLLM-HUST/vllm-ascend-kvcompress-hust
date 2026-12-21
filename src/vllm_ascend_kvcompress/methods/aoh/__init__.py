# SPDX-License-Identifier: Apache-2.0
"""Autonomy-of-Heads with a growing local window."""

from .backend import AoHBackend as create_aoh_backend

__all__ = ["create_aoh_backend"]
