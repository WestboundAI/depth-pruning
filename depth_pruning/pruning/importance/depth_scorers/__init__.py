# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Depth scorers: each ranks whole pruning groups, in a module of its own.

A scorer implements :class:`~depth_pruning.pruning.importance.interface.DepthImportance`.
It may import the width side and the modules below both roles; nothing in
the library imports a scorer module, except to export it or to make it a
default.
"""
