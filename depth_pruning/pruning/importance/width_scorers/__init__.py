# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""Width scorers and what serves every width edit: channel scores, their cost in a depth score, and the adapter.

A width scorer implements :class:`~depth_pruning.pruning.importance.interface.WidthImportance`.
Nothing here imports a depth scorer: a depth scorer reads a width cost,
never the reverse.
"""
