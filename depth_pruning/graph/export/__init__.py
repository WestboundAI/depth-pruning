# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""The ``torch.export`` graph builder.

:class:`DynamoGraphBuilder` exports the model, unflattens the export and
inlines it into one FX graph that keeps the model's modules
(:mod:`.flatten`). The flat graph keeps export's input guards
(:mod:`.guards`), must reproduce the model (:mod:`.parity`), and gets
Python merge targets and head-count patches (:mod:`.patches`).
"""

from depth_pruning.graph.export.builder import DynamoGraphBuilder

__all__ = ["DynamoGraphBuilder"]
