# Copyright 2027 Westbound AI
# SPDX-License-Identifier: Apache-2.0
"""One extensible engine for every supported addition-rooted pruning pattern."""
from .policy import AdditionPolicy
from .spec import AdditionGroupSpec, ChannelAlignment, Replacement, TensorContract, Proposal, Rejection

__all__ = ["AdditionPolicy", "AdditionGroupSpec", "Replacement", "TensorContract",
           "Proposal", "Rejection", "ChannelAlignment"]

from .adapters import Operation, Addition, StorageEffects
__all__ += ["Operation", "Addition", "StorageEffects"]

from .discovery import discover_addition_groups
__all__ += ["discover_addition_groups"]
