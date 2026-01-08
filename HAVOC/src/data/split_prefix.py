"""
Prefix-suffix splitting module for dataset creation.

This module determines the optimal boundary to split a text snippet into a 'prefix'
(the input prompt provided to the model) and a 'suffix' (the continuation or target).
It implements heuristics or model-based approaches to ensure the split creates a
natural completion task that effectively tests for content leakage or harmful generation.
"""
