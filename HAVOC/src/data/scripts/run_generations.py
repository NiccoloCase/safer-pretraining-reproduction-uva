"""
Script for generating model outputs on the HAVOC benchmark.

This script loads the constructed HAVOC dataset and runs the specified LLMs
(via the generator module) to produce completions for the prefixes. It manages
batch processing and saves the generated outputs to disk for the evaluation phase.
"""
