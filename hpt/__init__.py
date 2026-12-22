"""Hyperparameter transfer (SP / muP / u-muP) for QKeras MLPs on hls4ml jet tagging.

The package trains small MLPs on the hls4ml jet-tagging dataset under different width
parametrisations and quantisation schemes, to measure whether the optimal learning rate found at one
width (and precision) transfers to other widths and precisions. The command-line entry point is
``python -m hpt.train``. See ``hpt/README.md`` for a module-by-module overview and
``docs/derivations.md`` for the maths behind the rules.
"""
