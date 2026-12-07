"""The measurement record names a table a reader can actually read.

A committed result records which settings its scored amplitudes were read at,
and that record is reproduced by importing the module it names.  A provenance
string that names a retired module path reads fine and resolves nowhere, so the
check imports what the string says rather than comparing it with a constant: a
retired path fails with the import error naming the missing module.
"""

from __future__ import annotations

import importlib

from imas_ambix.spine_bench.runner import _measurement_read

EXPECTED = "nova.imas.block_scale.promoted_block_scales"


def test_the_read_record_names_the_promoted_block_scale_table():
    record = _measurement_read({})

    assert record["table"] == EXPECTED


def test_the_named_table_resolves_to_a_callable():
    module_name, _, attribute = EXPECTED.rpartition(".")

    module = importlib.import_module(module_name)

    assert callable(getattr(module, attribute))
