# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

import numpy as np
import pytest

import gt4py.next as gtx
from gt4py.next import common
from gt4py.next.iterator import ir as itir
from gt4py.next.iterator.ir_utils import ir_makers as im
from gt4py.next.program_processors.codegens.gtfn import gtfn_ir, itir_to_gtfn_ir as it2gtfn
from gt4py.next.type_system import type_translation
from gt4py.next.type_system import type_specifications as ts


Cell = gtx.Dimension("Cell")
Vertex = gtx.Dimension("Vertex")
KDim = gtx.Dimension("KDim", kind=gtx.DimensionKind.VERTICAL)


def test_funcall_to_op():
    testee = itir.FunCall(
        fun=itir.SymRef(id="plus"), args=[itir.SymRef(id="foo"), itir.SymRef(id="bar")]
    )
    expected = gtfn_ir.BinaryExpr(
        op="+", lhs=gtfn_ir.SymRef(id="foo"), rhs=gtfn_ir.SymRef(id="bar")
    )

    actual = it2gtfn.GTFN_lowering(
        grid_type=gtx.GridType.CARTESIAN, offset_provider_type={}, column_axis=None
    ).visit(testee)

    assert expected == actual


def test_unapplied_funcall_to_function_object():
    testee = itir.SymRef(id="plus")
    expected = gtfn_ir.SymRef(id="plus")

    actual = it2gtfn.GTFN_lowering(
        grid_type=gtx.GridType.CARTESIAN, offset_provider_type={}, column_axis=None
    ).visit(testee)

    assert expected == actual


@pytest.mark.parametrize(
    "dim, alias", [(Vertex, it2gtfn._horizontal_dimension), (KDim, it2gtfn._vertical_dimension)]
)
def test_unstructured_param_dimension_tag(dim, alias):
    # `dim` only appears in the type of the unused parameter, i.e. neither in the output domain
    # nor in an offset. The gtfn bindings still refer to the tag of this dimension.
    int32 = ts.ScalarType(kind=ts.ScalarKind.INT32)
    domain = im.domain(common.GridType.UNSTRUCTURED, {Cell: (0, 10)})
    testee = itir.Program(
        id="testee",
        function_definitions=[],
        params=[
            im.sym("unused", ts.FieldType(dims=[dim], dtype=int32)),
            im.sym("out", ts.FieldType(dims=[Cell], dtype=int32)),
        ],
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.as_fieldop(im.lambda_()(im.literal("1", "int32")), domain)(),
                domain=domain,
                target=im.ref("out"),
            )
        ],
    )
    result = it2gtfn.GTFN_lowering.apply(testee, offset_provider_type={}, column_axis=None)
    aliases = {str(tag.name.id): tag.alias for tag in result.offset_definitions}
    assert aliases[dim.value] == alias


def test_structured_used_connectivities_keeps_used_cartesian_connectivity_tags():
    vertex = common.Dimension("Vertex")
    edge = common.Dimension("Edge")
    v2e = common.Dimension("V2E", kind=common.DimensionKind.LOCAL)
    connectivity_type = common.NeighborConnectivityType(
        domain=(vertex, v2e),
        codomain=edge,
        skip_value=None,
        dtype=np.dtype(np.int32),
        max_neighbors=6,
    )
    program = itir.Program(
        id="testee",
        function_definitions=[],
        params=[im.sym("x"), im.sym("out")],
        declarations=[],
        body=[
            itir.SetAt(
                expr=im.shift("V2E", 0)("x"),
                domain=im.domain(common.GridType.CARTESIAN, {vertex: (0, 1)}),
                target=im.ref("out"),
            )
        ],
    )
    provider = {"V2E": connectivity_type, "E2C": connectivity_type, "IDim": common.Dimension("IDim")}

    used = it2gtfn._structured_used_connectivities(program, gtx.GridType.CARTESIAN, provider)
    actual = it2gtfn._collect_tag_definitions(program, gtx.GridType.CARTESIAN, used)

    assert set(used) == {"V2E"}
    assert set(actual) >= {"V2E", "Vertex", "Edge"}
    assert it2gtfn._structured_used_connectivities(program, gtx.GridType.UNSTRUCTURED, provider) is provider


def test_collect_local_dimensions_from_parameter_types():
    IDim = common.Dimension("IDim")
    JDim = common.Dimension("JDim")
    Kolor = common.Dimension("Kolor")
    V2E = common.Dimension("V2E", kind=common.DimensionKind.LOCAL)
    sign = gtx.as_field([IDim, JDim, Kolor, V2E], np.zeros((2, 3, 1, 6), dtype=np.float64))

    actual = it2gtfn._collect_local_dimensions_from_types(
        [im.sym("sign", type_translation.from_value(sign))],
        [],
    )

    assert set(actual) == {"V2E"}
