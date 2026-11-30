# GT4Py - GridTools Framework
#
# Copyright (c) 2014-2024, ETH Zurich
# All rights reserved.
#
# Please, refer to the LICENSE file in the root directory.
# SPDX-License-Identifier: BSD-3-Clause

"""Structured backend: per-Kolor stage domains for temporaries.

Domain inference treats `Kolor` as an ordinary axis. A structured stencil selects its shifts with
`if index(Kolor) >= k` ternaries, so the inferred domain of a temporary is the bounding box over
all Kolors and over the shifts of *all* branches. A temporary is then evaluated at border cells
that no consumer reads (e.g. kolor-0 cells at i=0 whose own stencil reads i-1), and those
evaluations read the packed inputs out of bounds (illegal address with GT4PY_MATERIALIZE_SHARED=1,
`compute_rho_theta_pgrad_and_update_vn`, R02B04).

This pass runs on the final program (after `create_global_tmps` and the last `infer_program`). It
walks the statements backwards. Each consumer is specialised per Kolor value k (`deref` of an
`index(Kolor)` argument -> literal k, constant folding removes the other branches), its shifts
are traced and each temporary collects one box per Kolor. A temporary's `SetAt` is then replaced
by one `SetAt` per Kolor whose domain is that box intersected with the old domain, so it never
computes more than before. Temporaries in an unsupported context keep their old statement.

Switch: GT4PY_KOLOR_SPLIT_TMPS (default "1"; only active with USE_STRUCTURED_BACKEND=1).
"""

from __future__ import annotations

import os
from typing import Any, Optional

from gt4py.eve import NodeTranslator
from gt4py.next import common
from gt4py.next.iterator import builtins, ir
from gt4py.next.iterator.ir_utils import common_pattern_matcher as cpm, domain_utils, ir_makers as im
from gt4py.next.iterator.ir_utils.domain_utils import SymbolicDomain, SymbolicRange
from gt4py.next.iterator.transforms import trace_shifts
from gt4py.next.iterator.transforms.constant_folding import ConstantFolding


KOLOR = "Kolor"


def enabled() -> bool:
    return (
        os.environ.get("USE_STRUCTURED_BACKEND", "0") == "1"
        and os.environ.get("GT4PY_KOLOR_SPLIT_TMPS", "1") == "1"
    )


class _Unsupported(Exception):
    pass


def _fold(e: ir.Expr) -> ir.Expr:
    return ConstantFolding.apply(e)  # type: ignore[return-value]


def _int(e: ir.Expr) -> Optional[int]:
    return domain_utils._static_bound(_fold(e))


def _kolor_dim(domain: SymbolicDomain) -> Optional[common.Dimension]:
    return next((d for d in domain.ranges if d.value == KOLOR), None)


def _norm(e: ir.Expr) -> ir.Expr:
    """Fold a bound; static ints (Literal or the structured backend's OffsetLiteral) -> int32 Literal."""
    e = _fold(e)
    v = domain_utils._static_bound(e)
    return im.literal_from_value(v) if v is not None else e


def _fold_domain(domain: SymbolicDomain) -> SymbolicDomain:
    return SymbolicDomain(
        domain.grid_type,
        {d: SymbolicRange(_norm(r.start), _norm(r.stop)) for d, r in domain.ranges.items()},
    )


def _per_kolor(domain: SymbolicDomain) -> Optional[dict[int, SymbolicDomain]]:
    """Split a domain into one domain per Kolor value; None if there is no literal Kolor range."""
    domain = _fold_domain(domain)
    kdim = _kolor_dim(domain)
    if kdim is None:
        return None
    lo, hi = _int(domain.ranges[kdim].start), _int(domain.ranges[kdim].stop)
    if lo is None or hi is None:
        return None
    return {
        k: SymbolicDomain(
            domain.grid_type,
            {
                d: (SymbolicRange(im.literal_from_value(k), im.literal_from_value(k + 1)) if d == kdim else r)
                for d, r in domain.ranges.items()
            },
        )
        for k in range(lo, hi)
    }


def _is_index_kolor(e: ir.Expr) -> bool:
    return (
        cpm.is_call_to(e, "index")
        and isinstance(e.args[0], ir.AxisLiteral)
        and e.args[0].value == KOLOR
    )


class _SubstituteKolorDeref(NodeTranslator):
    def visit_FunCall(self, node: ir.FunCall, *, params: set[str], value: ir.Literal) -> ir.Node:
        if (
            cpm.is_call_to(node, "deref")
            and isinstance(node.args[0], ir.SymRef)
            and node.args[0].id in params
        ):
            return value
        return self.generic_visit(node, params=params, value=value)


def _specialize(stencil: ir.Expr, args: list[ir.Expr], k: Optional[int]) -> ir.Expr:
    """Fold `index(Kolor)` arguments of a lambda stencil to the literal `k`."""
    if k is None or not isinstance(stencil, ir.Lambda):
        return stencil
    params = {p.id for p, a in zip(stencil.params, args) if _is_index_kolor(a)}
    if not params:
        return stencil
    value = im.literal(str(k), builtins.INTEGER_INDEX_BUILTIN)
    body = _SubstituteKolorDeref().visit(stencil.expr, params=params, value=value)
    return _fold(ir.Lambda(params=stencil.params, expr=body))


def _tmp_refs(e: ir.Node, tmps: set[str]) -> set[str]:
    return {
        n.id for n in e.pre_walk_values().if_isinstance(ir.SymRef) if n.id in tmps
    }


def _target_names(target: ir.Expr) -> Optional[list[str]]:
    if isinstance(target, ir.SymRef):
        return [target.id]
    if cpm.is_call_to(target, "make_tuple") and all(isinstance(a, ir.SymRef) for a in target.args):
        return [a.id for a in target.args]
    return None


class _KolorSplitTmps:
    def __init__(self, program: ir.Program, offset_provider: Any, symbolic_domain_sizes: Any):
        self.program = program
        self.offset_provider = offset_provider
        self.sizes = symbolic_domain_sizes
        self.tmps = {d.id for d in program.declarations}
        # per temporary: Kolor value (None = no Kolor axis) -> union of the boxes read
        self.needs: dict[str, dict[Optional[int], SymbolicDomain]] = {t: {} for t in self.tmps}
        self.bad: set[str] = set()
        self.n_split = 0

    # -- reads ----------------------------------------------------------------------------------
    def _add(self, tmp: str, dom: SymbolicDomain) -> None:
        kdim = _kolor_dim(dom)
        key: Optional[int] = None
        if kdim is not None:
            lo, hi = _int(dom.ranges[kdim].start), _int(dom.ranges[kdim].stop)
            if lo is None or hi != lo + 1:
                raise _Unsupported()
            key = lo
        dom = _fold_domain(dom)
        old = self.needs[tmp].get(key)
        self.needs[tmp][key] = dom if old is None else _fold_domain(domain_utils.domain_union(old, dom))

    def _record_reads(self, expr: ir.Expr, dom: SymbolicDomain, k: Optional[int]) -> ir.Expr:
        """Record the temporaries `expr` reads when evaluated on `dom` (Kolor k). Returns the
        expression to emit for this Kolor (the specialised one for an applied as_fieldop)."""
        refs = _tmp_refs(expr, self.tmps)
        if isinstance(expr, ir.SymRef):
            if expr.id in self.tmps:
                self._add(expr.id, dom)
            return expr
        if cpm.is_call_to(expr, "make_tuple"):
            for a in expr.args:
                self._record_reads(a, dom, k)
            return expr
        if cpm.is_call_to(expr, "tuple_get"):
            self._record_reads(expr.args[1], dom, k)
            return expr
        if cpm.is_applied_as_fieldop(expr):
            stencil = expr.fun.args[0]
            spec = _specialize(stencil, list(expr.args), k)
            if refs:
                shifts = trace_shifts.TraceShifts.trace_stencil(spec, num_args=len(expr.args))
                for arg, arg_shifts in zip(expr.args, shifts, strict=True):
                    arg_refs = _tmp_refs(arg, self.tmps)
                    if not arg_refs:
                        continue
                    if not isinstance(arg, ir.SymRef):
                        raise _Unsupported()  # nested expression around a temporary
                    for shift in arg_shifts:
                        if any(isinstance(s, trace_shifts.Sentinel) for s in shift):
                            raise _Unsupported()
                        self._add(arg.id, dom.translate(shift, self.offset_provider, self.sizes))
            if spec is stencil:
                return expr
            return im.as_fieldop(spec, *expr.fun.args[1:])(*expr.args)
        if refs:
            raise _Unsupported()
        return expr

    def _analyze(self, stmt: ir.SetAt, per_kolor: dict[Optional[int], SymbolicDomain]) -> dict:
        """Record reads for each Kolor; returns Kolor -> expression to emit. On failure every
        temporary read by the statement is marked bad (keeps its old domain)."""
        out = {}
        try:
            for k, dom in per_kolor.items():
                out[k] = self._record_reads(stmt.expr, dom, k)
        except (_Unsupported, NotImplementedError, AssertionError, ValueError, TypeError):
            self.bad |= _tmp_refs(stmt.expr, self.tmps)
            return {}
        return out

    # -- statements -----------------------------------------------------------------------------
    def _new_tmp_stmts(self, stmt: ir.SetAt, names: list[str]) -> Optional[list[ir.SetAt]]:
        if any(n in self.bad for n in names):
            return None
        old = SymbolicDomain.from_expr(stmt.domain)
        per_k = _per_kolor(old)
        if per_k is None:
            return None
        new_doms: dict[int, SymbolicDomain] = {}
        changed = False
        for k, old_k in per_k.items():
            need = [self.needs[n][k] for n in names if k in self.needs[n]]
            if any(None in self.needs[n] for n in names):
                return None  # read without a Kolor axis: keep
            if not need:
                changed = True  # no consumer reads this Kolor
                continue
            dom = _fold_domain(
                domain_utils.domain_intersection(domain_utils.domain_union(*need), old_k)
            )
            if dom.empty() is True:
                changed = True
                continue
            if dom != _fold_domain(old_k):
                changed = True
            new_doms[k] = dom
        if not changed:
            return None
        exprs = self._analyze(stmt, new_doms)
        if not exprs and new_doms:
            return None  # analysis failed: reads already marked bad by the old-domain fallback
        self.n_split += 1
        return [
            ir.SetAt(
                expr=_with_domain(exprs[k], dom.as_expr()), domain=dom.as_expr(), target=stmt.target
            )
            for k, dom in new_doms.items()
        ]

    def run(self) -> ir.Program:
        body = self.program.body
        if not all(isinstance(s, ir.SetAt) for s in body):
            # e.g. IfStmt: temporaries read or written inside a branch keep their domains
            for s in body:
                if not isinstance(s, ir.SetAt):
                    self.bad |= _tmp_refs(s, self.tmps)
        written: dict[str, int] = {}
        for s in body:
            if isinstance(s, ir.SetAt):
                for n in _target_names(s.target) or []:
                    written[n] = written.get(n, 0) + 1
        self.bad |= {n for n, c in written.items() if c > 1}

        new_body: list[ir.Stmt] = []
        for stmt in reversed(body):
            if not isinstance(stmt, ir.SetAt):
                new_body.append(stmt)
                continue
            names = _target_names(stmt.target)
            is_tmp = names is not None and all(n in self.tmps for n in names)
            replacement = self._new_tmp_stmts(stmt, names) if is_tmp else None
            if replacement is not None:
                new_body.extend(reversed(replacement))
                continue
            old = SymbolicDomain.from_expr(stmt.domain)
            per_k: dict[Optional[int], SymbolicDomain] = _per_kolor(old) or {None: old}  # type: ignore[assignment]
            self._analyze(stmt, per_k)
            new_body.append(stmt)
        new_body.reverse()
        return ir.Program(
            id=self.program.id,
            function_definitions=self.program.function_definitions,
            params=self.program.params,
            declarations=self.program.declarations,
            body=new_body,
        )


def _with_domain(expr: ir.Expr, domain: ir.Expr) -> ir.Expr:
    if cpm.is_applied_as_fieldop(expr) and len(expr.fun.args) > 1:
        return im.as_fieldop(expr.fun.args[0], domain)(*expr.args)
    return expr


def apply(program: ir.Program, *, offset_provider: Any, symbolic_domain_sizes: Any = None) -> ir.Program:
    if not enabled() or not program.declarations:
        return program
    pass_ = _KolorSplitTmps(program, offset_provider, symbolic_domain_sizes)
    result = pass_.run()
    if os.environ.get("GT4PY_KOLOR_SPLIT_TMPS_VERBOSE", "0") == "1":
        print(
            f"[kolor_split_tmps] {program.id}: split {pass_.n_split} temporaries, "
            f"kept {sorted(pass_.bad)}"
        )
    return result
