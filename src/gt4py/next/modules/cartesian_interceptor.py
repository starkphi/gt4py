import os
import functools
import time
import xarray as xr
import gt4py.next as gtx
import numpy as np
from icon4py.model.common.dimension import IDim, JDim, Kolor

try:
    import cupy as cp
except ImportError:
    cp = None

from gt4py.next.modules.translator import (
    IndexMap,
    StructuredRemapSizes,
    load_structured_remap_sizes_from_netcdf,
    build_index_map_from_lonlat_e2v,
    build_cell_ijk_maps,
    pack_vertex_field_to_structured,
    pack_edge_field_to_structured,
    pack_edge_field,
    pack_edge_field_compact,
    pack_vertex_field_padded,
    pack_cell_field_to_structured,
    unpack_vertex_field_to_unstructured,
    unpack_edge_field,
    unpack_cell_field_from_structured,
    precompute_sparse_pack_mapping,
    apply_sparse_pack_mapping,
    _read_e2v,
    _read_lonlat
)
from gt4py.next.iterator.transforms.map_dict import map_dict as _MAP_DICT
from gt4py.next.iterator import ir
from gt4py.next.otf import workflow as _otf_workflow

# Module-level global used to communicate symbolic_domain_sizes to the DaCe backend's
# apply_fieldview_transforms at compile time. This works across threads because:
# - The main thread sets it before calling _compiled_programs() (which blocks until done).
# - The DaCe thread-pool compilation reads it while the main thread is blocked.
# - It is cleared only after the blocking call returns, so no race condition exists.
_CURRENT_COMPILE_SDS: dict | None = None

# GT4PY_STRUCTURED_TIMING=1: accumulate per-program pack / compile-lookup / exec / unpack wall times and per-argument
# pack/unpack times; the report is printed at interpreter exit (first call of each program excluded: it compiles).
_TIMING = os.environ.get("GT4PY_STRUCTURED_TIMING", "0") == "1"
_TIMES: dict = {}  # program -> {"calls", "pack", "lookup", "exec", "unpack", "call", "nfields", "mbytes"}
_POOL_PEAK = [0, 0]  # cupy default memory pool: max used_bytes, max total_bytes seen after exec (GPU only)


# ---- B′ steps 1+2: write-through mirror cache (agent_reports/2026-11-10_perf_design.md §2 B′, decided 2026-11-11) ----
# A mirror is the packed structured field of an *input* argument, reused across calls while its unstructured source buffer U
# is unchanged. Outputs are still packed fresh and unpacked into U after exec (U stays current: Python may read it any time);
# unpacking into U drops every mirror whose source overlaps U's bytes (aliases such as a 2-D field and its 1-D view).
# Not seen: writes to U outside the wrapper (Python, unwrapped programs). Hence the cache is only switched on by the driver
# for the time loop (enable_mirror_cache), and GT4PY_GLOBAL_MIRROR_CHECK=1 repacks on every hit and compares bitwise.
# Step 2: after unpack, an output's frame gets its halo/dummy slots refreshed (GlobalPackTables.refresh_halo_xp) and is kept
# as the mirror of its U, so the next reader of U hits instead of re-gathering (opt out: GT4PY_GLOBAL_OUT_MIRRORS=0).
_MIRRORS: dict = {}  # key -> (structured field, source Field (strong ref: keeps the pointer from being reused), (lo, hi))
_MIRROR_STATE = {"enabled": False, "check": os.environ.get("GT4PY_GLOBAL_MIRROR_CHECK", "0") == "1",
                 "max": int(os.environ.get("GT4PY_GLOBAL_MIRROR_MAX", "1024"))}
_MIRROR_STATS = {"hit": 0, "miss": 0, "evict": 0, "invalidated": 0, "check_fail": 0, "out_kept": 0}


def enable_mirror_cache(enabled: bool = True) -> None:
    """Switch the input mirror cache on/off (global mode, cupy fields). Always starts/ends with an empty cache."""
    _MIRRORS.clear()
    _MIRROR_STATE["enabled"] = bool(enabled)


def invalidate_mirrors() -> None:
    """Drop all mirrors (call after writing unstructured fields outside the structured programs)."""
    _MIRROR_STATS["invalidated"] += len(_MIRRORS)
    _MIRRORS.clear()


def _byte_range(arr) -> tuple[int, int]:
    lo = hi = int(arr.data.ptr)
    for n, st in zip(arr.shape, arr.strides):
        if n == 0:
            return lo, lo
        if st < 0:
            lo += (n - 1) * st
        else:
            hi += (n - 1) * st
    return lo, hi + arr.itemsize


def _invalidate_overlapping(arr) -> None:
    lo, hi = _byte_range(arr)
    dead = [k for k, (_, _, (a, b)) in _MIRRORS.items() if a < hi and lo < b]
    for k in dead:
        del _MIRRORS[k]
    _MIRROR_STATS["invalidated"] += len(dead)


def _use_xp_pack(field) -> bool:
    """Global mode: pack/unpack cupy fields on the device instead of via host numpy.

    numpy fields keep the host path: the namespace path also works with numpy (bitwise equal, icon4py_kb/scripts/
    test_xp_pack.py) but packed ~25 % slower on CPU (gtfn_cpu R02B04 JW: pack 53.6 s vs 42.3 s; extra full pass).
    GT4PY_GLOBAL_PACK_DEVICE=0 restores the host path for cupy too (A/B check). The DaCe K-layout experiments
    (DACE_K_WARP, DACE_K_INNER_LAYOUT) re-pack from host arrays and keep the host path."""
    return (
        cp is not None
        and isinstance(getattr(field, "ndarray", None), cp.ndarray)
        and os.environ.get("GT4PY_GLOBAL_PACK_DEVICE", "1") != "0"
        and os.environ.get("DACE_K_WARP", "0") == "0"
        and os.environ.get("DACE_K_INNER_LAYOUT", "0") != "1"
    )
_ARG_TIMES: dict = {}  # (program, arg, "pack"|"unpack", kind) -> [calls, seconds]
_COMPILE_TIMES: dict = {}  # program -> [compiles, seconds] (setup_program: passes + codegen + build or build-cache lookup)
_FIRST_CALL: dict = {}  # program -> seconds of the first call of each wrapper instance (compile + first pack/exec/unpack)

# GT4PY_STRUCTURED_TRANSLATION_CACHE (default 1; 0 = off, e.g. when debugging the passes): persistent cache of the gtfn translation (structured passes + codegen) across
# processes. The interceptor normally switches the translation cache off because its upstream key (ITIR fingerprint) lacks
# symbolic_domain_sizes / horizontal_start; this one adds sds, the GT4PY_*/USE_STRUCTURED* env (mesh, pack tables, pass
# switches) and a hash of the gt4py sources (so a cache copied with CACHE_FROM never outlives a code change).
_TRANSLATION_CACHE_ON = os.environ.get("GT4PY_STRUCTURED_TRANSLATION_CACHE", "1") != "0"
_TC_ENV_EXCLUDE = {"GT4PY_BUILD_CACHE_DIR", "GT4PY_BUILD_CACHE_LIFETIME", "GT4PY_PRINT_IR_FILE", "GT4PY_STRUCTURED_TIMING",
                   "GT4PY_GLOBAL_MIRROR_CHECK", "GT4PY_STRUCTURED_TRANSLATION_CACHE", "GT4PY_BUILD_JOBS"}
_TC_STATS = {"hit": 0, "miss": 0}


def _tc_canon(v):
    """Canonical, pickle-stable form of symbolic_domain_sizes values for the cache key."""
    if isinstance(v, dict):
        return tuple(sorted(((repr(k), _tc_canon(x)) for k, x in v.items()), key=lambda kv: kv[0]))
    if isinstance(v, (list, tuple)):
        return tuple(_tc_canon(x) for x in v)
    if isinstance(v, (set, frozenset)):
        return tuple(sorted(repr(_tc_canon(x)) for x in v))
    if isinstance(v, np.ndarray):
        import hashlib

        return ("ndarray", str(v.dtype), v.shape, hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest())
    if isinstance(v, np.generic):
        return v.item()
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    return repr(v)  # an address in a repr only costs cache misses, never a wrong hit


@functools.cache
def _tc_source_hash() -> str:
    import hashlib
    import pathlib

    root = pathlib.Path(gtx.__file__).parent
    h = hashlib.sha256()
    for f in sorted(root.rglob("*.py")):
        h.update(str(f.relative_to(root)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


def _structured_translation_cache(translation_step, sds: dict):
    """Wrap a gtfn translation step in a persistent, sds-aware translation cache (merge-test-main: main's toolchain
    builders take the step through `make_gtfn_toolchain(translation=...)`, and CachedStep keys on fingerprinters)."""
    from gt4py._core import filecache
    from gt4py.eve import utils as eve_utils
    from gt4py.next import config as _cfg, fingerprinting as _fp

    env = tuple(sorted((k, v) for k, v in os.environ.items()
                       if (k.startswith("GT4PY_") or k.startswith("USE_STRUCTURED")) and k not in _TC_ENV_EXCLUDE))
    extra = eve_utils.content_hash((_tc_canon(sds), env, _tc_source_hash()))

    def input_fingerprint(program_def) -> str:
        return _fp.strict_fingerprinter(program_def) + "_" + extra

    return _CountingCachedStep(
        step=translation_step,
        input_fingerprinter=input_fingerprint,
        step_fingerprinter=_fp.lenient_fingerprinter,
        cache=filecache.FileCache(str(_cfg.BUILD_CACHE_DIR / "structured_translation_cache")),
    )


class _CountingCachedStep(_otf_workflow.CachedStep):
    """CachedStep that counts translation-cache hits/misses for the timing report."""

    def __call__(self, inp):
        _TC_STATS["hit" if self.cache_key(inp) in self.cache else "miss"] += 1
        return super().__call__(inp)


def _report_timing() -> None:
    if not _TIMES:
        return
    keys = ("pack", "lookup", "exec", "unpack", "call", "nfields", "mbytes")
    tot = {k: sum(t[k] for t in _TIMES.values()) for k in keys}
    tot["calls"] = sum(t["calls"] for t in _TIMES.values())

    def _other(t):  # call time not in pack/lookup/exec/unpack: argument mapping, thresholds, strides, Python glue
        return t["call"] - t["pack"] - t["lookup"] - t["exec"] - t["unpack"]

    print("===== structured wrapper timing (s, first call per program excluded) =====")
    print(f"{'program':55s} {'calls':>6s} {'pack':>9s} {'lookup':>9s} {'exec':>9s} {'unpack':>9s} {'other':>8s} {'call':>9s}"
          f" {'fld/call':>8s} {'MB/call':>8s}")
    for name, t in sorted(_TIMES.items(), key=lambda kv: -kv[1]["call"]):
        n = max(t["calls"], 1)
        print(f"{name[:55]:55s} {t['calls']:6d} {t['pack']:9.3f} {t['lookup']:9.3f} {t['exec']:9.3f} {t['unpack']:9.3f}"
              f" {_other(t):8.3f} {t['call']:9.3f} {t['nfields'] / n:8.1f} {t['mbytes'] / n:8.1f}")
    print(f"{'TOTAL':55s} {tot['calls']:6d} {tot['pack']:9.3f} {tot['lookup']:9.3f} {tot['exec']:9.3f} {tot['unpack']:9.3f}"
          f" {_other(tot):8.3f} {tot['call']:9.3f} {tot['nfields']:8d} {tot['mbytes']:8.0f}")
    if _COMPILE_TIMES:
        n = sum(c for c, _ in _COMPILE_TIMES.values())
        print(f"compile (setup_program): {n} compiles, {sum(t for _, t in _COMPILE_TIMES.values()):.1f} s;"
              f" first calls total {sum(_FIRST_CALL.values()):.1f} s; translation cache {_TC_STATS}"
              f" ({'on' if _TRANSLATION_CACHE_ON else 'off'})")
        for name, (c, t) in sorted(_COMPILE_TIMES.items(), key=lambda kv: -kv[1][1])[:15]:
            print(f"  compile {t:8.2f} s {c:3d}x  first call {_FIRST_CALL.get(name, 0.0):8.2f} s  {name}")
    if any(_MIRROR_STATS.values()):
        print(f"mirror cache: {_MIRROR_STATS}, entries at exit {len(_MIRRORS)}")
    if _POOL_PEAK[1]:
        print(f"cupy pool peak after exec: used {_POOL_PEAK[0] / 2**30:.2f} GiB, held {_POOL_PEAK[1] / 2**30:.2f} GiB")
    by_kind: dict = {}
    for (_, _, what, kind), (_, s) in _ARG_TIMES.items():
        by_kind[what, kind] = by_kind.get((what, kind), 0.0) + s
    print("by argument kind:", {f"{w}/{k}": round(s, 3) for (w, k), s in sorted(by_kind.items())})
    print("top 30 arguments:")
    for (prog, arg, what, kind), (n, s) in sorted(_ARG_TIMES.items(), key=lambda kv: -kv[1][1])[:30]:
        print(f"  {s:9.3f} s {n:6d}x  {what:6s} {kind:7s} {prog[:45]}.{arg}")


def _arg_kind(field) -> str:
    dims = getattr(getattr(field, "domain", None), "dims", None)
    if not dims:
        return "scalar"
    if len(dims) > 1 and getattr(dims[1], "kind", None) == gtx.DimensionKind.LOCAL:
        return "sparse"
    return "dense"


def _add_arg_time(prog: str, arg: str, what: str, field, seconds: float) -> None:
    rec = _ARG_TIMES.setdefault((prog, arg, what, _arg_kind(field)), [0, 0.0])
    rec[0] += 1
    rec[1] += seconds


if _TIMING:
    import atexit

    atexit.register(_report_timing)


def get_compile_sds() -> dict | None:
    """Return the symbolic_domain_sizes currently being compiled, or None."""
    return _CURRENT_COMPILE_SDS


def _parse_map_dict_remap_table() -> dict[str, dict[int, dict[int, tuple[int, int, int]]]]:
    """
    Parse the map_dict into a nested lookup table:
      conn_name -> center_kolor -> slot -> (di, dj, neighbor_kolor_abs)

    For "shift" entries the same relative shift applies to all center kolors.
    For "concat_where" entries each branch covers a range of center kolors.
    The Kolor offset in the shifts is *relative*, so neighbor_kolor_abs = center_kolor + dk.
    """
    # Maximum number of kolors (0, 1, 2) per element type used in map_dict
    _MAX_KOLOR = 3

    def _extract_shift(shifts_tuple: tuple) -> tuple[int, int, int]:
        """Extract (di, dj, dk) from a flat shifts tuple."""
        vals: dict[str, int] = {}
        it = iter(shifts_tuple)
        for axis_lit, offset_lit in zip(it, it):
            axis = axis_lit.value
            offset = offset_lit.value
            vals[axis] = int(offset)
        return vals.get("IDim", 0), vals.get("JDim", 0), vals.get("Kolor", 0)

    def _kolor_range_from_domain(domain) -> tuple[int, int]:
        """Return (start, stop) kolor range from a _kolor_slice domain node, or None for else branch."""
        if domain is None:
            return None
        # domain is an ir.FunCall to im.domain; navigate its structure to find the Kolor range
        # The domain is built as ir.FunCall(fun=..., args=[ir.FunCall(fun=named_range, args=[Kolor, start, stop])])
        # We just need to check if it has the right form; extract start/stop offset literals.
        try:
            named_ranges = domain.args  # list of named_range calls
            for nr in named_ranges:
                dim_arg = nr.args[0]
                if isinstance(dim_arg, ir.AxisLiteral) and dim_arg.value == "Kolor":
                    start = nr.args[1].value
                    stop = nr.args[2].value
                    return int(start), int(stop)
        except (AttributeError, IndexError, TypeError):
            pass
        return None

    table: dict[str, dict[int, dict[int, tuple[int, int, int]]]] = {}

    for (conn_lit, slot_lit), entry in _MAP_DICT.items():
        conn_name: str = conn_lit.value
        slot: int = int(slot_lit.value)

        if conn_name not in table:
            table[conn_name] = {}

        kind = entry["kind"]

        if kind == "shift":
            di, dj, dk = _extract_shift(entry["shifts"])
            # Same mapping for all center kolors
            for ck in range(_MAX_KOLOR):
                nk = ck + dk
                table[conn_name].setdefault(ck, {})[slot] = (di, dj, nk)

        elif kind == "concat_where":
            branches = entry["branches"]
            # Each branch is (domain_or_None, shifts_tuple)
            # Collect (kolor_range, shift) pairs, then resolve the "else" branch
            resolved: list[tuple[tuple[int, int] | None, tuple[int, int, int]]] = []
            else_shift: tuple[int, int, int] | None = None

            for domain, shifts in branches:
                di, dj, dk = _extract_shift(shifts)
                if domain is None:
                    else_shift = (di, dj, dk)
                else:
                    krange = _kolor_range_from_domain(domain)
                    resolved.append((krange, (di, dj, dk)))

            # Determine which kolors are covered by explicit branches
            covered = set()
            for krange, shift in resolved:
                if krange is not None:
                    for ck in range(krange[0], krange[1]):
                        covered.add(ck)
                        nk = ck + shift[2]
                        table[conn_name].setdefault(ck, {})[slot] = (shift[0], shift[1], nk)

            # The else branch covers all remaining kolors in [0, MAX_KOLOR)
            if else_shift is not None:
                for ck in range(_MAX_KOLOR):
                    if ck not in covered:
                        nk = ck + else_shift[2]
                        table[conn_name].setdefault(ck, {})[slot] = (else_shift[0], else_shift[1], nk)

    return table


# Built once at module import time; keyed by connectivity name (e.g. "E2C2E", "C2E", "V2E").
_SPARSE_REMAP_TABLE: dict[str, dict[int, dict[int, tuple[int, int, int]]]] = _parse_map_dict_remap_table()

# Maps local Dim suffix (as it appears in field.domain.dims[1].value) to the connectivity name
# used in map_dict and in the offset_provider key.
# e.g. "E2C2E" -> "E2C2E", "E2C2EO" -> "E2C2EO", "E2C" -> "E2C", etc.
# We detect automatically by matching the dim value to a key in _SPARSE_REMAP_TABLE.

# Prefix of the connectivity name determines the center element type.
_CENTER_ELEMENT_BY_PREFIX: dict[str, str] = {
    "E": "Edge",
    "C": "Cell",
    "V": "Vertex",
}

# gtx.int32 stencil parameters that represent flat edge-index zone boundaries.
# For each such param found in call kwargs the wrapper computes per-kolor (i,j) bounds
# from the edge_to_ijk mapping and bakes them into symbolic_domain_sizes so that
# cart_unroll.py can use them instead of the symmetric extra_halo heuristic.
_KNOWN_EDGE_THRESHOLD_PARAMS: frozenset[str] = frozenset({
    "start_2nd_nudge_line_idx_e",
    "start_nudging_line_idx_e",
    "start_halo_level_2_idx_e",
    "start_edge_lateral_boundary",
    "start_edge_lateral_boundary_level_7",
    "start_edge_nudging_level_2",
    "end_edge_nudging",
    "end_edge_halo",
    "horizontal_start_distance",
    "horizontal_end_distance",
})

_KNOWN_CELL_THRESHOLD_PARAMS: frozenset[str] = frozenset({
    "lateral_boundary_level_2",
})

# Scalar boolean program parameters whose runtime values should be baked in at
# compile time so that dead-code elimination can fold the inactive branch.
# pre_inline_scalar_params (pass_manager.py) substitutes these as ir.Literal(bool)
# → dead_code_elimination removes the unused `if/else` branch from the GT4Py IR
# → DaCe never sees the dead conditional states → fewer kernels compiled.
_KNOWN_BOOL_SCALAR_PARAMS: frozenset[str] = frozenset({
    "limited_area",
})
# GT4PY_STRUCTURED_STATIC_VARIANTS (default 1): also bake the static params that icon4py's setup_program declares
# (keys of `variants` + scalar `constant_args`, passed as `static_params`) per call value, as the unstructured path does
# via Program.compile. They reach pre_inline_scalar_params as `__static_scalar__<name>` sds keys (typed literals:
# bool / int / float), so e.g. `if is_iau_active` / `rayleigh_type == 2` fold away. Without it a runtime `if` keeps dead
# tuple branches (global_tmps then skips the SetAt, merge_test "Failure 6") and shared values become global temporaries.
_STATIC_VARIANTS_ON = os.environ.get("GT4PY_STRUCTURED_STATIC_VARIANTS", "1") != "0"


def _static_scalar_value(val):
    """Typed Python value of a static scalar call argument (bool / int / float), or None."""
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):  # incl. IntEnum (e.g. RayleighType)
        return int(val)
    if isinstance(val, (float, np.floating)):
        return float(val)
    return None


def _inject_edge_range_bounds(
    edge_mapping_rows: tuple[tuple[int, ...], ...],
    thresh_dict: dict[str, int],
    sds: dict,
    max_i: int,
    max_j: int,
) -> None:
    """Detect paired (horizontal_start_X / horizontal_end_X) thresholds and inject per-kolor
    range bounds for [start, end) so that `and_(EdgeDim>=start, EdgeDim<end)` can be expressed
    as a single structured domain condition rather than `and_(cond, not_(cond))`."""
    from gt4py.next.iterator.transforms.cart_unroll import _derive_entity_range_bounds_from_mapping

    for start_name, start_val in thresh_dict.items():
        for prefix in ("horizontal_start_", "start_"):
            if not start_name.startswith(prefix):
                continue
            suffix = start_name[len(prefix):]
            end_prefix = prefix.replace("start", "end")
            end_name = f"{end_prefix}{suffix}"
            if end_name not in thresh_dict:
                continue
            end_val = thresh_dict[end_name]
            if end_val <= start_val:
                continue
            range_bounds = _derive_entity_range_bounds_from_mapping(
                "Edge",
                mapping_rows=edge_mapping_rows,
                horizontal_start=start_val,
                horizontal_end=end_val,
                max_i=max_i,
                max_j=max_j,
            )
            if range_bounds is None:
                continue
            range_key = f"{start_name}|{end_name}"
            for kolor, (ilo, jlo, ihi, jhi) in range_bounds.items():
                sds[f"{range_key}_k{kolor}_ilo"] = ilo
                sds[f"{range_key}_k{kolor}_jlo"] = jlo
                sds[f"{range_key}_k{kolor}_ihi"] = ihi + 1  # exclusive
                sds[f"{range_key}_k{kolor}_jhi"] = jhi + 1  # exclusive


def pack_sparse_local_field_to_structured(
    coeff: np.ndarray,
    connectivity: np.ndarray,
    index_map: IndexMap,
    local_dim_name: str,
    *,
    cell_to_ijk: np.ndarray | None = None,
) -> np.ndarray:
    """Pack sparse-local coefficients into structured [I, J, Kolor, Local, ...].

    Args:
        coeff: Unstructured sparse-local coefficients, shape [center, local, ...].
        connectivity: Unstructured local connectivity, shape [center, local].
        index_map: Structured index map.
        local_dim_name: Connectivity/local dimension name (e.g. "V2E", "E2C2E").
        cell_to_ijk: Optional cell mapping for cell-centered connectivities.
    """
    if coeff.ndim < 2:
        raise ValueError("Sparse-local coefficients must have at least 2 dimensions [center, local, ...].")

    remap = _SPARSE_REMAP_TABLE.get(local_dim_name)
    if remap is None:
        raise KeyError(f"Unsupported sparse-local dimension '{local_dim_name}'.")

    conn = np.asarray(connectivity, dtype=np.int32)
    if conn.ndim != 2:
        raise ValueError("Sparse-local connectivity must be 2-D [center, local].")

    ni, nj, n_kolor = index_map.ijk_to_edge.shape
    max_i, max_j = index_map.ij_to_vertex.shape
    n_local = coeff.shape[1]
    tail_shape = coeff.shape[2:]

    if np.issubdtype(coeff.dtype, np.integer):
        out = np.full((ni, nj, n_kolor, n_local, *tail_shape), -1, dtype=coeff.dtype)
    else:
        out = np.zeros((ni, nj, n_kolor, n_local, *tail_shape), dtype=coeff.dtype)

    if local_dim_name == "E2C":
        n_elem = min(coeff.shape[0], index_map.edge_to_ijk.shape[0])
        n_local_eff = min(n_local, conn.shape[1])
        for elem in range(n_elem):
            ci, cj, ck = (int(v) for v in index_map.edge_to_ijk[elem])
            if ci < 0 or cj < 0 or ck < 0:
                continue
            for local in range(n_local_eff):
                out[ci, cj, ck, local, ...] = coeff[elem, local, ...]
        return out

    center_type = _CENTER_ELEMENT_BY_PREFIX.get(local_dim_name[0], "Edge")

    rel_to_slots: dict[int, dict[tuple[int, int, int], list[int]]] = {}
    for ck, slot_map in remap.items():
        r2s: dict[tuple[int, int, int], list[int]] = {}
        for slot, (di, dj, nk) in slot_map.items():
            key = (di, dj, nk)
            r2s.setdefault(key, []).append(slot)
        rel_to_slots[int(ck)] = r2s

    def _normalize(delta: int, period: int) -> int:
        if period <= 0:
            return delta
        half = period // 2
        if delta > half:
            return delta - period
        if delta < -half:
            return delta + period
        return delta

    def _center_ijk(element_idx: int) -> tuple[int, int, int] | None:
        if center_type == "Edge":
            ijk = index_map.edge_to_ijk[element_idx]
            return int(ijk[0]), int(ijk[1]), int(ijk[2])
        if center_type == "Vertex":
            ij = index_map.vertex_to_ij[element_idx]
            return int(ij[0]), int(ij[1]), 0
        if center_type == "Cell":
            if cell_to_ijk is None or element_idx >= cell_to_ijk.shape[0]:
                return None
            ijk = cell_to_ijk[element_idx]
            return int(ijk[0]), int(ijk[1]), int(ijk[2])
        return None

    def _neighbor_ijk(neighbor_idx: int) -> tuple[int, int, int] | None:
        _last2 = local_dim_name.rfind("2")
        _nb_char = local_dim_name[_last2 + 1] if _last2 >= 0 and _last2 + 1 < len(local_dim_name) else local_dim_name[-1]
        ntype = _CENTER_ELEMENT_BY_PREFIX.get(_nb_char, "Edge")
        if ntype == "Edge":
            ijk = index_map.edge_to_ijk[neighbor_idx]
            return int(ijk[0]), int(ijk[1]), int(ijk[2])
        if ntype == "Vertex":
            ij = index_map.vertex_to_ij[neighbor_idx]
            return int(ij[0]), int(ij[1]), 0
        if ntype == "Cell":
            if cell_to_ijk is None or neighbor_idx >= cell_to_ijk.shape[0]:
                return None
            ijk = cell_to_ijk[neighbor_idx]
            return int(ijk[0]), int(ijk[1]), int(ijk[2])
        return None

    n_elem = min(coeff.shape[0], conn.shape[0])
    for elem in range(n_elem):
        center = _center_ijk(elem)
        if center is None:
            continue
        ci, cj, ck = center
        if ck < 0:
            continue
        r2s = rel_to_slots.get(ck, {})
        for local in range(min(n_local, conn.shape[1])):
            neighbor_idx = int(conn[elem, local])
            if neighbor_idx < 0:
                continue
            nbr = _neighbor_ijk(neighbor_idx)
            if nbr is None:
                continue
            ni_, nj_, nk_ = nbr
            rel = (
                _normalize(ni_ - ci, max_i),
                _normalize(nj_ - cj, max_j),
                nk_,
            )
            slots = r2s.get(rel)
            if slots is None:
                continue
            for slot in slots:
                if slot < n_local:
                    out[ci, cj, ck, slot, ...] = coeff[elem, local, ...]
    return out

_CACHED_INDEX_MAP = None
_CACHED_REMAP_SIZES = None
_CACHED_EDGE_COUNT = None


def _swap_index_map_edge_colors(index_map: IndexMap, color_a: int = 0, color_b: int = 2) -> IndexMap:
    ijk_to_edge = np.array(index_map.ijk_to_edge, copy=True)
    edge_to_ijk = np.array(index_map.edge_to_ijk, copy=True)

    tmp = np.array(ijk_to_edge[:, :, color_a], copy=True)
    ijk_to_edge[:, :, color_a] = ijk_to_edge[:, :, color_b]
    ijk_to_edge[:, :, color_b] = tmp

    mask_a = edge_to_ijk[:, 2] == color_a
    mask_b = edge_to_ijk[:, 2] == color_b
    edge_to_ijk[mask_a, 2] = color_b
    edge_to_ijk[mask_b, 2] = color_a

    return IndexMap(
        vertex_to_ij=index_map.vertex_to_ij,
        row_lengths=index_map.row_lengths,
        row_offsets=index_map.row_offsets,
        ij_to_vertex=index_map.ij_to_vertex,
        edge_to_ijk=edge_to_ijk,
        ijk_to_edge=ijk_to_edge,
    )


def _build_periodic_square_index_map(e2v: np.ndarray) -> tuple[IndexMap, StructuredRemapSizes] | None:
    n_edge = int(e2v.shape[0])
    n_vertex = int(e2v.max()) + 1 if e2v.size else 0
    side = int(round(np.sqrt(n_vertex)))
    if side * side != n_vertex or n_edge != 3 * n_vertex:
        return None

    vertex_to_ij = np.zeros((n_vertex, 2), dtype=np.int32)
    ij_to_vertex = np.zeros((side, side), dtype=np.int32)
    for vertex in range(n_vertex):
        i, j = divmod(vertex, side)
        vertex_to_ij[vertex] = (i, j)
        ij_to_vertex[i, j] = vertex

    row_lengths = np.full((side,), side, dtype=np.int32)
    row_offsets = (np.arange(side, dtype=np.int32) * side).astype(np.int32)

    ijk_to_edge = np.full((side, side, 3), -1, dtype=np.int32)
    edge_to_ijk = np.full((n_edge, 3), -1, dtype=np.int32)

    def _assign(i: int, j: int, kolor: int, edge_id: int) -> None:
        if ijk_to_edge[i, j, kolor] != -1:
            raise ValueError(
                f"Ambiguous periodic mapping at (i={i}, j={j}, kolor={kolor}) for edge {edge_id}."
            )
        ijk_to_edge[i, j, kolor] = edge_id
        edge_to_ijk[edge_id] = (i, j, kolor)

    for edge_id, (vertex_a, vertex_b) in enumerate(e2v.astype(np.int32, copy=False)):
        i_a, j_a = vertex_to_ij[int(vertex_a)]
        i_b, j_b = vertex_to_ij[int(vertex_b)]
        di = (int(i_b) - int(i_a)) % side
        dj = (int(j_b) - int(j_a)) % side

        if (di, dj) == (1 % side, 0):
            _assign(int(i_a), int(j_a), 0, edge_id)
        elif (di, dj) == (0, 1 % side):
            _assign(int(i_a), int(j_a), 1, edge_id)
        elif (di, dj) == (1 % side, 1 % side):
            _assign(int(i_a), int(j_a), 2, edge_id)
        elif (di, dj) == ((side - 1) % side, 0):
            _assign(int(i_b), int(j_b), 0, edge_id)
        elif (di, dj) == (0, (side - 1) % side):
            _assign(int(i_b), int(j_b), 1, edge_id)
        elif (di, dj) == ((side - 1) % side, (side - 1) % side):
            _assign(int(i_b), int(j_b), 2, edge_id)
        else:
            return None

    if np.any(ijk_to_edge < 0):
        return None

    index_map = IndexMap(
        vertex_to_ij=vertex_to_ij,
        row_lengths=row_lengths,
        row_offsets=row_offsets,
        ij_to_vertex=ij_to_vertex,
        edge_to_ijk=edge_to_ijk,
        ijk_to_edge=ijk_to_edge,
    )
    remap_sizes = StructuredRemapSizes(
        nx=max(side - 1, 1),
        ny=max(side - 1, 1),
        max_i=side,
        max_j=side,
        vertex_size=n_vertex,
        edge_size_padded=3 * side * side,
        cell_size=0,
        lateral=0,
    )
    return index_map, remap_sizes

# Pole seams (halo_exchange.md §8.5, option A): at reversed halo edge slots the kernel's implicit normal (lattice E2C[0] -> E2C[1])
# is the owner's normal reversed, so normal-vector edge data is packed with e_sign (-1 there) into the local frame.
# Both lists are by icon4py program argument name and cover every Edge / sparse argument of the dycore, diffusion and common
# programs (audit: halo_exchange.md §8.8; tracer advection is not classified yet). In global mode an unlisted name raises (_check_global_name), so a new stencil cannot
# silently miss a sign. Only reads through a neighbour access at a reversed slot see the sign; pointwise and output fields are
# classified anyway so the check stays total.
# Dense edge fields that flip with the edge normal: normal / tangential components, their tendencies and fluxes, d/dn and d/dt slopes.
_GLOBAL_VECTOR_EDGE_FIELDS = frozenset({
    # normal wind and its time levels / averages
    "vn", "vn_in", "next_vn", "current_vn", "vn_new", "vn_now", "vn_nnew", "vn_nnow", "vn_traj", "vn_ie", "vn_on_half_levels",
    "vec_e", "p_vn_in", "p_e_in", "z_vn_avg", "spatially_averaged_vn", "substep_and_spatially_averaged_vn",
    "flux_or_velocity", "spatially_averaged_flux_or_velocity", "interpolant", "interpolation_to_half_levels_vp",
    # tangential wind
    "vt", "p_vt_out", "tangential_wind", "tangential_wind_on_half_levels", "z_vt_ie",
    # tendencies, increments, gradients along the normal
    "ddt_vn_apc", "ddt_vn_apc_ntl1", "ddt_vn_apc_ntl2", "ddt_vn_phy", "predictor_normal_wind_advective_tendency",
    "corrector_normal_wind_advective_tendency", "normal_wind_advective_tendency", "normal_wind_tendency_due_to_slow_physics_process",
    "normal_wind_iau_increment", "vn_incr", "grf_tend_vn", "horizontal_pressure_gradient", "z_gradh_exner",
    "hydrostatic_correction_on_lowest_level", "z_hydro_corr", "horizontal_gradient_of_normal_wind_divergence",
    "z_graddiv_vn", "z_graddiv2_vn", "z_nabla2_e", "z_nabla4_e2",
    # normal fluxes
    "mass_fl_e", "mass_flx_me", "mass_flux_at_edges_on_model_levels", "substep_averaged_mass_flux",
    "theta_v_flux_at_edges_on_model_levels", "z_theta_v_fl_e",
    # terrain slopes along normal / tangent (average_two_vertical_levels_downwards_on_edges gets ddxn/ddxt_z_half_e)
    "ddxn_z_full", "ddxt_z_full", "ddxn_z_half_e", "ddxt_z_half_e", "input_field", "average",
    # back-trajectory distances in the edge's (normal, tangent) frame
    "p_distv_bary_1", "p_distv_bary_2",
    # Cartesian / local components of the edge normal and tangent (geometry, pointwise)
    "normal_x", "normal_y", "normal_z", "tangent_x", "tangent_y", "tangent_z", "normal_u", "normal_v", "tangent_u", "tangent_v",
})
# Dense edge fields that do not flip: scalars at edges, geographic (u, v) components, metrics, masks, geometry, and
# relative orientations (tangent_orientation, edge_orientation: normal and tangent flip together, E2V order with them).
_GLOBAL_SCALAR_EDGE_FIELDS = frozenset({
    "z_rho_e", "rho_at_edges_on_model_levels", "z_theta_v_e", "theta_v_at_edges_on_model_levels", "z_kin_hor_e",
    "horizontal_kinetic_energy_at_edges_on_model_levels", "z_w_concorr_me", "contravariant_correction_at_edges_on_model_levels",
    "z_v_grad_w", "horizontal_advection_of_w_at_edges_on_half_levels", "kh_smag", "kh_smag_e", "kh_smag_ec",
    "reference_rho_at_edges_on_model_levels", "reference_theta_at_edges_on_model_levels", "rho_ref_me", "theta_ref_me",
    "edge_kdim_field_with_zero_wp_1", "edge_kdim_field_with_zero_wp_2", "out_field",
    "wgtfac_e", "wgtfacq_e", "ddqz_z_full_e", "pg_exdist", "pg_exdist_dsl", "e_lev", "flat_idx_max", "nudgecoeff_e", "nudging_coefficients_for_edges", "refin_ctrl", "e_refin_ctrl",
    "hmask_dd3d", "horizontal_mask_for_3d_divdamp", "owner_mask", "e_owner_mask",
    "area", "area_edge", "length", "primal_edge_length", "dual_edge_length", "far_vertex_distance", "inv_dual_edge_length",
    "inv_primal_edge_length", "inv_vert_vert_length", "f", "f_inverse", "coriolis_frequency", "coriolis_parameter",
    "tangent_orientation", "edge_orientation", "lat", "lon", "edge_lat", "edge_lon", "edge_center_lat", "edge_x", "edge_y",
    "edge_neighbor_0_lat", "edge_neighbor_0_lon", "edge_neighbor_1_lat", "edge_neighbor_1_lon",
    "u", "v", "x", "y", "z", "u_cell_1", "u_cell_2", "v_cell_1", "v_cell_2",
    "u_vertex_1", "u_vertex_2", "u_vertex_3", "u_vertex_4", "v_vertex_1", "v_vertex_2", "v_vertex_3", "v_vertex_4",
    # generic POINTWISE math programs (generic_math_operations.py: copy_field_on_edge_k, a + c*b; main's diffusion copies vn
    # with them): no neighbour reads, so the mirror sign never reaches an owned value -> unsigned is right for vector fields too
    "field", "output_field", "field_a", "field_b",
})
assert not _GLOBAL_VECTOR_EDGE_FIELDS & _GLOBAL_SCALAR_EDGE_FIELDS
# Sparse coefficients: (sign of the centre edge, sign of the target edge). Centre: the coefficient carries the centre edge's
# orientation (projects onto / differentiates along its normal or tangent); lattice-ordered differences (x[E2C[1]] - x[E2C[0]])
# flip by themselves and need no sign. Target: it multiplies a vector edge field read at the target slot (edge targets only).
# A coefficient and the field it multiplies are signed together: one-hop sums at owned centres stay unchanged (sign^2 = 1).
_GLOBAL_SPARSE_SIGNS = {
    "geofac_grdiv": (True, True), "e_flx_avg": (True, True), "rbf_vec_coeff_e": (True, True), "ptr_coeff": (True, True),
    # vn -> divergence / vorticity / (u, v) at cells (C2E, C2E2C2E) and vertices (V2E; rbf_vec_coeff_v is passed as ptr_coeff_1/2)
    "geofac_div": (False, True), "geofac_rot": (False, True), "ptr_coeff_1": (False, True), "ptr_coeff_2": (False, True),
    # edge normal / tangent in the neighbour's frame, cell positions in the edge's (normal, tangent) frame
    "coeff_gradekin": (True, False), "primal_normal_vert_v1": (True, False), "primal_normal_vert_v2": (True, False),
    "primal_normal_vert_x": (True, False), "primal_normal_vert_y": (True, False),
    "dual_normal_vert_x": (True, False), "dual_normal_vert_y": (True, False),
    "primal_normal_cell_1": (True, False), "primal_normal_cell_2": (True, False),
    "primal_normal_cell_x": (True, False), "primal_normal_cell_y": (True, False),
    "dual_normal_cell_1": (True, False), "dual_normal_cell_2": (True, False),
    "dual_normal_cell_x": (True, False), "dual_normal_cell_y": (True, False),
    "pos_on_tplane_e_1": (True, False), "pos_on_tplane_e_2": (True, False),
    "pos_on_tplane_e_x": (True, False), "pos_on_tplane_e_y": (True, False),
    # scalar interpolation / gradient weights and vertical offsets
    "e_bln_c_s": (False, False), "c_lin_e": (False, False), "coeff": (False, False), "geofac_n2s": (False, False),
    "geofac_n2s_nbh": (False, False), "geofac_grg_x": (False, False), "geofac_grg_y": (False, False),
    "vcoef": (False, False), "zd_vertoffset": (False, False), "zdiff_gradp": (False, False), "ikoffset": (False, False),
    "c_int": (False, False), "c_intp": (False, False), "c_bln_avg": (False, False),
}


def _check_global_name(name: str | None, kind: str, local_dim: str | None = None) -> None:
    """Global mode: every Edge / sparse argument must be classified, else its pole-seam sign could be silently wrong."""
    if kind == "edge":
        if name not in _GLOBAL_VECTOR_EDGE_FIELDS and name not in _GLOBAL_SCALAR_EDGE_FIELDS:
            raise ValueError(
                f"GT4PY_GLOBAL_PACK_TABLES: edge argument {name!r} is in neither _GLOBAL_VECTOR_EDGE_FIELDS nor "
                "_GLOBAL_SCALAR_EDGE_FIELDS (cartesian_interceptor.py); classify it (halo_exchange.md §8.8)."
            )
        return
    if name not in _GLOBAL_SPARSE_SIGNS:
        raise ValueError(
            f"GT4PY_GLOBAL_PACK_TABLES: sparse argument {name!r} [{local_dim}] is not in _GLOBAL_SPARSE_SIGNS "
            "(cartesian_interceptor.py); classify it (halo_exchange.md §8.8)."
        )
    centre, target = _GLOBAL_SPARSE_SIGNS[name]
    if (centre and not local_dim.startswith("E")) or (target and not local_dim.endswith(("2E", "2EO"))):
        raise ValueError(f"_GLOBAL_SPARSE_SIGNS[{name!r}] = {(centre, target)} does not fit {local_dim}.")


class GlobalPackTables:
    """Pack tables of the global 10-rhombus grid (icon4py_kb/scripts/pack_tables.py --save, halo_exchange.md §8.2).

    gather[x] [I, J, Kolor]: global index or -1 per slot, including halo slots (one global index may fill several slots).
    slots[x] [n_entity, 3]: the owned (I, J, Kolor) slot of every entity (pack/unpack go gather -> compute -> owned).
    sparse[conn] [I, J, Kolor, slot, mult]: flat index into icon4py's [entity, local] coefficients, in map_dict slot order.
    e_sign [I, J, Kolor], tsign[conn] [I, J, Kolor, slot]: pole-seam sign at an edge slot / at each slot's target edge (§8.5).
    """

    def __init__(self, path: str):
        with np.load(path) as d:
            self.gather = {x: d[f"{x}_gather"].astype(np.int64) for x in ("v", "e", "c")}
            owned = {x: d[f"{x}_owned"] for x in ("v", "e", "c")}
            self.sparse = {
                k[len("sparse_"):]: d[k].astype(np.int64) for k in d.files if k.startswith("sparse_")
            }
            self.e_sign = d["e_sign"] if "e_sign" in d.files else None
            self.tsign = {k[len("tsign_"):]: d[k] for k in d.files if k.startswith("tsign_")}
            if os.environ.get("GT4PY_GLOBAL_NO_SEAM_SIGN"):  # A/B switch: pack without pole-seam signs
                self.e_sign, self.tsign = None, {}
        self.slots = {}
        for x, g in self.gather.items():
            ii, jj, kk = np.nonzero(owned[x])
            slots = -np.ones((int(g.max()) + 1, 3), dtype=np.int32)
            slots[g[ii, jj, kk]] = np.stack([ii, jj, kk], axis=1)
            assert (slots >= 0).all(), f"{path}: {x} entity without owned slot"
            self.slots[x] = slots

    @staticmethod
    def pack(values: np.ndarray, gather: np.ndarray, sign: np.ndarray | None = None) -> np.ndarray:
        out = np.zeros((*gather.shape, *values.shape[1:]), dtype=values.dtype, order="F")
        valid = gather >= 0
        out[valid] = values[gather[valid]]
        if sign is not None:
            out *= sign.reshape(sign.shape + (1,) * (values.ndim - 1)).astype(values.dtype)
        return out

    @staticmethod
    def unpack(struct_values: np.ndarray, slots: np.ndarray) -> np.ndarray:
        return struct_values[slots[:, 0], slots[:, 1], slots[:, 2]]

    def pack_sparse(self, local_dim: str, coeff: np.ndarray, name: str | None = None) -> np.ndarray:
        idx = self.sparse[local_dim]
        flat = coeff.reshape(-1, *coeff.shape[2:])
        tail = (None,) * (coeff.ndim - 2)
        _check_global_name(name, "sparse", local_dim)
        out = sum(
            np.where((idx[..., r] >= 0)[(..., *tail)], flat[np.maximum(idx[..., r], 0)], 0)
            for r in range(idx.shape[-1])
        )
        centre, target = _GLOBAL_SPARSE_SIGNS.get(name, (False, False))
        if centre and self.e_sign is not None and local_dim.startswith("E"):
            out = out * self.e_sign[(..., None, *tail)]
        if target and local_dim in self.tsign:
            out = out * self.tsign[local_dim][(..., *tail)]
        return np.asfortranarray(out.astype(coeff.dtype, copy=False))

    def edge_sign_for(self, name: str | None) -> np.ndarray | None:
        _check_global_name(name, "edge")
        return self.e_sign if name in _GLOBAL_VECTOR_EDGE_FIELDS else None

    # ---- array-namespace path (stage 2 of agent_reports/2026-11-10_perf_design.md): numpy or cupy, no host round trip ----
    # Same values as pack/unpack/pack_sparse above (bitwise), but the tables live in the field's namespace (uploaded once per
    # namespace) and the IDim warp padding of _make_structured_field is folded into the gather table (pad rows = -1 -> 0).

    def xp_tables(self, xp, pad_i: bool) -> dict:
        """Tables converted to namespace ``xp`` (numpy or cupy), cached; ``pad_i`` pads IDim of gather / e_sign to 32."""
        key = (xp.__name__, pad_i)
        cache = self.__dict__.setdefault("_xp_cache", {})
        if key not in cache:
            def _pad(a, fill):
                ni = a.shape[0]
                ni32 = ((ni + 31) // 32) * 32 if pad_i else ni
                if ni32 == ni:
                    return a
                out = np.full((ni32, *a.shape[1:]), fill, dtype=a.dtype)
                out[:ni] = a
                return out

            t = {"gather": {}, "valid": {}, "slots": {}}
            for x, g in self.gather.items():
                gp = _pad(g, -1)
                t["valid"][x] = xp.asarray(gp >= 0)
                t["gather"][x] = xp.asarray(np.maximum(gp, 0))
                t["slots"][x] = tuple(xp.asarray(self.slots[x][:, c].astype(np.int64)) for c in range(3))
            t["e_sign"] = None if self.e_sign is None else xp.asarray(_pad(self.e_sign, 1))
            if not pad_i:
                t["sparse"] = {k: xp.asarray(v) for k, v in self.sparse.items()}
                t["e_sign_raw"] = None if self.e_sign is None else xp.asarray(self.e_sign)
                t["tsign"] = {k: xp.asarray(v) for k, v in self.tsign.items()}
            cache[key] = t
        return cache[key]

    def pack_xp(self, xp, values, x: str, sign_name: str | None, pad_i: bool):
        """Dense pack of ``values`` [n_entity, *tail] into the (padded) frame [I, J, Kolor, *tail], in namespace ``xp``."""
        t = self.xp_tables(xp, pad_i)
        tail = (None,) * (values.ndim - 1)
        out = values[t["gather"][x]]
        if x == "e" and self.edge_sign_for(sign_name) is not None:
            out = out * t["e_sign"][(..., *tail)].astype(values.dtype)
        return xp.where(t["valid"][x][(..., *tail)], out, xp.zeros((), dtype=values.dtype)).astype(values.dtype, copy=False)

    def unpack_xp(self, xp, struct_values, x: str):
        """Owned slots of ``struct_values`` [I(+pad), J, Kolor, *tail] as [n_entity, *tail], in namespace ``xp``."""
        si, sj, sk = self.xp_tables(xp, False)["slots"][x]
        return struct_values[si, sj, sk]

    def halo_tables_xp(self, xp, x: str, pad_i: bool) -> dict:
        """Index tables of refresh_halo_xp, cached: halo slots (valid, not owned) with their owner slot and seam sign,
        and dummy slots (gather -1, incl. the IDim pad rows when ``pad_i``)."""
        key = (xp.__name__, x, pad_i)
        cache = self.__dict__.setdefault("_halo_cache", {})
        if key not in cache:
            g = self.gather[x]
            owned = np.zeros(g.shape, dtype=bool)
            sl = self.slots[x]
            owned[sl[:, 0], sl[:, 1], sl[:, 2]] = True
            hi, hj, hk = np.nonzero((g >= 0) & ~owned)
            own = sl[g[hi, hj, hk]]
            ni32 = ((g.shape[0] + 31) // 32) * 32 if pad_i else g.shape[0]
            gp = np.full((ni32, *g.shape[1:]), -1, dtype=g.dtype)
            gp[: g.shape[0]] = g
            di, dj, dk = np.nonzero(gp < 0)
            to = lambda a: xp.asarray(a.astype(np.int64))  # noqa: E731
            cache[key] = {
                "halo": (to(hi), to(hj), to(hk)),
                "owner": (to(own[:, 0]), to(own[:, 1]), to(own[:, 2])),
                "sign": None if (x != "e" or self.e_sign is None) else xp.asarray(self.e_sign[hi, hj, hk]),
                "dummy": (to(di), to(dj), to(dk)),
            }
        return cache[key]

    def refresh_halo_xp(self, xp, struct_values, x: str, sign_name: str | None, pad_i: bool) -> None:
        """In place: halo slots := (seam sign *) owner-slot value, dummy slots := 0 (B′ step 2: output mirrors).

        After this, a frame whose owned slots hold the values of U equals pack_xp(U) bitwise (owned slots carry sign +1),
        so it can serve as the input mirror of U without a fresh gather. cupy frames with at most one trailing dim use one
        fused kernel on precomputed element offsets (_refresh_halo_kernel); otherwise (numpy, 2+ trailing dims) fancy
        indexing. GT4PY_GLOBAL_REFRESH_KERNEL=0 forces the fancy-indexing path (A/B)."""
        if (
            cp is not None
            and xp is cp
            and struct_values.ndim <= 4
            and (struct_values.flags.c_contiguous or struct_values.flags.f_contiguous)
            and os.environ.get("GT4PY_GLOBAL_REFRESH_KERNEL", "1") != "0"
        ):
            return self._refresh_halo_kernel(struct_values, x, sign_name, pad_i)
        t = self.halo_tables_xp(xp, x, pad_i)
        tail = (None,) * (struct_values.ndim - 3)
        vals = struct_values[t["owner"]]
        if t["sign"] is not None and self.edge_sign_for(sign_name) is not None:
            vals = vals * t["sign"][(..., *tail)].astype(struct_values.dtype)
        struct_values[t["halo"]] = vals.astype(struct_values.dtype, copy=False)
        struct_values[t["dummy"]] = 0

    def _refresh_offsets(self, x: str, pad_i: bool, hstrides: tuple[int, int, int]) -> tuple:
        """(dst, src, sign) device arrays for _refresh_halo_kernel, cached per frame strides (in elements).

        dst: horizontal element offset of every halo slot, then every dummy slot; src: owner-slot offset, -1 for dummies;
        sign: e_sign at the halo slot (1.0 for dummies / non-edge entities)."""
        key = (x, pad_i, hstrides)
        cache = self.__dict__.setdefault("_refresh_cache", {})
        if key not in cache:
            t = self.halo_tables_xp(np, x, pad_i)
            off = lambda ijk: sum(a.astype(np.int64) * st for a, st in zip(ijk, hstrides))  # noqa: E731
            dst = np.concatenate([off(t["halo"]), off(t["dummy"])])
            src = np.concatenate([off(t["owner"]), -np.ones(t["dummy"][0].shape[0], dtype=np.int64)])
            sign = np.ones(dst.shape[0], dtype=np.float64)
            if t["sign"] is not None:
                sign[: t["halo"][0].shape[0]] = t["sign"]
            cache[key] = (cp.asarray(dst), cp.asarray(src), cp.asarray(sign))
        return cache[key]

    def _refresh_halo_kernel(self, struct_values, x: str, sign_name: str | None, pad_i: bool) -> None:
        # A raw cupy array is indexed by its C-order linear index (mapped through its strides), so the offsets below are
        # memory offsets only for a C-contiguous array: an F-contiguous frame (the packed layout) goes in as its
        # transpose, which is C-contiguous over the same memory. Offsets are in elements.
        item = struct_values.itemsize
        est = [st // item for st in struct_values.strides]
        dst, src, sign = self._refresh_offsets(x, pad_i, tuple(est[:3]))
        nt, tst = (struct_values.shape[3], est[3]) if struct_values.ndim == 4 else (1, 0)
        use_sign = int(x == "e" and self.e_sign is not None and self.edge_sign_for(sign_name) is not None)
        flat = struct_values if struct_values.flags.c_contiguous else struct_values.T
        if dst.shape[0] * nt:
            _refresh_kernel()(dst, src, sign, np.int64(dst.shape[0]), np.int64(tst), np.int32(use_sign), flat,
                              size=dst.shape[0] * nt)

    def pack_sparse_xp(self, xp, local_dim: str, coeff, name: str | None = None):
        """pack_sparse in namespace ``xp`` (same summation order, so bitwise equal)."""
        t = self.xp_tables(xp, False)
        idx = t["sparse"][local_dim]
        flat = coeff.reshape(-1, *coeff.shape[2:])
        tail = (None,) * (coeff.ndim - 2)
        _check_global_name(name, "sparse", local_dim)
        zero = xp.zeros((), dtype=coeff.dtype)
        out = 0
        for r in range(idx.shape[-1]):
            out = out + xp.where((idx[..., r] >= 0)[(..., *tail)], flat[xp.maximum(idx[..., r], 0)], zero)
        centre, target = _GLOBAL_SPARSE_SIGNS.get(name, (False, False))
        if centre and t["e_sign_raw"] is not None and local_dim.startswith("E"):
            out = out * t["e_sign_raw"][(..., None, *tail)]
        if target and local_dim in t["tsign"]:
            out = out * t["tsign"][local_dim][(..., *tail)]
        return xp.asfortranarray(out.astype(coeff.dtype, copy=False))


_REFRESH_KERNEL = None


def _refresh_kernel():
    """cupy kernel of GlobalPackTables._refresh_halo_kernel: one thread per (refresh slot e, trailing index t).

    Sources are owned slots and never written here, destinations are halo/dummy slots: no read/write race.
    The sign multiply matches pack_xp (value * T(sign), sign = +-1), so the result is bitwise equal to a fresh pack."""
    global _REFRESH_KERNEL
    if _REFRESH_KERNEL is None:
        _REFRESH_KERNEL = cp.ElementwiseKernel(
            "raw int64 dst, raw int64 src, raw float64 sgn, int64 n, int64 tst, int32 use_sign",
            "raw T P",  # out param: raw inputs are const in an ElementwiseKernel
            """
            const long long e = i % n, t = i / n;
            const long long s = src[e];
            T v = T(0);
            if (s >= 0) {
                v = P[s + t * tst];
                if (use_sign) v = v * T(sgn[e]);
            }
            P[dst[e] + t * tst] = v;
            """,
            "structured_refresh_halo",
        )
    return _REFRESH_KERNEL


_CACHED_GLOBAL_TABLES: GlobalPackTables | None = None


def get_global_pack_tables() -> GlobalPackTables | None:
    """Tables from GT4PY_GLOBAL_PACK_TABLES (global grid mode), or None (Raphael's parallelogram mode)."""
    global _CACHED_GLOBAL_TABLES
    path = os.environ.get("GT4PY_GLOBAL_PACK_TABLES")
    if not path:
        return None
    if _CACHED_GLOBAL_TABLES is None:
        _CACHED_GLOBAL_TABLES = GlobalPackTables(path)
    return _CACHED_GLOBAL_TABLES


def _trailing_starts(field) -> dict:
    """Start index of every non-horizontal dim of an unstructured field (dims after the first)."""
    dom = field.domain
    return {d: int(r.start) for d, r in zip(dom.dims[1:], dom.ranges[1:])}


def _split_field_operator_domain(domain, out) -> dict | None:
    """Vertical part of the `domain` of a field operator call (None if it is the whole output).

    The structured path writes the whole structured output frame, so the horizontal ranges of
    `domain` must cover the whole (unstructured) output field; anything else is not supported yet.
    """
    if out is None:
        raise NotImplementedError("structured wrapper: field operator call with `domain` but no `out`")
    out_domain = (out[0] if isinstance(out, tuple) else out).domain
    vertical = {}
    for dim, (start, stop) in _domain_items(domain):
        if dim.kind == gtx.common.DimensionKind.VERTICAL:
            out_rng = out_domain[dim].unit_range
            if (start, stop) != (out_rng.start, out_rng.stop):
                vertical[dim] = (start, stop)
            continue
        out_rng = out_domain[dim].unit_range
        if (start, stop) != (out_rng.start, out_rng.stop):
            raise NotImplementedError(
                f"structured wrapper: field operator `domain` covers only part of {dim.value} "
                f"([{start}, {stop}) of [{out_rng.start}, {out_rng.stop})); use a program with "
                "horizontal_start/end instead"
            )
    return vertical or None


def _domain_items(domain):
    """(dim, (start, stop)) pairs of a `domain=` argument (dict or gt4py Domain)."""
    if isinstance(domain, dict):
        return [(dim, (int(r[0]), int(r[1]))) for dim, r in domain.items()]
    return [(nr.dim, (nr.unit_range.start, nr.unit_range.stop)) for nr in domain]


def _check_zone_thresholds(kwargs: dict, n_entity: dict[str, int]) -> None:
    """The structured passes translate the thresholds in ZONE_THRESHOLDS from their zone where the zone is a fixed
    region ("none" / "owned" / "all", see zone_region_below), not from the integer. Check that the integer passed
    agrees with that meaning (one rank: "none" = 0, "owned" and "all" = every entity), so a multi-rank value or a
    caller that passes something else fails loudly instead of selecting the wrong region."""
    from gt4py.next.iterator.transforms.structured_backend_passes import (
        ZONE_THRESHOLDS,
        is_global_grid,
        zone_region_below,
    )

    for name, (entity, kind, zone) in ZONE_THRESHOLDS.items():
        if name not in kwargs or not isinstance(kwargs[name], (int, np.integer)) or entity not in n_entity:
            continue
        below = zone_region_below(kind, zone, is_global_grid())
        if below is None:
            continue
        expected = 0 if below == "none" else n_entity[entity]
        if int(kwargs[name]) != expected:
            raise ValueError(
                f"Structured zone thresholds: {name} = {int(kwargs[name])} (= {kind}({zone}) of {entity}) but the "
                f"single-rank zone table expects {expected}. Multi-rank values are not covered."
            )


def _global_grid_mapping(tables: GlobalPackTables) -> tuple[IndexMap, StructuredRemapSizes]:
    """IndexMap view of the pack tables: ijk_to_edge / ij_to_vertex = gather, edge_to_ijk / vertex_to_ij = owned slot."""
    ni, nj, _ = tables.gather["e"].shape
    index_map = IndexMap(
        vertex_to_ij=tables.slots["v"][:, :2],
        row_lengths=np.full((ni,), nj, dtype=np.int32),
        row_offsets=(np.arange(ni, dtype=np.int32) * nj).astype(np.int32),
        ij_to_vertex=tables.gather["v"][:, :, 0].astype(np.int32),
        edge_to_ijk=tables.slots["e"],
        ijk_to_edge=tables.gather["e"].astype(np.int32),
    )
    remap_sizes = StructuredRemapSizes(
        nx=ni,
        ny=nj,
        max_i=ni,
        max_j=nj,
        vertex_size=len(tables.slots["v"]),
        edge_size_padded=3 * ni * nj,
        cell_size=len(tables.slots["c"]),
        end_i=ni,
        end_j=nj,
    )
    return index_map, remap_sizes


def get_global_grid_mapping(e2v_override=None):
    """Builds or returns the cached index_map and remap_sizes for the current run."""
    global _CACHED_INDEX_MAP, _CACHED_REMAP_SIZES, _CACHED_EDGE_COUNT

    tables = get_global_pack_tables()
    if tables is not None:
        if e2v_override is not None:
            n_edge = int(np.asarray(e2v_override).shape[0])
            if n_edge != len(tables.slots["e"]):
                raise ValueError(
                    f"GT4PY_GLOBAL_PACK_TABLES has {len(tables.slots['e'])} edges, the grid {n_edge}."
                )
        if _CACHED_INDEX_MAP is None:
            _CACHED_INDEX_MAP, _CACHED_REMAP_SIZES = _global_grid_mapping(tables)
            _CACHED_EDGE_COUNT = len(tables.slots["e"])
        return _CACHED_INDEX_MAP, _CACHED_REMAP_SIZES

    override_edge_count = None
    normalized_e2v_override = None
    if e2v_override is not None:
        normalized_e2v_override = np.asarray(e2v_override, dtype=np.int32)
        if normalized_e2v_override.ndim != 2:
            raise ValueError(f"Expected 2D E2V connectivity, got shape {normalized_e2v_override.shape}")
        if normalized_e2v_override.shape[1] != 2 and normalized_e2v_override.shape[0] == 2:
            normalized_e2v_override = normalized_e2v_override.T
        if normalized_e2v_override.shape[1] != 2:
            raise ValueError(
                f"Expected E2V connectivity with shape (n_edge, 2), got {normalized_e2v_override.shape}"
            )
        override_edge_count = int(normalized_e2v_override.shape[0])
    
    if _CACHED_INDEX_MAP is not None and (
        override_edge_count is None or override_edge_count == _CACHED_EDGE_COUNT
    ):
        return _CACHED_INDEX_MAP, _CACHED_REMAP_SIZES

    # Read the grid file specified in the environment (or default)
    mesh_nc = os.environ.get(
        "GT4PY_TRANSLATOR_MESH",
        "../grid_generator/parallelogram_grid.nc"
    )
    
    # Put your standard reading logic here...
    with xr.open_dataset(mesh_nc) as ds:
        e2v = _read_e2v(ds)
        lonlat = _read_lonlat(ds)
        lateral = int(os.environ.get("GT4PY_TRANSLATOR_LATERAL", "1"))
        remap_sizes = load_structured_remap_sizes_from_netcdf(mesh_nc, lateral=lateral)

    # print(f"lateral={remap_sizes.lateral}, max_i={remap_sizes.max_i}, max_j={remap_sizes.max_j}")        
    index_map = build_index_map_from_lonlat_e2v(lonlat, e2v) # Add your exact sizes here
    
    _CACHED_INDEX_MAP = index_map
    _CACHED_REMAP_SIZES = remap_sizes
    _CACHED_EDGE_COUNT = int(e2v.shape[0])
    
    return _CACHED_INDEX_MAP, _CACHED_REMAP_SIZES

class GenericStructuredWrapper:
    def __init__(
        self,
        operator,
        backend_factory,
        index_map,
        remap_sizes,
        allocator,
        offset_provider,
        symbolic_domain_sizes: dict | None = None,
        static_params: frozenset[str] = frozenset(),
    ):
        self.index_map = index_map
        self._static_params = frozenset(static_params) if _STATIC_VARIANTS_ON else frozenset()
        self.allocator = allocator
        self.operator_name = getattr(operator, "id", None) or getattr(operator, "__name__", "")
        self._timing_calls = 0
        self.debug_enabled = os.environ.get("GT4PY_STRUCTURED_DEBUG", "0") == "1"
        self.remap_sizes = remap_sizes
        self.max_i = int(self.remap_sizes.max_i)
        self.max_j = int(remap_sizes.max_j)
        
        # 1. Dynamically extract connectivities from the offset_provider.
        # Store all raw (unsanitized) connectivity arrays keyed by name.
        self.v2e_conn = offset_provider.get("V2E").asnumpy() if "V2E" in offset_provider else None
        self.e2v_conn = offset_provider.get("E2V").asnumpy() if "E2V" in offset_provider else None
        self.c2v_conn = offset_provider.get("C2V").asnumpy() if "C2V" in offset_provider else None
        self.cell_to_ijk = None
        self.ijk_to_cell = None
        self.global_tables = get_global_pack_tables()
        if self.global_tables is not None:
            self.cell_to_ijk = self.global_tables.slots["c"]
            self.ijk_to_cell = self.global_tables.gather["c"].astype(np.int32)
        elif self.c2v_conn is not None:
            self.cell_to_ijk, self.ijk_to_cell = build_cell_ijk_maps(self.c2v_conn, self.index_map)

        # Raw connectivity arrays for all sparse local-connectivity types in the offset_provider.
        self._raw_conn: dict[str, np.ndarray] = {}
        self._sanitized_conn: dict[str, np.ndarray] = {}
        if offset_provider:
            for key, value in offset_provider.items():
                key_name = getattr(key, "value", str(key))
                if hasattr(value, "asnumpy"):
                    arr = value.asnumpy()
                    if arr.ndim == 2:
                        # The lattice-oriented global grid file already has E2C in map_dict order.
                        if key_name == "E2C" and self.global_tables is None:
                            if self.index_map is not None:
                                edge_to_ijk = getattr(self.index_map, "edge_to_ijk", None)
                                if edge_to_ijk is not None:
                                    normalized = np.array(arr, copy=True)
                                    edge_kolor = np.asarray(edge_to_ijk[:, 2], dtype=np.int32)
                                    n_edge = min(normalized.shape[0], edge_kolor.shape[0])
                                    if n_edge > 0 and normalized.shape[1] >= 2:
                                        swap_mask = (edge_kolor[:n_edge] == 0) | (edge_kolor[:n_edge] == 2)
                                        if np.any(swap_mask):
                                            tmp = np.array(normalized[:n_edge, 0], copy=True)
                                            normalized[:n_edge, 0] = np.where(
                                                swap_mask, normalized[:n_edge, 1], normalized[:n_edge, 0]
                                            )
                                            normalized[:n_edge, 1] = np.where(
                                                swap_mask, tmp, normalized[:n_edge, 1]
                                            )
                                    arr = normalized
                        self._raw_conn[key_name] = arr
                        self._sanitized_conn[key_name] = self._sanitize_sparse_connectivity(arr)

        # Legacy aliases kept for debug methods that still reference them directly.
        self.e2c2e_conn_raw = self._raw_conn.get("E2C2E")
        self.e2c2e_conn = self._sanitized_conn.get("E2C2E")
        self.structured_offset_provider = self._build_structured_offset_provider(offset_provider)

        # Build base symbolic_domain_sizes (without call-time overrides such as horizontal_start).
        base_symbolic_domain_sizes = dict(symbolic_domain_sizes or {})
        # print(f"Initializing {self.operator_name} wrapper with remap_sizes={remap_sizes} and symbolic_domain_sizes={base_symbolic_domain_sizes}")
        base_symbolic_domain_sizes.update({
            "max_i": int(remap_sizes.max_i),
            "max_j": int(remap_sizes.max_j),
            # Always enable mapping-based bounds when index_map is available.
            "use_horizontal_start_mapping": index_map is not None,
        })
        # print(f"Base symbolic_domain_sizes after adding remap_sizes: {base_symbolic_domain_sizes}")
        if self.index_map is not None:
            edge_to_ijk = getattr(self.index_map, "edge_to_ijk", None)
            if edge_to_ijk is not None:
                base_symbolic_domain_sizes["edge_to_ijk"] = [
                    (int(i), int(j), int(k)) for i, j, k in np.asarray(edge_to_ijk)
                ]

            vertex_to_ij = getattr(self.index_map, "vertex_to_ij", None)
            if vertex_to_ij is not None:
                base_symbolic_domain_sizes["vertex_to_ij"] = [
                    (int(i), int(j)) for i, j in np.asarray(vertex_to_ij)
                ]
        # print(f"Base symbolic_domain_sizes after adding index_map: {base_symbolic_domain_sizes}")
        if self.cell_to_ijk is not None:
            base_symbolic_domain_sizes["cell_to_ijk"] = [
                (int(i), int(j), int(k)) for i, j, k in np.asarray(self.cell_to_ijk)
            ]

        # Store for lazy per-horizontal_start compilation.
        self._operator = operator
        self._backend_factory = backend_factory
        # print(f"Initialized {self.operator_name} wrapper with index_map={index_map}, remap_sizes={remap_sizes}, and symbolic_domain_sizes={base_symbolic_domain_sizes}")
        self._symbolic_domain_sizes_base = base_symbolic_domain_sizes
        # print(f"Initialized {self.operator_name} wrapper with remap_sizes={remap_sizes}, symbolic_domain_sizes_base={self._symbolic_domain_sizes_base}")
        # Caches keyed by (horizontal_start, extra_thresholds) tuple.
        self._compiled_cache: dict[tuple, object] = {}
        # Stores the full symbolic_domain_sizes for each cache_key so that the
        # thread-local can be re-set at DaCe JIT-compilation time (which fires
        # on first execution, not at _setup() time).
        self._sds_cache: dict[tuple, dict] = {}
        # Cache for precomputed sparse pack index arrays (built on first use).
        # Key: local_dim_name str; Value: tuple of 6 numpy arrays or None.
        self._sparse_pack_mappings: dict[str, tuple | None] = {}
        # Cache for (shift_i, shift_j) per horizontal_start value. Key: horizontal_start int.
        self._shift_cache: dict[int, tuple[int, int]] = {}
        from gt4py._core import definitions as core_defs
        # icon4py passes a backend: its device sits on __gt_allocator__.__gt_device_type__, not .device_type
        # (without this a GPU backend compiled for CPU and segfaulted on cupy fields).
        _device = getattr(allocator, "device_type", None)
        if _device is None and hasattr(allocator, "__gt_allocator__"):
            _device = allocator.__gt_allocator__.__gt_device_type__
        if _device is None:
            _device = getattr(allocator, "__gt_device_type__", core_defs.DeviceType.CPU)
        self._use_gpu = _device in (
            core_defs.DeviceType.CUDA,
            core_defs.DeviceType.ROCM,
        )

    def _detect_output_entity(self) -> str | None:
        """Return 'Vertex', 'Edge', or 'Cell' based on the program's output field entity."""
        try:
            from gt4py.next.ffront import program_ast as past
            past_node = self._operator.past_stage.past_node
            param_map = {str(p.id): p for p in past_node.params}
            for call in past_node.body:
                out_expr = call.kwargs.get("out")
                if out_expr is None:
                    continue
                elts = out_expr.elts if isinstance(out_expr, past.TupleExpr) else [out_expr]
                for elt in elts:
                    if isinstance(elt, past.Name):
                        name = str(elt.id)
                    elif isinstance(elt, past.Subscript):
                        name = str(elt.value.id)
                    else:
                        continue
                    param = param_map.get(name)
                    if param is None:
                        continue
                    # Eve field 'type' shadows the Python builtin; accessible as type_ or type.
                    ftype = getattr(param, "type_", None) or getattr(param, "type", None)
                    dims = getattr(ftype, "dims", None)
                    if dims:
                        d0 = str(dims[0].value) if hasattr(dims[0], "value") else str(dims[0])
                        if d0 in ("Vertex", "Edge", "Cell"):
                            return d0
        except Exception:
            pass
        return None

    def _compute_horizontal_shift(self, entity: str, horizontal_start: int) -> tuple[int, int]:
        """Compute (shift_i, shift_j) from the output entity's interior bounds."""
        if horizontal_start <= 0 or self.index_map is None:
            return 0, 0
        from gt4py.next.iterator.transforms.cart_unroll import (
            _derive_entity_start_bounds_from_mapping,
        )
        if entity == "Vertex":
            vij = getattr(self.index_map, "vertex_to_ij", None)
            if vij is None:
                return 0, 0
            mapping_rows = tuple(tuple(int(x) for x in r) for r in vij)
            bounds = _derive_entity_start_bounds_from_mapping(
                "Vertex", mapping_rows=mapping_rows,
                horizontal_start=horizontal_start,
                max_i=self.max_i, max_j=self.max_j)
        elif entity == "Edge":
            eijk = getattr(self.index_map, "edge_to_ijk", None)
            if eijk is None:
                return 0, 0
            mapping_rows = tuple(tuple(int(x) for x in r) for r in eijk)
            bounds = _derive_entity_start_bounds_from_mapping(
                "Edge", mapping_rows=mapping_rows,
                horizontal_start=horizontal_start,
                max_i=self.max_i, max_j=self.max_j)
        else:
            return 0, 0
        if not bounds:
            return 0, 0
        base_shift_i = min(b[0] for b in bounds.values())
        base_shift_j = min(b[1] for b in bounds.values())

        # Compute required padding from ALL connectivities in this stencil.
        # For each connectivity present in _sanitized_conn, look up its IDim/JDim shifts
        # in map_dict and find the maximum negative shift in each direction.
        max_neg_di = 0
        max_neg_dj = 0
        if self._sanitized_conn:
            from gt4py.next.iterator.transforms.map_dict import map_dict
            from gt4py.next.iterator import ir as _ir
            for conn_name in self._sanitized_conn:
                for (conn_lit, slot_lit), value in map_dict.items():
                    if not (hasattr(conn_lit, "value") and conn_lit.value == conn_name):
                        continue
                    if not isinstance(value, dict) or "branches" not in value:
                        continue
                    for branch in value["branches"]:
                        if not (isinstance(branch, tuple) and len(branch) == 2):
                            continue
                        _, offsets = branch
                        if offsets is None:
                            continue
                        k = 0
                        while k + 1 < len(offsets):
                            ax = offsets[k]; val = offsets[k + 1]; k += 2
                            if not (hasattr(ax, "value") and hasattr(val, "value")):
                                continue
                            if not isinstance(val.value, int):
                                continue
                            if ax.value == "IDim" and val.value < 0:
                                max_neg_di = max(max_neg_di, -val.value)
                            elif ax.value == "JDim" and val.value < 0:
                                max_neg_dj = max(max_neg_dj, -val.value)

        # Reduce the origin shift so the array retains max_neg_di/dj rows of pre-interior
        # padding, preventing OOB reads on neighbors with negative IDim/JDim offsets.
        shift_i = max(0, base_shift_i - max_neg_di)
        shift_j = max(0, base_shift_j - max_neg_dj)
        # print(f"[structured] {self.operator_name}: base_shift=({base_shift_i},{base_shift_j})"
        #       f" max_neg=({max_neg_di},{max_neg_dj}) shift=({shift_i},{shift_j})"
        #       f" conns={sorted(self._sanitized_conn.keys())}")
        return shift_i, shift_j

    def _get_or_compile(
        self,
        horizontal_start: int,
        extra_thresholds: tuple[tuple[str, int], ...] = (),
        extra_scalars: tuple[tuple[str, bool | int | float], ...] = (),
    ):
        """Return (and cache) a compiled program for the given horizontal_start + thresholds."""
        cache_key = (horizontal_start, extra_thresholds, extra_scalars)
        if cache_key in self._compiled_cache:
            return self._compiled_cache[cache_key]
        sds = dict(self._symbolic_domain_sizes_base)
        # print(f"sds in _get_or_compile for horizontal_start={horizontal_start}, extra_thresholds={extra_thresholds}: {sds}")
        sds["horizontal_start"] = horizontal_start
        sds["horizontal_start_edge"] = horizontal_start
        sds["horizontal_start_cell"] = horizontal_start
        sds["horizontal_start_vertex"] = horizontal_start
        # Exact per-field packed element strides + range-starts captured in __call__ (just before
        # this call), for GT4PY_BAKE_STRIDES. {field: [stride_dim0, ...]} / {field: {dim: start}}.
        sds["baked_strides"] = getattr(self, "_pending_baked_strides", None) or {}
        sds["baked_range_starts"] = getattr(self, "_pending_baked_range_starts", None) or {}

        # Inject per-kolor bounds for each known threshold parameter (edge and cell).
        if extra_thresholds:
            from gt4py.next.iterator.transforms.cart_unroll import (
                _derive_entity_start_bounds_from_mapping,
            )
            edge_to_ijk = getattr(self.index_map, "edge_to_ijk", None) if self.index_map is not None else None
            if edge_to_ijk is not None:
                edge_mapping_rows = tuple(
                    tuple(int(x) for x in row) for row in edge_to_ijk
                )
                for param_name, threshold_value in extra_thresholds:
                    if param_name not in _KNOWN_EDGE_THRESHOLD_PARAMS or threshold_value <= 0:
                        continue
                    bounds = _derive_entity_start_bounds_from_mapping(
                        "Edge",
                        mapping_rows=edge_mapping_rows,
                        horizontal_start=threshold_value,
                        max_i=self.max_i,
                        max_j=self.max_j,
                    )
                    if bounds is None and threshold_value >= len(edge_mapping_rows):
                        # no edge at or after the threshold (e.g. an end = n_edges): empty box,
                        # else the rewriter falls back to the full box and `Edge < end` is false
                        bounds = {k: (0, 0, -1, -1) for k in range(3)}
                    if bounds is not None:
                        for kolor, (ilo, jlo, ihi, jhi) in bounds.items():
                            sds[f"{param_name}_k{kolor}_ilo"] = ilo
                            sds[f"{param_name}_k{kolor}_jlo"] = jlo
                            sds[f"{param_name}_k{kolor}_ihi"] = ihi + 1  # exclusive
                            sds[f"{param_name}_k{kolor}_jhi"] = jhi + 1  # exclusive
                # Detect paired (start_X, end_X) edge threshold params and inject range bounds.
                thresh_dict = dict(extra_thresholds)
                _inject_edge_range_bounds(edge_mapping_rows, thresh_dict, sds, self.max_i, self.max_j)
            if self.cell_to_ijk is not None:
                cell_mapping_rows = tuple(
                    tuple(int(x) for x in row) for row in self.cell_to_ijk
                )
                for param_name, threshold_value in extra_thresholds:
                    if param_name not in _KNOWN_CELL_THRESHOLD_PARAMS or threshold_value <= 0:
                        continue
                    bounds = _derive_entity_start_bounds_from_mapping(
                        "Cell",
                        mapping_rows=cell_mapping_rows,
                        horizontal_start=threshold_value,
                        max_i=self.max_i,
                        max_j=self.max_j,
                    )
                    if bounds is None and threshold_value >= len(cell_mapping_rows):
                        bounds = {k: (0, 0, -1, -1) for k in range(2)}  # empty box, see Edge
                    if bounds is not None:
                        for kolor, (ilo, jlo, ihi, jhi) in bounds.items():
                            sds[f"{param_name}_k{kolor}_ilo"] = ilo
                            sds[f"{param_name}_k{kolor}_jlo"] = jlo
                            sds[f"{param_name}_k{kolor}_ihi"] = ihi + 1  # exclusive
                            sds[f"{param_name}_k{kolor}_jhi"] = jhi + 1  # exclusive


        # Inject scalar boolean params so pre_inline_scalar_params can substitute them as
        # ir.Literal before DCE folds the dead if/else branch (e.g. limited_area=False
        # removes the limited_area=True concat_where branch from the GT4Py IR entirely).
        for name, val in extra_scalars:
            if name in self._static_params:
                sds[f"__static_scalar__{name}"] = val
            else:
                sds[name] = val

        # Origin-shift: move the coordinate origin so the first interior write lands at
        # buffer offset 0 (cache-aligned). Detect the OUTPUT entity first so we compute
        # bounds from the correct mapping (vertex_to_ij for vertex stencils, edge_to_ijk
        # for edge stencils). Same shift_i/j is applied to ALL fields via as_field(origin=).
        if horizontal_start not in self._shift_cache:
            output_entity = self._detect_output_entity()
            if output_entity is not None:
                self._shift_cache[horizontal_start] = self._compute_horizontal_shift(
                    output_entity, horizontal_start)
            else:
                self._shift_cache[horizontal_start] = (0, 0)
        shift_i, shift_j = self._shift_cache[horizontal_start]
        if shift_i > 0 or shift_j > 0:
            sds["horizontal_start_shift_i"] = shift_i
            sds["horizontal_start_shift_j"] = shift_j

        # Build the backend instance. DaCe requires auto_optimize to be passed explicitly
        # (factory.Trait is not accessible via SelfAttribute unless set). GTfn passes
        # symbolic_domain_sizes through the factory hierarchy; DaCe reads it from the
        # thread-local set below.
        try:
            from gt4py.next.program_processors.runners.dace.workflow.backend import (
                DaCeBackendFactory as _DaCeBackendFactory,
            )
            _factory_is_dace = (
                isinstance(self._backend_factory, type)
                and issubclass(self._backend_factory, _DaCeBackendFactory)
            )
        except ImportError:
            _factory_is_dace = False

        _compile_start = time.perf_counter()
        if _factory_is_dace:
            # We need cached=True (outer CachedStep, keyed by SDFG content hash) for C++
            # compilation caching, but otf_workflow__cached_translation=False because the
            # translation cache is keyed by ITIR hash — which does NOT include
            # symbolic_domain_sizes / horizontal_start, causing wrong cached SDFGs to be
            # reused across different horizontal_start values.
            # _compiled_cache provides in-process caching per (horizontal_start, thresholds).
            from gt4py.next.program_processors.runners.dace.workflow.backend import (
                DaCeBackendFactory as _DaCeBackendFactory2,
            )
            from gt4py.next import config as _gt4py_config
            from gt4py.next import common as _common
            structured_backend = _DaCeBackendFactory2(  # type: ignore[return-value]
                gpu=self._use_gpu,
                cached=True,
                auto_optimize=True,
                otf_workflow__cached_translation=False,
                otf_workflow__bare_translation__apply_common_transform=True,
                otf_workflow__bare_translation__async_sdfg_call=False,
                otf_workflow__bare_translation__auto_optimize_args={
                    "unit_strides_kind": _common.DimensionKind.HORIZONTAL
                    if _gt4py_config.UNSTRUCTURED_HORIZONTAL_HAS_UNIT_STRIDE
                    else None,
                },
                otf_workflow__bare_translation__unstructured_horizontal_has_unit_stride=(
                    _gt4py_config.UNSTRUCTURED_HORIZONTAL_HAS_UNIT_STRIDE
                ),
                otf_workflow__bare_translation__use_metrics=True,
                otf_workflow__bare_translation__disable_field_origin_on_program_arguments=False,
                otf_workflow__bare_translation__use_max_domain_range_on_unstructured_shift=None,
                otf_workflow__bare_translation__symbolic_domain_sizes=sds,
            )
        else:
            # merge-test-main: upstream replaced the factory-boy `GTFNBackendFactory` by toolchain builders
            # (#2808). `self._backend_factory` is ignored on the gtfn path; sds travels in the translation step.
            from gt4py.next.program_processors.runners import gtfn as _gtfn_runner

            def _translation(cfg, _sds=sds):
                step = _gtfn_runner.make_gtfn_translation(cfg, symbolic_domain_sizes=_sds)
                return _structured_translation_cache(step, _sds) if _TRANSLATION_CACHE_ON else step

            structured_backend = _gtfn_runner.make_gtfn_toolchain(
                _gtfn_runner.GTFNConfig(gpu=self._use_gpu, cached_translation=False),
                name_postfix="_structured",
                translation=_translation,
            )
        # Store sds so __call__ can re-set the ContextVar at DaCe pool-thread compile time.
        self._sds_cache[cache_key] = sds
        from gt4py.next.program_processors.program_setup_utils import setup_program as _setup
        global _CURRENT_COMPILE_SDS
        _CURRENT_COMPILE_SDS = sds
        # print(f"Current_compile_sds: {_CURRENT_COMPILE_SDS}")
        try:
            compiled = _setup(
                self._operator,
                backend=structured_backend,
                offset_provider=self.structured_offset_provider,
            )
        finally:
            _CURRENT_COMPILE_SDS = None
        # print(f"Current_compile_sds: {_CURRENT_COMPILE_SDS}")
        _compile_end = time.perf_counter()
        _compile_elapsed = _compile_end - _compile_start
        if _TIMING:
            rec = _COMPILE_TIMES.setdefault(self.operator_name, [0, 0.0])
            rec[0] += 1
            rec[1] += _compile_elapsed
        # print(f"[timing] {self.operator_name} compilation: {_compile_elapsed:.8f}s")
        self._compiled_cache[cache_key] = compiled
        return compiled

    def _get_connectivity(self, offset_provider, name: str):
        if not offset_provider:
            return None
        for key, value in offset_provider.items():
            key_name = getattr(key, "value", str(key))
            if key_name == name:
                return value.asnumpy()
        return None

    def _sanitize_sparse_connectivity(
        self,
        conn: np.ndarray | None,
    ) -> np.ndarray | None:
        if conn is None:
            return None
        sanitized = np.array(conn, copy=True)
        invalid_mask = sanitized < 0
        if not invalid_mask.any():
            return sanitized

        row_max = sanitized.max(axis=1, keepdims=True)
        # Keep fully-invalid rows untouched; fill partial invalid entries with a
        # valid placeholder for connectivities that do not encode masking via -1.
        has_valid = row_max >= 0
        fill_values = np.where(has_valid, 0, sanitized)
        # print(f"[structured-debug] fill values: {fill_values}")
        sanitized = np.where(invalid_mask, fill_values, sanitized)
        return sanitized

    def _normalize_e2c_slot_order(self, conn: np.ndarray | None) -> np.ndarray | None:
        if conn is None:
            return None
        if conn.ndim != 2 or conn.shape[1] < 2:
            return conn
        if self.index_map is None or self.cell_to_ijk is None:
            return conn

        remap = _SPARSE_REMAP_TABLE.get("E2C")
        if remap is None:
            return conn

        normalized = np.array(conn, copy=True)
        edge_to_ijk = self.index_map.edge_to_ijk
        n_edge = min(normalized.shape[0], edge_to_ijk.shape[0])

        for edge in range(n_edge):
            ei, ej, ek = (int(v) for v in edge_to_ijk[edge])
            if ei < 0 or ej < 0 or ek < 0:
                continue

            slot_map = remap.get(ek)
            if slot_map is None or 0 not in slot_map or 1 not in slot_map:
                continue

            c0 = int(normalized[edge, 0])
            c1 = int(normalized[edge, 1])
            if c0 < 0 or c1 < 0:
                continue
            if c0 >= self.cell_to_ijk.shape[0] or c1 >= self.cell_to_ijk.shape[0]:
                continue

            ci0, cj0, ck0 = (int(v) for v in self.cell_to_ijk[c0])
            ci1, cj1, ck1 = (int(v) for v in self.cell_to_ijk[c1])
            if min(ci0, cj0, ck0, ci1, cj1, ck1) < 0:
                continue

            rel0 = (ci0 - ei, cj0 - ej, ck0)
            rel1 = (ci1 - ei, cj1 - ej, ck1)
            exp0 = tuple(int(v) for v in slot_map[0])
            exp1 = tuple(int(v) for v in slot_map[1])

            if rel0 == exp1 and rel1 == exp0:
                normalized[edge, 0], normalized[edge, 1] = c1, c0

        return normalized

    def _build_structured_offset_provider(self, offset_provider):
        if not offset_provider:
            return offset_provider

        structured_offset_provider = dict(offset_provider)
        for key, value in offset_provider.items():
            key_name = getattr(key, "value", str(key))
            # Only replace sparse local-connectivity arrays that appear in the remap table,
            # to avoid corrupting point-to-point connectivities (E2V, V2E, E2C, C2E, etc.)
            # which the structured backend does not need replaced.
            if key_name not in _SPARSE_REMAP_TABLE:
                continue
            sanitized = self._sanitized_conn.get(key_name)
            if sanitized is None:
                continue
            structured_offset_provider[key] = gtx.as_connectivity(
                value.domain.dims,
                value.codomain,
                data=sanitized,
                dtype=gtx.int32,
                skip_value=None,
                allocator=self.allocator,
            )
        return structured_offset_provider

    def _reference_tangential_wind(self, vn: np.ndarray, coeff: np.ndarray, e2c2e: np.ndarray) -> np.ndarray:
        vt_ref = np.zeros((vn.shape[0], vn.shape[1]), dtype=vn.dtype)
        for edge in range(e2c2e.shape[0]):
            for local in range(e2c2e.shape[1]):
                neighbor = int(e2c2e[edge, local])
                if neighbor >= 0:
                    vt_ref[edge, :] += vn[neighbor, :] * coeff[edge, local]
        return vt_ref

    def _print_tangential_wind_debug(
        self,
        vn: np.ndarray,
        coeff: np.ndarray,
        vt_out: np.ndarray,
        e2c2e_raw: np.ndarray,
        e2c2e_effective: np.ndarray | None,
    ) -> None:
        compare_sanitized = os.environ.get("GT4PY_STRUCTURED_DEBUG_COMPARE_SANITIZED", "0") == "1"
        vt_ref_raw = self._reference_tangential_wind(vn, coeff, e2c2e_raw)
        vt_ref_eff = (
            self._reference_tangential_wind(vn, coeff, e2c2e_effective)
            if compare_sanitized and e2c2e_effective is not None
            else None
        )

        print(f"[structured-debug] vt_out: {vt_out}")
        print(f"[structured-debug] vt_ref_raw: {vt_ref_raw}")
        if vt_ref_eff is not None:
            print(f"[structured-debug] vt_ref_effective: {vt_ref_eff}")

        abs_diff_raw = np.abs(vt_out - vt_ref_raw)
        max_abs_raw = float(np.nanmax(abs_diff_raw)) if abs_diff_raw.size else 0.0
        mismatched_raw = int(np.count_nonzero((abs_diff_raw > 1e-9) | np.isnan(abs_diff_raw)))

        if vt_ref_eff is not None:
            abs_diff_eff = np.abs(vt_out - vt_ref_eff)
            max_abs_eff = float(np.nanmax(abs_diff_eff)) if abs_diff_eff.size else 0.0
            mismatched_eff = int(np.count_nonzero((abs_diff_eff > 1e-9) | np.isnan(abs_diff_eff)))
        else:
            abs_diff_eff = None
            max_abs_eff = float("nan")
            mismatched_eff = -1

        total = int(abs_diff_raw.size)
        if vt_ref_eff is not None:
            print(
                f"[structured-debug] operator={self.operator_name} "
                f"raw(max_abs={max_abs_raw:.6e}, mismatched={mismatched_raw}/{total}) "
                f"effective(max_abs={max_abs_eff:.6e}, mismatched={mismatched_eff}/{total})"
            )
        else:
            print(
                f"[structured-debug] operator={self.operator_name} "
                f"raw(max_abs={max_abs_raw:.6e}, mismatched={mismatched_raw}/{total})"
            )

        # Raw connectivity is the canonical reference for this debug path; sanitized
        # comparison is optional and only reported when explicitly enabled.
        abs_diff = abs_diff_raw
        vt_ref = vt_ref_raw
        e2c2e = e2c2e_raw
        print("[structured-debug] detail_reference=raw")

        edge_scores = abs_diff.max(axis=1)
        color_mismatch = {0: 0, 1: 0, 2: 0}
        for edge in range(edge_scores.shape[0]):
            if edge_scores[edge] > 1e-9:
                color = int(self.index_map.edge_to_ijk[edge, 2])
                color_mismatch[color] = color_mismatch.get(color, 0) + 1
        # print(
        #     "[structured-debug] mismatch_by_kolor="
        #     f"{color_mismatch}"
        # )

        top_edges = np.argsort(edge_scores)[-5:][::-1]
        for edge in top_edges:
            if edge_scores[edge] <= 1e-9:
                continue
            center_ijk = tuple(int(v) for v in self.index_map.edge_to_ijk[edge])
            neighbors = [int(v) for v in e2c2e[edge]]
            neighbor_ijk = [tuple(int(v) for v in self.index_map.edge_to_ijk[n]) if n >= 0 else (-1, -1, -1) for n in neighbors]
            print(
                f"[structured-debug] edge={int(edge)} center_ijk={center_ijk} "
                f"out_k0={float(vt_out[edge, 0]):+.6e} ref_k0={float(vt_ref[edge, 0]):+.6e} "
                f"coeff={coeff[edge].tolist()} neighbors={neighbors} neighbor_ijk={neighbor_ijk}"
            )

    def _is_unstructured(self, field, axis_name):
        if not getattr(field, "domain", None):
            return False
        return any(d.value == axis_name for d in field.domain.dims)

    def _get_local_dim_name(self, field) -> str | None:
        """Return the local-connectivity dimension name (e.g. 'E2C2E') from a sparse-local field, or None."""
        dims = list(getattr(field.domain, "dims", ()))
        if len(dims) < 2:
            return None
        return getattr(dims[1], "value", None)

    def _is_sparse_local_field(self, field, np_data: np.ndarray) -> bool:
        """Return True if the field is a sparse local-connectivity field whose connectivity is
        known in the map_dict remap table and for which we have the raw connectivity array."""
        if np_data.ndim < 2:
            return False
        local_dim = self._get_local_dim_name(field)
        if local_dim is None:
            return False
        if local_dim not in _SPARSE_REMAP_TABLE:
            return False
        if self.global_tables is not None:
            return local_dim in self.global_tables.sparse
        # Must have a connectivity array available
        return local_dim in self._raw_conn

    def _pack_sparse_local_field(self, field, coeff: np.ndarray, name: str | None = None) -> np.ndarray:
        """Generic packing of a sparse local-connectivity field into a structured
        (ni, nj, n_kolor, n_local, ...) array, derived from the map_dict remap table.

        Works for any connectivity whose name appears as a key in _SPARSE_REMAP_TABLE
        (e.g. E2C2E, E2C2EO, E2C, C2E, V2E, E2C2V, …).
        """
        local_dim = self._get_local_dim_name(field)
        if self.global_tables is not None:
            return self.global_tables.pack_sparse(local_dim, coeff, name)
        conn = self._raw_conn.get(local_dim)
        if conn is None:
            ni, nj, n_kolor = self.index_map.ijk_to_edge.shape
            n_local = coeff.shape[1]
            tail_shape = coeff.shape[2:]
            if np.issubdtype(coeff.dtype, np.integer):
                return np.full((ni, nj, n_kolor, n_local, *tail_shape), -1, dtype=coeff.dtype)
            return np.zeros((ni, nj, n_kolor, n_local, *tail_shape), dtype=coeff.dtype)

        # Use precomputed index arrays if available — avoids Python loops on every call.
        # Build once on first use (slow), then all subsequent calls are pure numpy.
        if local_dim not in self._sparse_pack_mappings:
            self._sparse_pack_mappings[local_dim] = precompute_sparse_pack_mapping(
                conn=conn,
                index_map=self.index_map,
                local_dim_name=local_dim,
                cell_to_ijk=self.cell_to_ijk,
            )

        mapping = self._sparse_pack_mappings.get(local_dim)
        ni, nj, n_kolor = self.index_map.ijk_to_edge.shape
        n_local = coeff.shape[1]
        tail_shape = coeff.shape[2:]
        out_shape = (ni, nj, n_kolor, n_local, *tail_shape)
        if mapping is not None and tail_shape == ():
            # Fast path: pure numpy indexing using precomputed index arrays.
            packed = apply_sparse_pack_mapping(coeff, mapping, out_shape)
        else:
            # Slow fallback for unusual shapes or first-call precompute failure
            packed = pack_sparse_local_field_to_structured(
                coeff=coeff,
                connectivity=conn,
                index_map=self.index_map,
                local_dim_name=local_dim,
                cell_to_ijk=self.cell_to_ijk,
            )

        # Default OFF: zeroing clipped sparse coefficients was causing false mismatches
        # for divergence-damping stencils near edge-shape boundaries.
        if local_dim in {"E2C2E", "E2C2EO"} and os.environ.get("GT4PY_TRANSLATOR_ZERO_CLIPPED_SPARSE", "0") == "1":
            # Keep sparse coefficients zero on clipped edge-shape center lines.
            ni, nj, nk = packed.shape[:3]
            i_idx = np.arange(ni, dtype=np.int32)[:, None, None]
            j_idx = np.arange(nj, dtype=np.int32)[None, :, None]
            k_idx = np.arange(nk, dtype=np.int32)[None, None, :]
            invalid_center = np.zeros((ni, nj, nk), dtype=bool)
            invalid_center |= np.isin(k_idx, (1, 2)) & (i_idx >= (self.remap_sizes.end_i - 1))
            invalid_center |= np.isin(k_idx, (0, 2)) & (j_idx >= (self.remap_sizes.end_j - 1))
            packed[invalid_center, ...] = 0

        return packed

    @staticmethod
    def _packed_range_starts(packed) -> dict[str, int]:
        """Range-start (origin) per dim name of a packed field, for GT4PY_BAKE_STRIDES.

        Identical to what DaCe binds at call time (``get_field_domain_symbols``: range_0 = r.start),
        so baking these constants reproduces the exact runtime value. Origin-shift fields have
        negative starts (range_0 = -pad); plain fields are 0. Empty for arrays without a domain.
        """
        domain = getattr(packed, "domain", None)
        dims = getattr(domain, "dims", None)
        ranges = getattr(domain, "ranges", None)
        if dims is None or ranges is None:
            return {}
        out: dict[str, int] = {}
        for dim, r in zip(dims, ranges):
            name = getattr(dim, "value", None)
            start = getattr(r, "start", None)
            if name is not None and start is not None:
                out[name] = int(start)
        return out

    @staticmethod
    def _packed_element_strides(packed) -> list[int] | None:
        """Element strides (per dim) of a packed structured field, for GT4PY_BAKE_STRIDES.

        Uses the array's real byte strides // itemsize (matches what DaCe binds the stride symbols
        to at call time, see get_array_stride_symbols). Falls back to Fortran-order cumulative
        products of the shape (all pack_* functions allocate order='F'). Returns None if neither is
        available, in which case that field's strides are simply left as runtime symbols.
        """
        nd = getattr(packed, "ndarray", None)
        if nd is None:
            nd = packed
        strides = getattr(nd, "strides", None)
        itemsize = getattr(nd, "itemsize", None)
        if strides is not None and itemsize:
            return [int(s) // int(itemsize) for s in strides]
        shape = getattr(packed, "shape", None)
        if shape is not None:
            out: list[int] = []
            acc = 1
            for d in shape:
                out.append(acc)
                acc *= int(d)
            return out
        return None

    def _make_structured_field(self, dims, struct_np, trailing_dims, shift_i, shift_j, trailing_starts=None):
        """Build the structured GT4Py field, optionally re-laying-out the vertical K axis.

        Default: pass the (F-order, K-outermost) packed array straight to ``as_field``.

        Opt-in ``DACE_K_INNER_LAYOUT=1``: re-pack as an on-device (cupy) strided view with
        K stride = ni (next to IDim), IDim still unit-stride — makes a per-thread K-loop
        (``DACE_KTILE``) cache-local instead of striding ni*nj*nkolor per level.

        Opt-in ``DACE_K_WARP=1``: re-pack C-order (K stride 1, fully innermost) so that with
        warp=K (``DACE_K_WARP`` also flips the iteration order in translation.py) the 32
        K-levels of one (i,j,kolor) form a warp — K-dependent field loads coalesce and the
        K-invariant geometry/coefficients become uniform/broadcast loads (read once per warp
        instead of once per K).

        ``DACE_WARP_ALIGN`` (DEFAULT ON; opt out with ``DACE_WARP_ALIGN=0``): pad the IDim axis
        (axis 0) of every cell/edge/vertex field to a multiple of 32 so every JDim/K/Kolor stride
        is a multiple of the warp width (32 doubles = 256 B). Without it the packed ni (e.g.
        516 or 528 = 16.5*32) is only cache-line (16) aligned, so warp bases land mid 256-B sector
        → strided/uncoalesced loads (ncu: ~8-11% excessive sectors — the dominant LG-Throttle
        feeder). Measured: at grid sizes where ni is NOT already a 32-multiple (e.g. 516, the
        production benchmark grid) this recovers ~4% on a memory-bound edge stencil; at sizes where
        ni is already a 32-multiple (e.g. 512) the pad is a no-op (zero overhead). The pad adds
        never-read trailing columns; baking captures the padded stride; unpack uses the index map
        (original ni) so the pad is transparent. Applies to the 3D geometry fields too (the CopyND
        scalar gathers) and composes with the K layouts above. (Slightly negative for the
        register-heavy gather kernel rbf_nabla4 per Opt 19 — opt out there if needed.)

        Both K-layout options apply only to 4D fields whose single trailing dim is the vertical K.
        ``as_field`` preserves the strides of a cupy *device* array (a host numpy view would
        be C-contiguated), and the stride-baking captures the real ``.strides``. Default off
        → byte-for-byte unchanged for the suite/driver and for parallel-K.
        """
        if (
            os.environ.get("DACE_WARP_ALIGN", "1") != "0"
            and getattr(struct_np, "ndim", 0) in (3, 4)
            and isinstance(struct_np, np.ndarray)  # the xp pack path (cupy) arrives already padded
        ):
            _a = np.asarray(struct_np)
            _ni = _a.shape[0]
            _ni32 = ((_ni + 31) // 32) * 32
            if _ni32 > _ni:
                _padded = np.zeros((_ni32, *_a.shape[1:]), dtype=_a.dtype, order="F")
                _padded[:_ni] = _a
                struct_np = _padded
        data, allocator = struct_np, self.allocator
        _kwarp = os.environ.get("DACE_K_WARP", "0")
        _kinner = os.environ.get("DACE_K_INNER_LAYOUT", "0") == "1"
        if (
            cp is not None
            and (_kwarp != "0" or _kinner)
            and getattr(struct_np, "ndim", 0) == 4
            and len(trailing_dims) == 1
        ):
            from gt4py.next import common as _common

            if getattr(trailing_dims[0], "kind", None) == _common.DimensionKind.VERTICAL:
                if _kwarp == "2":
                    # K innermost (stride 1) + IDim second-innermost (stride K): matches the
                    # warp=K block (threadIdx.x=K, threadIdx.y=IDim) so the 32K×8IDim block is a
                    # contiguous ~B*K tile → spatial locality for the horizontal neighbour gather.
                    # Kolor (size 1-3) moves outermost where its tiny extent costs nothing.
                    # Physical (nkolor, nj, ni, K) C-contig, presented as logical (ni,nj,nkolor,K):
                    # strides K=1, IDim=K, JDim=ni*K, Kolor=nj*ni*K.
                    phys = cp.ascontiguousarray(
                        cp.asarray(np.asarray(struct_np)).transpose(2, 1, 0, 3)
                    )
                    data, allocator = phys.transpose(2, 1, 0, 3), cp
                elif _kwarp == "1":
                    # Pure C-order (K innermost, stride 1; Kolor second) → warp=K coalesces the
                    # K-field loads and broadcasts the K-invariant geometry across the 32 lanes.
                    data = cp.ascontiguousarray(cp.asarray(np.asarray(struct_np)))
                    allocator = cp
                else:
                    # Physical (ni, K, nj, nkolor) F-contig on device, presented as the logical
                    # (ni, nj, nkolor, K) strided view → strides IDim=1, JDim=ni*K, Kolor=ni*K*nj, K=ni.
                    phys = cp.asarray(
                        np.ascontiguousarray(np.asarray(struct_np).transpose(0, 3, 1, 2)),
                        order="F",
                    )
                    data, allocator = phys.transpose(0, 2, 3, 1), cp
        origin = {IDim: shift_i, JDim: shift_j} if shift_i > 0 else {}
        # Keep the original start of trailing dims (e.g. an output allocated only on K = [nlev-1, nlev)):
        # as_field(origin={K: -s}) gives the range [s, s + size). Without it the kernel writes K = nlev-1
        # into a 1-level buffer starting at 0 (out of bounds).
        for dim, start in (trailing_starts or {}).items():
            if start:
                origin[dim] = -start
        if origin:
            return gtx.as_field(dims, data, origin=origin, allocator=allocator)
        return gtx.as_field(dims, data, allocator=allocator)

    def _pack_argument(self, field, shift_i: int = 0, shift_j: int = 0, name: str | None = None):
        if not getattr(field, "domain", None):
            return field

        if self.global_tables is not None and _use_xp_pack(field):
            return self._pack_argument_xp(field, shift_i, shift_j, name)

        np_data = field.asnumpy()

        if self._is_sparse_local_field(field, np_data):
            local_dim = field.domain.dims[1]
            struct_np = self._pack_sparse_local_field(field, np_data, name)
            trailing_dims = list(field.domain.dims[2:]) if np_data.ndim > 2 else []
            # Origin approach: full array + coordinate-origin shift (no slicing).
            # The DaCe kernel accesses ptr[i + shift_i] which equals the original position.
            if shift_i > 0:
                return gtx.as_field(
                    [IDim, JDim, Kolor, local_dim, *trailing_dims], struct_np,
                    origin={IDim: shift_i, JDim: shift_j}, allocator=self.allocator)
            return gtx.as_field(
                [IDim, JDim, Kolor, local_dim, *trailing_dims],
                struct_np,
                allocator=self.allocator,
            )

        if self.global_tables is not None:
            for entity, x in (("Vertex", "v"), ("Edge", "e"), ("Cell", "c")):
                if self._is_unstructured(field, entity):
                    trailing_dims = list(field.domain.dims[1:]) if np_data.ndim > 1 else []
                    sign = self.global_tables.edge_sign_for(name) if x == "e" else None
                    struct_np = GlobalPackTables.pack(np_data, self.global_tables.gather[x], sign)
                    return self._make_structured_field(
                        [IDim, JDim, Kolor, *trailing_dims], struct_np, trailing_dims, shift_i, shift_j,
                        trailing_starts=_trailing_starts(field),
                    )
            return field

        if self._is_unstructured(field, "Vertex"):
            trailing_dims = list(field.domain.dims[1:]) if np_data.ndim > 1 else []
            # Full pack + origin: vertex accesses at ptr[i_logical + shift_i] = ptr[i_original]. ✓
            # V2E/E2C2V neighbor reads also stay in bounds because the shift cancels.
            struct_np = pack_vertex_field_to_structured(np_data, self.index_map)
            return self._make_structured_field(
                [IDim, JDim, Kolor, *trailing_dims], struct_np, trailing_dims, shift_i, shift_j,
                trailing_starts=_trailing_starts(field),
            )

        elif self._is_unstructured(field, "Edge"):
            trailing_dims = list(field.domain.dims[1:]) if np_data.ndim > 1 else []
            # Full pack + origin: edge accesses at ptr[i_logical + shift_i] = ptr[i_original]. ✓
            struct_np = pack_edge_field(np_data, self.index_map)
            return self._make_structured_field(
                [IDim, JDim, Kolor, *trailing_dims], struct_np, trailing_dims, shift_i, shift_j,
                trailing_starts=_trailing_starts(field),
            )

        elif self._is_unstructured(field, "Cell"):
            if self.cell_to_ijk is None or self.ijk_to_cell is None:
                return field
            struct_np = pack_cell_field_to_structured(np_data, self.cell_to_ijk, self.ijk_to_cell)
            trailing_dims = list(field.domain.dims[1:]) if np_data.ndim > 1 else []
            return self._make_structured_field(
                [IDim, JDim, Kolor, *trailing_dims], struct_np, trailing_dims, shift_i, shift_j,
                trailing_starts=_trailing_starts(field),
            )

        return field

    def _output_names(self) -> frozenset | None:
        """Program parameters written by any call of the PAST body (``out=``), or None if not determinable."""
        if "_out_names" not in self.__dict__:
            names = None
            try:
                from gt4py.next.ffront import program_ast as past

                found: set[str] = set()

                def _collect(e) -> bool:
                    if isinstance(e, past.TupleExpr):
                        return all(_collect(x) for x in e.elts)
                    if isinstance(e, past.Name):
                        found.add(str(e.id))
                        return True
                    if isinstance(e, past.Subscript) and isinstance(e.value, past.Name):
                        found.add(str(e.value.id))
                        return True
                    return False

                body = self._operator.past_stage.past_node.body
                ok = True
                for call in body:
                    out_expr = call.kwargs.get("out")
                    if out_expr is None or not _collect(out_expr):
                        ok = False
                if ok and found:
                    names = frozenset(found)
            except Exception:
                names = None
            self._out_names = names
            if names is None and self.global_tables is not None:
                print(f"[mirror cache] {getattr(self, 'operator_name', '?')}: outputs not determinable from the PAST, "
                      "no mirrors for this program (all arguments packed and unpacked)", flush=True)
        return self._out_names

    def _pack_cached(self, field, shift_i: int, shift_j: int, name: str, is_output: bool):
        """_pack_argument with the B′ mirror cache for inputs (global mode, cupy fields, cache enabled)."""
        if (
            is_output
            or not _MIRROR_STATE["enabled"]
            or self.global_tables is None
            or not getattr(field, "domain", None)
            or not _use_xp_pack(field)
        ):
            return self._pack_argument(field, shift_i, shift_j, name)
        x, sparse = self._xp_entity(field)
        if x is None and not sparse:
            return field
        arr = field.ndarray
        key = self._mirror_key(field, x, sparse, name, shift_i, shift_j)
        hit = _MIRRORS.get(key)
        if hit is not None:
            _MIRROR_STATS["hit"] += 1
            if _MIRROR_STATE["check"]:
                fresh = self._pack_argument(field, shift_i, shift_j, name)
                if not (fresh.ndarray.shape == hit[0].ndarray.shape
                        and bool(cp.array_equal(fresh.ndarray, hit[0].ndarray, equal_nan=True))):
                    _MIRROR_STATS["check_fail"] += 1
                    print(f"[MIRROR CHECK FAIL] {self.operator_name}.{name}: cached mirror differs from a fresh pack "
                          "(source written outside the structured programs)", flush=True)
                    _MIRRORS[key] = (fresh, field, hit[2])
                    return fresh
            return hit[0]
        _MIRROR_STATS["miss"] += 1
        packed = self._pack_argument(field, shift_i, shift_j, name)
        if len(_MIRRORS) >= _MIRROR_STATE["max"]:
            del _MIRRORS[next(iter(_MIRRORS))]
            _MIRROR_STATS["evict"] += 1
        _MIRRORS[key] = (packed, field, _byte_range(arr))
        return packed

    def _mirror_key(self, field, x, sparse: bool, name: str | None, shift_i: int, shift_j: int) -> tuple:
        arr = field.ndarray
        if sparse:
            sign_class = ("sparse", _GLOBAL_SPARSE_SIGNS.get(name))
        elif x == "e":
            sign_class = ("e", self.global_tables.edge_sign_for(name) is not None)
        else:
            sign_class = (x,)
        dom = tuple((str(d.value), int(r.start), int(r.stop)) for d, r in zip(field.domain.dims, field.domain.ranges))
        return (int(arr.data.ptr), arr.shape, arr.strides, arr.dtype.str, dom, sign_class, shift_i, shift_j)

    def _keep_output_mirrors(self, cands: list, shift_i: int, shift_j: int) -> None:
        """B′ step 2: after unpack, turn each output's structured frame into the mirror of its (now current) source U.

        Skipped for outputs whose U overlaps another output of the same call (the later unpack may overwrite part of U)
        and for env opt-out GT4PY_GLOBAL_OUT_MIRRORS=0."""
        if os.environ.get("GT4PY_GLOBAL_OUT_MIRRORS", "1") == "0":
            return
        ranges = [_byte_range(f.ndarray) for f, _, _ in cands]
        for n, (field, packed, name) in enumerate(cands):
            lo, hi = ranges[n]
            if any(a < hi and lo < b for m, (a, b) in enumerate(ranges) if m != n):
                continue
            x, sparse = self._xp_entity(field)
            dims = list(field.domain.dims)
            local = getattr(dims[1], "value", None) if len(dims) >= 2 else None
            if sparse or x is None or (x == "v" and local in _SPARSE_REMAP_TABLE):
                continue
            pad_i = os.environ.get("DACE_WARP_ALIGN", "1") != "0" and len(dims) <= 2
            self.global_tables.refresh_halo_xp(cp, packed.ndarray, x, name, pad_i)
            if len(_MIRRORS) >= _MIRROR_STATE["max"]:
                del _MIRRORS[next(iter(_MIRRORS))]
                _MIRROR_STATS["evict"] += 1
            _MIRRORS[self._mirror_key(field, x, False, name, shift_i, shift_j)] = (packed, field, (lo, hi))
            _MIRROR_STATS["out_kept"] += 1

    def _xp_entity(self, field) -> tuple[str | None, bool]:
        """(entity letter v/e/c or None, is_sparse_packed) of a field in global mode, from its dims only (no data access).

        Mirrors the decisions of the host path: sparse-local fields with global tables are packed by pack_sparse; vertex
        fields with a remap-table local dim are read-only coefficients (not unpacked)."""
        dims = list(field.domain.dims)
        local = getattr(dims[1], "value", None) if len(dims) >= 2 else None
        if local is not None and local in _SPARSE_REMAP_TABLE and local in self.global_tables.sparse:
            return None, True
        for entity, x in (("Vertex", "v"), ("Edge", "e"), ("Cell", "c")):
            if any(d.value == entity for d in dims):
                return x, False
        return None, False

    def _pack_argument_xp(self, field, shift_i: int, shift_j: int, name: str | None):
        """Global-mode pack in the field's own namespace (cupy on GPU: no host copy), values identical to the host path."""
        data = field.ndarray
        xp = cp if (cp is not None and isinstance(data, cp.ndarray)) else np
        x, sparse = self._xp_entity(field)
        dims = list(field.domain.dims)
        if sparse:
            struct = self.global_tables.pack_sparse_xp(xp, dims[1].value, data, name)
            if shift_i > 0:
                return gtx.as_field([IDim, JDim, Kolor, *dims[1:]], struct,
                                    origin={IDim: shift_i, JDim: shift_j}, allocator=self.allocator)
            return gtx.as_field([IDim, JDim, Kolor, *dims[1:]], struct, allocator=self.allocator)
        if x is None:
            return field
        trailing_dims = dims[1:]
        pad_i = os.environ.get("DACE_WARP_ALIGN", "1") != "0" and len(trailing_dims) <= 1
        struct = self.global_tables.pack_xp(xp, data, x, name, pad_i)
        return self._make_structured_field(
            [IDim, JDim, Kolor, *trailing_dims], struct, trailing_dims, shift_i, shift_j,
            trailing_starts=_trailing_starts(field),
        )

    def _unpack_to_buffer_xp(self, structured_field, original_unstructured_field):
        x, sparse = self._xp_entity(original_unstructured_field)
        if sparse or x is None:
            return
        dims = list(original_unstructured_field.domain.dims)
        local = getattr(dims[1], "value", None) if len(dims) >= 2 else None
        if x == "v" and local in _SPARSE_REMAP_TABLE:
            return
        struct = structured_field.ndarray
        xp = cp if (cp is not None and isinstance(struct, cp.ndarray)) else np
        orig = original_unstructured_field.ndarray
        orig[...] = self.global_tables.unpack_xp(xp, struct, x)

    def _unpack_to_buffer(self, structured_field, original_unstructured_field):
        # print(f"unpacking field:", structured_field, "to", original_unstructured_field)
        if not getattr(original_unstructured_field, "domain", None):
            return
        if self.global_tables is not None and _use_xp_pack(original_unstructured_field):
            return self._unpack_to_buffer_xp(structured_field, original_unstructured_field)

        struct_np = structured_field.asnumpy()
        orig_array = original_unstructured_field.ndarray
        orig_np = original_unstructured_field.asnumpy()

        # Sparse local-connectivity inputs (e.g. [Edge, E2C2E]) are read-only coefficients
        # and must not be overwritten during unpack. Doing so mutates benchmark inputs.
        if self._is_sparse_local_field(original_unstructured_field, orig_np):
            return

        # Vertex-local sparse coefficient inputs (e.g. [Vertex, V2E]) are read-only.
        # Do not skip regular vertex outputs like [Vertex, K].
        local_dim_name = self._get_local_dim_name(original_unstructured_field)
        if (
            self._is_unstructured(original_unstructured_field, "Vertex")
            and orig_np.ndim > 1
            and local_dim_name in _SPARSE_REMAP_TABLE
        ):
            return

        if os.environ.get("DACE_WARP_ALIGN", "1") != "0" and getattr(struct_np, "ndim", 0) >= 3:
            # struct_np was IDim-padded to a multiple of 32 (DACE_WARP_ALIGN); the unpack index
            # maps use the original (unpadded) ni, so trim the trailing pad rows on axis 0.
            if self._is_unstructured(original_unstructured_field, "Edge"):
                struct_np = struct_np[: self.index_map.ijk_to_edge.shape[0]]
            elif self._is_unstructured(original_unstructured_field, "Vertex"):
                struct_np = struct_np[: self.index_map.ij_to_vertex.shape[0]]
            elif (
                self._is_unstructured(original_unstructured_field, "Cell")
                and getattr(self, "ijk_to_cell", None) is not None
            ):
                struct_np = struct_np[: self.ijk_to_cell.shape[0]]

        if self.global_tables is not None:
            # Halo slots hold copies of other entities: read back from the owned slot only.
            for entity, x in (("Vertex", "v"), ("Edge", "e"), ("Cell", "c")):
                if self._is_unstructured(original_unstructured_field, entity):
                    unstruct_np = GlobalPackTables.unpack(struct_np, self.global_tables.slots[x])
                    break
            else:
                return
        elif self._is_unstructured(original_unstructured_field, "Vertex"):
            # Origin approach: struct_np is the full vertex array at original positions.
            # vertex_to_ij maps flat vertex index → (i_original, j_original).
            unstruct_np = unpack_vertex_field_to_unstructured(struct_np, self.index_map)
        elif self._is_unstructured(original_unstructured_field, "Edge"):
            # Origin approach: struct_np is the full edge array at original positions.
            unstruct_np = unpack_edge_field(struct_np, self.index_map, orig_np.shape[0])
        elif self._is_unstructured(original_unstructured_field, "Cell"):
            if self.cell_to_ijk is None:
                return
            unstruct_np = unpack_cell_field_from_structured(struct_np, self.cell_to_ijk, orig_np.shape[0])
        else:
            return 

        if cp is not None and getattr(original_unstructured_field, "array_ns", None) == cp:
            cp.copyto(orig_array, cp.asarray(unstruct_np))
        else:
            np.copyto(orig_array, unstruct_np)
    
    def __call__(self, *args, **kwargs):
        _call_start = time.perf_counter()
        # Map positional args to kwargs using the program's declared param order.
        # This handles callers (like diffusion init_run) that pass some args positionally.
        if args:
            try:
                program_params = self._operator.past_stage.past_node.params
                param_names = [str(p.id) for p in program_params]
                for i, arg in enumerate(args):
                    if i < len(param_names) and param_names[i] not in kwargs:
                        kwargs[param_names[i]] = arg
            except AttributeError:
                pass

        # Field operator called as a program with `domain=` (gt4py/icon4py main): the horizontal part
        # must cover the whole output (the structured output frame is written in full); the
        # vertical part is kept and applied to the structured output by FieldOperator.__call__.
        _fo_vertical_domain = None
        if "domain" in kwargs and not hasattr(self._operator, "past_stage"):
            _fo_vertical_domain = _split_field_operator_domain(kwargs.pop("domain"), kwargs.get("out"))

        # Determine horizontal_start and thresholds BEFORE packing so shift is known.
        hs_raw = (
            kwargs.get("horizontal_start_edge")
            or kwargs.get("horizontal_start_e")
            or kwargs.get("horizontal_start")
            or 0
        )
        horizontal_start = int(hs_raw) if hs_raw is not None else 0

        _n_entity = {}
        if self.index_map is not None and getattr(self.index_map, "edge_to_ijk", None) is not None:
            _n_entity["Edge"] = len(self.index_map.edge_to_ijk)
        if self.cell_to_ijk is not None:
            _n_entity["Cell"] = len(self.cell_to_ijk)
        _check_zone_thresholds(kwargs, _n_entity)

        _all_threshold_params = _KNOWN_EDGE_THRESHOLD_PARAMS | _KNOWN_CELL_THRESHOLD_PARAMS
        extra_thresholds = tuple(sorted(
            (name, int(val))
            for name, val in kwargs.items()
            if name in _all_threshold_params
            and isinstance(val, (int, np.integer))
            # >= 0: a start of 0 is still needed to pair it with its end (range bounds below);
            # the single-threshold injection skips it (`Entity >= 0` is the full box anyway)
            and int(val) >= 0
        ))
        extra_scalars = tuple(sorted(
            (name, bool(val))
            for name, val in kwargs.items()
            if name in _KNOWN_BOOL_SCALAR_PARAMS
            and name not in self._static_params
            and isinstance(val, (bool, np.bool_))
        )) + tuple(sorted(
            (name, sval)
            for name, val in kwargs.items()
            if name in self._static_params and (sval := _static_scalar_value(val)) is not None
        ))

        # Compute origin shift before packing. Must match what _get_or_compile stores
        # in sds["horizontal_start_shift_i/j"] for IR domain consistency.
        if horizontal_start > 0 and horizontal_start not in self._shift_cache:
            _output_entity = self._detect_output_entity()
            if _output_entity is not None:
                self._shift_cache[horizontal_start] = self._compute_horizontal_shift(
                    _output_entity, horizontal_start)
            else:
                self._shift_cache[horizontal_start] = (0, 0)
        _pack_shift_i, _pack_shift_j = self._shift_cache.get(horizontal_start, (0, 0))

        structured_kwargs = {}
        packed_fields: list[tuple[object, object]] = []
        packed_names: list[str] = []
        _outs = self._output_names()
        _mirrors_on = _MIRROR_STATE["enabled"] and _outs is not None

        _pack_start = time.perf_counter()
        for arg_name, arg_val in kwargs.items():
            if arg_name == "offset_provider":
                continue
            _t_arg = time.perf_counter()
            if isinstance(arg_val, tuple):
                packed_tuple = tuple(
                    self._pack_cached(f, _pack_shift_i, _pack_shift_j, arg_name, not _mirrors_on or arg_name in _outs)
                    for f in arg_val)
                structured_kwargs[arg_name] = packed_tuple
                for original_field, packed_field in zip(arg_val, packed_tuple, strict=False):
                    if getattr(original_field, "domain", None) is not None:
                        packed_fields.append((original_field, packed_field))
                        packed_names.append(arg_name)
            else:
                # print(f"Packing argument '{arg_name}' for operator '{self.operator_name}'")
                packed_arg = self._pack_cached(
                    arg_val, _pack_shift_i, _pack_shift_j, arg_name, not _mirrors_on or arg_name in _outs)
                structured_kwargs[arg_name] = packed_arg
                if getattr(arg_val, "domain", None) is not None:
                    packed_fields.append((arg_val, packed_arg))
                    packed_names.append(arg_name)
            if _TIMING and self._timing_calls > 0:
                _first = arg_val[0] if isinstance(arg_val, tuple) and arg_val else arg_val
                _add_arg_time(self.operator_name, arg_name, "pack", _first, time.perf_counter() - _t_arg)
        if _TIMING and self._use_gpu:
            import cupy as _cp

            _cp.cuda.runtime.deviceSynchronize()
        _pack_end = time.perf_counter()
        _pack_elapsed = _pack_end - _pack_start

        # Capture the EXACT element strides of every packed field so the DaCe translation can bake
        # them as compile-time constants (GT4PY_BAKE_STRIDES). The packed arrays already reflect the
        # origin-shift / cache-line padding (pack_vertex_field_padded, pack_edge_field_compact: IDim
        # padded to a multiple of _STRIDE_PAD), so deriving strides from ij_to_vertex.shape is wrong;
        # the actual array strides are the only correct source. Keyed by field name to match the
        # SDFG array names; the translation matches symbols by position. Set before _get_or_compile
        # (which compiles on cache-miss using these values via sds["baked_strides"]).
        baked_strides: dict[str, list[int]] = {}
        baked_range_starts: dict[str, dict[str, int]] = {}
        for _arg_name, _packed in structured_kwargs.items():
            if _arg_name == "offset_provider" or isinstance(_packed, tuple):
                continue
            _es = self._packed_element_strides(_packed)
            if _es is not None:
                baked_strides[_arg_name] = _es
            _rs = self._packed_range_starts(_packed)
            if _rs:
                baked_range_starts[_arg_name] = _rs
        self._pending_baked_strides = baked_strides
        self._pending_baked_range_starts = baked_range_starts

        _lookup_start = time.perf_counter()
        compiled = self._get_or_compile(horizontal_start, extra_thresholds, extra_scalars)
        _lookup_elapsed = time.perf_counter() - _lookup_start

        _exec_start = time.perf_counter()

        # Re-set the ContextVar so DaCe pool-thread compilation sees the correct
        # symbolic_domain_sizes. ContextVar is inherited by ThreadPoolExecutor threads
        # (via contextvars.copy_context), unlike threading.local.
        # Set global so the DaCe pool-thread compilation can read it.
        # The main thread is blocked inside _compiled_programs() while the pool thread
        # compiles, so this global is stable for the duration — no race condition.
        global _CURRENT_COMPILE_SDS
        _call_sds = self._sds_cache.get((horizontal_start, extra_thresholds, extra_scalars))
        if _call_sds is not None:
            _CURRENT_COMPILE_SDS = _call_sds
        try:
            _exec_start = time.perf_counter()
            if isinstance(compiled, functools.partial) and hasattr(compiled.func, "_compiled_programs"):
                bound_kwargs = dict(compiled.keywords or {})
                offset_provider = bound_kwargs.pop("offset_provider", self.structured_offset_provider)
                enable_jit = bound_kwargs.pop("enable_jit", None)

                merged_kwargs = {**bound_kwargs, **structured_kwargs}

                if not hasattr(compiled.func, "past_stage"):
                    # field operator (no PAST, gt4py main): its __call__ handles `out` / `domain`
                    if _fo_vertical_domain:
                        merged_kwargs["domain"] = _fo_vertical_domain
                    compiled.func(
                        **merged_kwargs, offset_provider=offset_provider, enable_jit=enable_jit
                    )
                else:
                    params = getattr(compiled.func.past_stage.past_node, "params", ())
                    ordered_args = []
                    for param in params:
                        name = str(param.id)
                        if name in merged_kwargs:
                            ordered_args.append(merged_kwargs.pop(name))

                    compiled.func._compiled_programs(
                        *ordered_args,
                        offset_provider=offset_provider,
                        enable_jit=enable_jit,
                    )
            else:
                # Fallback for non-partial wrappers.
                compiled(**structured_kwargs)
            if _TIMING and self._use_gpu:
                import cupy as _cp  # GPU launches are async: sync so exec is not billed to unpack

                _cp.cuda.runtime.deviceSynchronize()
                _pool = _cp.get_default_memory_pool()
                _POOL_PEAK[0] = max(_POOL_PEAK[0], _pool.used_bytes())
                _POOL_PEAK[1] = max(_POOL_PEAK[1], _pool.total_bytes())
            _exec_end = time.perf_counter()
            _exec_elapsed = _exec_end - _exec_start
        finally:
            if _call_sds is not None:
                _CURRENT_COMPILE_SDS = None

        _unpack_start = time.perf_counter()
        _arg_names = (
            [n for n, v in kwargs.items() if n != "offset_provider" for f in (v if isinstance(v, tuple) else (v,))
             if getattr(f, "domain", None) is not None]
            if _TIMING else None
        )
        _out_cands = []
        for _k, (original_field, packed_field) in enumerate(packed_fields):
            if _mirrors_on and packed_names[_k] not in _outs:
                continue  # inputs: unpacking would rewrite identical owned values
            _t_arg = time.perf_counter()
            self._unpack_to_buffer(packed_field, original_field)
            if _MIRROR_STATE["enabled"] and cp is not None and isinstance(getattr(original_field, "ndarray", None), cp.ndarray):
                _invalidate_overlapping(original_field.ndarray)  # also when outputs are unknown (all args unpacked)
                if _mirrors_on and _use_xp_pack(original_field) and packed_field is not original_field:
                    _out_cands.append((original_field, packed_field, packed_names[_k]))
            if _TIMING and self._timing_calls > 0:
                _add_arg_time(self.operator_name, _arg_names[_k], "unpack", original_field, time.perf_counter() - _t_arg)
        if _out_cands:
            self._keep_output_mirrors(_out_cands, _pack_shift_i, _pack_shift_j)
        _unpack_end = time.perf_counter()
        _unpack_elapsed = _unpack_end - _unpack_start
        if _TIMING:
            if self._timing_calls > 0:
                t = _TIMES.setdefault(
                    self.operator_name,
                    {"calls": 0, "pack": 0.0, "lookup": 0.0, "exec": 0.0, "unpack": 0.0, "call": 0.0, "nfields": 0,
                     "mbytes": 0.0})
                t["calls"] += 1
                t["call"] += time.perf_counter() - _call_start
                t["nfields"] += len(packed_fields)
                t["mbytes"] += sum(getattr(getattr(pf, "ndarray", None), "nbytes", 0) for _, pf in packed_fields) / 1e6
                t["pack"] += _pack_elapsed
                t["lookup"] += _lookup_elapsed
                t["exec"] += _exec_elapsed
                t["unpack"] += _unpack_elapsed
            else:
                _FIRST_CALL[self.operator_name] = _FIRST_CALL.get(self.operator_name, 0.0) + time.perf_counter() - _call_start
            self._timing_calls += 1

        # Print timing summary
        # print(f"[timing] {self.operator_name} pack={_pack_elapsed:.8f}s exec={_exec_elapsed:.8f}s unpack={_unpack_elapsed:.8f}s total={_pack_elapsed + _exec_elapsed + _unpack_elapsed:.8f}s")

        # if (
        #     debug_tangential
        #     and debug_vn is not None
        #     and debug_coeff is not None
        #     and debug_e2c2e_raw is not None
        # ):
        #         vt_out = kwargs["vt"].asnumpy()
        #         self._print_tangential_wind_debug(
        #             vn=debug_vn,
        #             coeff=debug_coeff,
        #             vt_out=vt_out,
        #             e2c2e_raw=debug_e2c2e_raw,
        #             e2c2e_effective=debug_e2c2e_effective,
        #         )