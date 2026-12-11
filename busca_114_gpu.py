#!/usr/bin/env python3
"""Piloto GPU para x^3 + y^3 + z^3 = 114.

Gera todas as classes de z modulo 3|p| no CPU e filtra os levantamentos
na GPU. A confirmação final usa inteiros Python de precisão arbitrária.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from numba import cuda, int64
from sympy.ntheory.residue_ntheory import nthroot_mod


TARGET = 114
P_FILTER_MODS = (3, 7, 13, 19, 31, 37, 43, 61, 67)
QR_MODS = (64, 63, 65, 67, 71, 73, 79, 83, 89, 97)
THREADS_PER_BLOCK = 256
INT64_MAX = (1 << 63) - 1
DEFAULT_OUTPUT_DIR = (
    Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
)


@dataclass(frozen=True)
class LiftRecord:
    p: int
    modulus: int
    root: int
    k_min: int
    count: int
    z0_mods: tuple[int, ...]
    step_mods: tuple[int, ...]


def classes_p_validas_mod(modulus: int, target: int = TARGET) -> set[int]:
    """Retorna as classes p=x+y possíveis para uma soma de três cubos."""
    cube_residues = {pow(value, 3, modulus) for value in range(modulus)}
    target_residue = target % modulus
    valid: set[int] = set()
    cubes = [pow(value, 3, modulus) for value in range(modulus)]
    for a in range(modulus):
        for b in range(modulus):
            if (target_residue - cubes[a] - cubes[b]) % modulus in cube_residues:
                valid.add((a + b) % modulus)
    return valid


def make_p_filter_tables(target: int = TARGET) -> dict[int, np.ndarray]:
    tables: dict[int, np.ndarray] = {}
    for modulus in P_FILTER_MODS:
        table = np.zeros(modulus, dtype=np.bool_)
        table[list(classes_p_validas_mod(modulus, target))] = True
        tables[modulus] = table
    return tables


def make_qr_table() -> np.ndarray:
    width = max(QR_MODS)
    table = np.zeros((len(QR_MODS), width), dtype=np.uint8)
    for row, modulus in enumerate(QR_MODS):
        for value in range(modulus):
            table[row, (value * value) % modulus] = 1
    return table


def digits_to_range(min_digits: int, max_digits: int) -> tuple[int, int]:
    """Convert inclusive digit counts to a half-open numeric interval."""
    if min_digits < 1 or max_digits < min_digits:
        raise ValueError("require 1 <= min_digits <= max_digits")
    return 10 ** (min_digits - 1), 10**max_digits


def cubic_roots_for_p(p: int, target: int = TARGET) -> tuple[int, list[int]]:
    """All roots of z^3 = target-p^3 (mod 3|p|), using exact factorization."""
    if p == 0:
        raise ValueError("p must be nonzero")
    modulus = 3 * abs(p)
    if modulus > INT64_MAX:
        raise ValueError("3*abs(p) must fit in signed int64 for the GPU metadata")
    residue = (target - pow(p, 3, modulus)) % modulus
    roots = nthroot_mod(residue, 3, modulus, all_roots=True)
    return modulus, sorted({int(root) % modulus for root in roots})


def ceil_div(numerator: int, denominator: int) -> int:
    return -((-numerator) // denominator)


def interval_lift_bounds(
    root: int, modulus: int, lower: int, upper: int
) -> tuple[int, int]:
    """Return (first k, count) for lower <= root+k*modulus <= upper."""
    if modulus <= 0 or lower > upper:
        raise ValueError("invalid lift interval")
    k_min = ceil_div(lower - root, modulus)
    k_max = (upper - root) // modulus
    return k_min, max(0, k_max - k_min + 1)


def make_lift_records(
    p: int, roots: list[int], z_abs_min: int, z_abs_max: int
) -> list[LiftRecord]:
    if z_abs_min < 1 or z_abs_max < z_abs_min:
        raise ValueError("require 1 <= z_abs_min <= z_abs_max")
    modulus = 3 * abs(p)
    records: list[LiftRecord] = []
    for root in roots:
        for lower, upper in (
            (-z_abs_max, -z_abs_min),
            (z_abs_min, z_abs_max),
        ):
            k_min, count = interval_lift_bounds(root, modulus, lower, upper)
            if not count:
                continue
            z0 = root + k_min * modulus
            records.append(
                LiftRecord(
                    p=p,
                    modulus=modulus,
                    root=root,
                    k_min=k_min,
                    count=count,
                    z0_mods=tuple(z0 % q for q in QR_MODS),
                    step_mods=tuple(modulus % q for q in QR_MODS),
                )
            )
    return records


def exact_solution(p: int, z: int, target: int = TARGET) -> tuple[int, int, int] | None:
    """Recover x,y from p=x+y and verify the original equation exactly."""
    if p == 0:
        return None
    numerator = p * p * p + z * z * z - target
    denominator = 3 * p
    if numerator % denominator:
        return None
    xy = numerator // denominator
    discriminant = p * p - 4 * xy
    if discriminant < 0:
        return None
    difference = math.isqrt(discriminant)
    if difference * difference != discriminant or (p + difference) % 2:
        return None
    x = (p + difference) // 2
    y = (p - difference) // 2
    if x**3 + y**3 + z**3 == target:
        return x, y, z
    return None


def passes_qr_filter(p: int, z: int, target: int = TARGET) -> bool:
    """CPU equivalent of the necessary discriminant-residue GPU filters."""
    for modulus in QR_MODS:
        p_mod = p % modulus
        z_mod = z % modulus
        value = (
            -3 * pow(p_mod, 4, modulus)
            - 12 * p_mod * pow(z_mod, 3, modulus)
            + 12 * target * p_mod
        ) % modulus
        if not any((root * root) % modulus == value for root in range(modulus)):
            return False
    return True


def _append_records_for_block(
    positive_ps: np.ndarray,
    sign: int,
    filter_tables: dict[int, np.ndarray],
    z_abs_min: int,
    z_abs_max: int,
    target: int,
) -> list[LiftRecord]:
    signed_ps = positive_ps * sign
    keep = np.ones(len(positive_ps), dtype=np.bool_)
    for modulus, table in filter_tables.items():
        keep &= table[signed_ps % modulus]

    records: list[LiftRecord] = []
    for p_value in signed_ps[keep]:
        p = int(p_value)
        modulus, roots = cubic_roots_for_p(p, target)
        records.extend(make_lift_records(p, roots, z_abs_min, z_abs_max))
    return records


def build_records_for_block(
    p_start: int,
    p_end: int,
    z_abs_min: int,
    z_abs_max: int,
    target: int = TARGET,
) -> list[LiftRecord]:
    """Build complete modular-root records for abs(p) in [p_start, p_end)."""
    if p_start < 1 or p_end <= p_start:
        raise ValueError("require 1 <= p_start < p_end")
    if 3 * (p_end - 1) > INT64_MAX:
        raise ValueError("3*(p_end-1) exceeds signed int64")
    filter_tables = make_p_filter_tables(target)
    positive_ps = np.arange(p_start, p_end, dtype=np.int64)
    records = _append_records_for_block(
        positive_ps, 1, filter_tables, z_abs_min, z_abs_max, target
    )
    records.extend(
        _append_records_for_block(
            positive_ps, -1, filter_tables, z_abs_min, z_abs_max, target
        )
    )
    return records


@cuda.jit
def _filter_lifts_kernel(
    p_values,
    z0_mods,
    step_mods,
    prefix,
    moduli,
    qr_table,
    target,
    chunk_start,
    chunk_count,
    out_record_ids,
    out_lift_ids,
    out_count,
):
    tid = int64(cuda.grid(1))
    if tid >= chunk_count:
        return
    work_id = chunk_start + tid

    low = 0
    high = p_values.size
    while low < high:
        mid = (low + high) // 2
        if prefix[mid + 1] <= work_id:
            low = mid + 1
        else:
            high = mid
    record_id = low
    lift_id = work_id - prefix[record_id]
    p = p_values[record_id]

    passes = True
    for row in range(moduli.size):
        modulus = moduli[row]
        z_mod = (
            z0_mods[record_id, row]
            + (lift_id * step_mods[record_id, row]) % modulus
        ) % modulus
        p_mod = p % modulus
        if p_mod < 0:
            p_mod += modulus
        p2 = (p_mod * p_mod) % modulus
        p4 = (p2 * p2) % modulus
        z2 = (z_mod * z_mod) % modulus
        z3 = (z2 * z_mod) % modulus
        value = (-3 * p4 - 12 * p_mod * z3 + 12 * target * p_mod) % modulus
        if value < 0:
            value += modulus
        if qr_table[row, value] == 0:
            passes = False
            break

    if passes:
        position = cuda.atomic.add(out_count, 0, 1)
        out_record_ids[position] = record_id
        out_lift_ids[position] = lift_id


def _run_records_on_device(
    device_id: int,
    records: list[LiftRecord],
    target: int,
    work_chunk: int,
) -> tuple[int, list[tuple[int, int]]]:
    if not records:
        return 0, []
    cuda.select_device(device_id)

    p_values = np.asarray([record.p for record in records], dtype=np.int64)
    counts = np.asarray([record.count for record in records], dtype=np.int64)
    z0_mods = np.asarray([record.z0_mods for record in records], dtype=np.int64)
    step_mods = np.asarray([record.step_mods for record in records], dtype=np.int64)
    prefix = np.empty(len(records) + 1, dtype=np.int64)
    prefix[0] = 0
    total = 0
    for index, count in enumerate(counts, start=1):
        total += int(count)
        if total > INT64_MAX:
            raise OverflowError("candidate count exceeds signed int64")
        prefix[index] = total
    if len(records) > np.iinfo(np.int32).max:
        raise OverflowError("record count exceeds signed int32")

    d_p = cuda.to_device(p_values)
    d_z0_mods = cuda.to_device(z0_mods)
    d_step_mods = cuda.to_device(step_mods)
    d_prefix = cuda.to_device(prefix)
    d_moduli = cuda.to_device(np.asarray(QR_MODS, dtype=np.int64))
    d_qr_table = cuda.to_device(make_qr_table())
    hits: list[tuple[int, int]] = []
    tested = 0

    while tested < total:
        current_count = min(work_chunk, total - tested)
        d_out_record_ids = cuda.device_array(current_count, dtype=np.int32)
        d_out_lift_ids = cuda.device_array(current_count, dtype=np.int64)
        d_out_count = cuda.to_device(np.zeros(1, dtype=np.int32))
        blocks = (current_count + THREADS_PER_BLOCK - 1) // THREADS_PER_BLOCK
        _filter_lifts_kernel[blocks, THREADS_PER_BLOCK](
            d_p,
            d_z0_mods,
            d_step_mods,
            d_prefix,
            d_moduli,
            d_qr_table,
            np.int64(target),
            np.int64(tested),
            np.int64(current_count),
            d_out_record_ids,
            d_out_lift_ids,
            d_out_count,
        )
        cuda.synchronize()
        hit_count = int(d_out_count.copy_to_host()[0])
        record_ids = d_out_record_ids.copy_to_host()[:hit_count]
        lift_ids = d_out_lift_ids.copy_to_host()[:hit_count]
        for record_id, lift_id in zip(record_ids, lift_ids):
            hits.append((int(record_id), int(lift_id)))
        tested += current_count
    return total, hits


def partition_records(
    records: list[LiftRecord], partition_count: int
) -> list[list[LiftRecord]]:
    partitions: list[list[LiftRecord]] = [[] for _ in range(partition_count)]
    loads = [0] * partition_count
    for record in sorted(records, key=lambda item: item.count, reverse=True):
        destination = min(range(partition_count), key=loads.__getitem__)
        partitions[destination].append(record)
        loads[destination] += record.count
    return partitions


def lift_from_hit(record: LiftRecord, lift_id: int) -> int:
    return record.root + (record.k_min + lift_id) * record.modulus


def run_gpu_batch(
    records: list[LiftRecord], target: int, device_ids: list[int], work_chunk: int
) -> tuple[int, list[tuple[int, int]]]:
    partitions = partition_records(records, len(device_ids))
    with ThreadPoolExecutor(max_workers=len(device_ids)) as executor:
        futures = [
            executor.submit(
                _run_records_on_device, device_id, partition, target, work_chunk
            )
            for device_id, partition in zip(device_ids, partitions)
        ]
        results = [future.result() for future in futures]

    total = 0
    candidates: list[tuple[int, int]] = []
    for partition, (tested, hits) in zip(partitions, results):
        total += tested
        for record_id, lift_id in hits:
            candidates.append((partition[record_id].p, lift_from_hit(partition[record_id], lift_id)))
    return total, candidates


def checkpoint_payload(
    args: argparse.Namespace, p_next: int, stats: dict[str, int]
) -> dict[str, object]:
    return {
        "version": 1,
        "target": TARGET,
        "p_digits_min": args.p_digits_min,
        "p_digits_max": args.p_digits_max,
        "z_digits_min": args.z_digits_min,
        "z_digits_max": args.z_digits_max,
        "p_min": args.p_min,
        "p_max": args.p_max,
        "z_abs_min": args.z_abs_min,
        "z_abs_max": args.z_abs_max,
        "p_next": p_next,
        "stats": stats,
    }


def write_checkpoint(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def load_checkpoint(path: Path, args: argparse.Namespace) -> tuple[int, dict[str, int]]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    expected = {
        "version": 1,
        "target": TARGET,
        "p_digits_min": args.p_digits_min,
        "p_digits_max": args.p_digits_max,
        "z_digits_min": args.z_digits_min,
        "z_digits_max": args.z_digits_max,
        "p_min": args.p_min,
        "p_max": args.p_max,
        "z_abs_min": args.z_abs_min,
        "z_abs_max": args.z_abs_max,
    }
    for key, value in expected.items():
        if payload.get(key) != value:
            raise ValueError(f"checkpoint mismatch for {key}: {payload.get(key)!r}")
    return int(payload["p_next"]), {
        key: int(value) for key, value in payload.get("stats", {}).items()
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--p-digits-min",
        type=int,
        default=15,
        help="menor quantidade de dígitos de |x+y| (inclusiva)",
    )
    parser.add_argument(
        "--p-digits-max",
        type=int,
        default=18,
        help="maior quantidade de dígitos de |x+y| (inclusiva)",
    )
    parser.add_argument(
        "--z-digits-min",
        type=int,
        default=19,
        help="menor quantidade de dígitos de |z| (inclusiva)",
    )
    parser.add_argument(
        "--z-digits-max",
        type=int,
        default=20,
        help="maior quantidade de dígitos de |z| (inclusiva)",
    )
    parser.add_argument(
        "--hours",
        type=float,
        default=8.0,
        help="limite aproximado de horas desta execução; checkpoint no fim de cada lote",
    )
    parser.add_argument("--p-batch-size", type=int, default=100)
    parser.add_argument("--work-chunk", type=int, default=250_000)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "checkpoint_114_gpu.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR / "solucoes_114_gpu.txt",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--require-two-gpus", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def self_test() -> None:
    assert digits_to_range(15, 18) == (10**14, 10**18)
    assert digits_to_range(19, 20) == (10**18, 10**20)

    for p in (-10, -7, -3, 3, 7, 10):
        modulus, roots = cubic_roots_for_p(p)
        residue = (TARGET - pow(p, 3, modulus)) % modulus
        root_set = set(roots)
        for z in range(-60, 61):
            expected = pow(z, 3, modulus) == residue
            assert (z % modulus in root_set) == expected, (p, z, roots)

    for p in (-7, -2, 2, 7):
        modulus, roots = cubic_roots_for_p(p)
        represented: set[int] = set()
        for root in roots:
            for lower, upper in ((-50, -1), (1, 50)):
                k_min, count = interval_lift_bounds(root, modulus, lower, upper)
                represented.update(
                    root + (k_min + i) * modulus for i in range(count)
                )
        brute = {
            z
            for z in range(-50, 51)
            if z != 0
            and pow(z, 3, modulus) == (TARGET - pow(p, 3, modulus)) % modulus
        }
        assert represented == brute, (p, represented ^ brute)

    assert exact_solution(5, 4, target=99) == (3, 2, 4)
    assert passes_qr_filter(5, 4, target=99)
    print("Self-test OK: raízes, levantamentos nos dois sinais e verificação exata.")


def main() -> int:
    args = parse_args()
    if args.self_test:
        self_test()
        return 0
    args.p_min, args.p_max = digits_to_range(
        args.p_digits_min, args.p_digits_max
    )
    args.z_abs_min, z_abs_upper = digits_to_range(
        args.z_digits_min, args.z_digits_max
    )
    args.z_abs_max = z_abs_upper - 1
    if args.p_digits_max > 18:
        raise ValueError(
            "p com mais de 18 dígitos excede o limite atual de 3*abs(p) em int64"
        )
    if args.hours <= 0:
        raise ValueError("--hours must be greater than zero")
    if args.resume and args.restart:
        raise ValueError("--resume and --restart are mutually exclusive")
    if args.p_batch_size < 1 or args.work_chunk < 1:
        raise ValueError("batch sizes must be positive")
    if args.work_chunk > np.iinfo(np.int32).max:
        raise ValueError("--work-chunk must fit in signed int32")

    if not cuda.is_available():
        raise RuntimeError("CUDA indisponível. Execute no Kaggle com acelerador GPU.")
    device_ids = list(range(min(2, len(cuda.gpus))))
    if args.require_two_gpus and len(device_ids) != 2:
        raise RuntimeError(f"duas GPUs eram exigidas, mas foram detectadas {len(device_ids)}")
    if not device_ids:
        raise RuntimeError("nenhuma GPU CUDA detectada")
    if 3 * (args.p_max - 1) > INT64_MAX:
        raise ValueError("p_max excede o limite para o metadado 3*abs(p) em int64")

    p_next = args.p_min
    stats = {"p_values": 0, "root_records": 0, "gpu_tests": 0, "qr_hits": 0}
    if args.resume:
        p_next, stats = load_checkpoint(args.checkpoint, args)
        if p_next < args.p_min or p_next > args.p_max:
            raise ValueError("checkpoint p_next is outside the configured range")

    print(
        f"114 | dígitos de |p|={args.p_digits_min}-{args.p_digits_max} "
        f"([{args.p_min},{args.p_max})) | "
        f"dígitos de |z|={args.z_digits_min}-{args.z_digits_max} "
        f"([{args.z_abs_min},{args.z_abs_max}]) | "
        f"limite={args.hours:g}h | GPUs={device_ids}",
        flush=True,
    )
    print(
        f"{'Retomando' if args.resume else 'Iniciando'} em |p|={p_next}; "
        f"lote de p={args.p_batch_size}.",
        flush=True,
    )
    print(
        "Busca exata das raízes no CPU; filtros QR e levantamentos na GPU. "
        "O limite de tempo é verificado entre lotes; um lote em andamento termina "
        "antes da pausa.",
        flush=True,
    )

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.checkpoint.exists() and not (args.resume or args.restart):
        raise FileExistsError(
            f"{args.checkpoint} already exists; use --resume to continue or "
            "--restart to start this range over"
        )
    known_solutions = (
        set(args.output.read_text(encoding="utf-8").splitlines())
        if args.output.exists()
        else set()
    )
    write_checkpoint(args.checkpoint, checkpoint_payload(args, p_next, stats))
    started = time.monotonic()
    deadline = started + args.hours * 3600

    try:
        while p_next < args.p_max:
            if time.monotonic() >= deadline:
                break
            block_start = p_next
            block_end = min(block_start + args.p_batch_size, args.p_max)
            records = build_records_for_block(
                block_start,
                block_end,
                args.z_abs_min,
                args.z_abs_max,
            )
            tested, candidates = run_gpu_batch(
                records, TARGET, device_ids, args.work_chunk
            )
            stats["p_values"] += block_end - block_start
            stats["root_records"] += len(records)
            stats["gpu_tests"] += tested
            stats["qr_hits"] += len(candidates)

            for p, z in candidates:
                solution = exact_solution(p, z)
                if solution is None:
                    continue
                line = (
                    f"{TARGET} = {solution[0]}^3 + "
                    f"{solution[1]}^3 + {solution[2]}^3"
                )
                if line not in known_solutions:
                    with args.output.open("a", encoding="utf-8") as handle:
                        handle.write(line + "\n")
                        handle.flush()
                        os.fsync(handle.fileno())
                    known_solutions.add(line)
                    print(f"SOLUÇÃO: {line}", flush=True)

            p_next = block_end
            write_checkpoint(
                args.checkpoint, checkpoint_payload(args, p_next, stats)
            )
            elapsed = time.monotonic() - started
            rate = stats["gpu_tests"] / max(elapsed, 1e-9)
            print(
                f"p<{p_next} | lote={block_end-block_start} | "
                f"registros={len(records)} | lifts/GPU={tested:,} | "
                f"QR={len(candidates):,} | total={stats['gpu_tests']:,} | "
                f"{rate:,.0f} lifts/s | execução={elapsed/3600:.2f}h",
                flush=True,
            )
    except KeyboardInterrupt:
        write_checkpoint(args.checkpoint, checkpoint_payload(args, p_next, stats))
        print(
            f"Interrompido com segurança. Retome com --resume; próximo |p|={p_next}.",
            flush=True,
        )
        return 130

    write_checkpoint(args.checkpoint, checkpoint_payload(args, p_next, stats))
    if p_next < args.p_max:
        print(
            f"Limite de {args.hours:g}h atingido entre lotes. "
            f"Checkpoint salvo; retome com --resume a partir de |p|={p_next}.",
            flush=True,
        )
    else:
        print(f"Faixa concluída. Estatísticas: {stats}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
