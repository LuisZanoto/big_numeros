# HIBRIDO_GENERICO_v2_FIX.py - Soma de tres cubos x^3+y^3+z^3 = k
import time, math, json, os, threading, itertools
from functools import reduce
import numpy as np
from numba import cuda, uint64, int64, int32

# ============================ CONFIG DO USUARIO ============================
TARGET = 33
P_DIGITS_MIN, P_DIGITS_MAX = 14, 14
Z_DIGITS_MIN, Z_DIGITS_MAX = 15, 16
Z_SINAL = "neg"
MODO = "ziter"

CHECKPOINT = "/kaggle/working/checkpoint_generico.json"
OUT_SOL = "/kaggle/working/solucoes_{k}.txt".format(k=TARGET)

# Parametros GPU seguros para Tesla T4 (evita timeout e overflow de grid)
BATCH_BLOCOS = 25_000
MAX_CAND = 2_000_000
TPB = 256
# ==========================================================================

def digits_to_range(dmin, dmax, allow_zero=False):
    lo = 0 if (dmin == 0 and allow_zero) else 10**(max(dmin,1)-1)
    hi = 10**dmax - 1
    return lo, hi

P_MIN, P_MAX = digits_to_range(P_DIGITS_MIN, P_DIGITS_MAX, allow_zero=False)
Z_ABS_MIN, Z_ABS_MAX = digits_to_range(Z_DIGITS_MIN, Z_DIGITS_MAX, allow_zero=True)

if Z_SINAL == "neg":
    Z_LO, Z_HI = -Z_ABS_MAX, -Z_ABS_MIN
elif Z_SINAL == "pos":
    Z_LO, Z_HI =  Z_ABS_MIN,  Z_ABS_MAX
else:
    Z_LO, Z_HI = -Z_ABS_MAX,  Z_ABS_MAX

STEP = 5187  # 3*7*13*19

def classes_p_validas_mod(m, target):
    cubos = {pow(v,3,m) for v in range(m)}
    alvo = target % m
    validos = set()
    for a in range(m):
        a3 = pow(a,3,m)
        for b in range(m):
            if (alvo - a3 - pow(b,3,m)) % m in cubos:
                validos.add((a+b) % m)
    return validos

def gerar_offsets(target):
    v7  = classes_p_validas_mod(7,  target)
    v13 = classes_p_validas_mod(13, target)
    v19 = classes_p_validas_mod(19, target)
    return np.array([r for r in range(STEP)
                     if r%3!=0 and r%7 in v7 and r%13 in v13 and r%19 in v19],
                    dtype=np.int64)

def criar_bitmask_p(m, target):
    mask = np.uint64(0)
    for r in classes_p_validas_mod(m, target):
        mask |= np.uint64(1) << np.uint64(r)
    return mask

def criar_bitmask_qr(m):
    mask = np.uint64(0)
    for i in range(m):
        mask |= np.uint64(1) << np.uint64((i*i)%m)
    return mask

OFFSETS   = gerar_offsets(TARGET)
NUM_OFF   = len(OFFSETS)
MASK31    = criar_bitmask_p(31, TARGET)
MASK37    = criar_bitmask_p(37, TARGET)
MASK43    = criar_bitmask_p(43, TARGET)
MASK61    = criar_bitmask_p(61, TARGET)
QR64      = criar_bitmask_qr(64)
QR63      = criar_bitmask_qr(63)
QR65      = criar_bitmask_qr(65)

@cuda.jit(device=True, inline=True)
def is_qr(val, mask):
    return ((mask >> uint64(val)) & uint64(1)) != uint64(0)

@cuda.jit(fastmath=False)
def kernel_ziter(
    p_base, offsets, n_offsets, n_blocos, step,
    mask31, mask37, mask43, mask61,
    qr64, qr63, qr65,
    target, z_lo, z_hi,
    cand_p, cand_z, cand_count, max_cand,
):
    # Calculo explicito em int64 para evitar overflow de 32 bits
    idx = int64(cuda.blockIdx.x) * int64(cuda.blockDim.x) + int64(cuda.threadIdx.x)
    total_threads = int64(n_blocos) * int64(n_offsets)
    if idx >= total_threads:
        return

    bloco = idx // int64(n_offsets)
    off   = idx % int64(n_offsets)
    p = int64(p_base) + bloco * int64(step) + offsets[off]

    if ((mask37 >> uint64(p % 37)) & uint64(1)) == 0: return
    if ((mask31 >> uint64(p % 31)) & uint64(1)) == 0: return
    if ((mask43 >> uint64(p % 43)) & uint64(1)) == 0: return
    if ((mask61 >> uint64(p % 61)) & uint64(1)) == 0: return

    up = uint64(p)
    p64 = up & uint64(63)
    p63 = up % uint64(63)
    p65 = up % uint64(65)
    p3_64 = (p64 * p64 * p64) & uint64(63)
    p4_64 = (p3_64 * p64) & uint64(63)
    p4_63 = (p63 * p63 * p63 * p63) % uint64(63)
    p4_65 = (p65 * p65 * p65 * p65) % uint64(65)
    step3p = int64(3) * p
    t_mod3 = int64(target % 3)

    rem_p3 = int64(p % 3)
    target_rem = (t_mod3 - rem_p3) % 3
    if target_rem < 0: target_rem += 3
    mod_top = int64(z_hi % 3)
    if mod_top < 0: mod_top += 3
    diff = (mod_top - target_rem) % 3
    if diff < 0: diff += 3
    z = int64(z_hi) - diff

    while z >= int64(z_lo):
        is_neg = z < 0
        uz = uint64(-z if is_neg else z)
        z64 = uz & uint64(63)
        z3_64_mag = (z64 * z64 * z64) & uint64(63)
        z3_64 = (uint64(64) - z3_64_mag) & uint64(63) if is_neg else z3_64_mag

        lhs3 = (int64(p3_64 % uint64(3)) + int64(z3_64 % uint64(3)) - t_mod3) % 3
        if lhs3 == 0:
            if is_neg:
                term64 = (uint64(64) - ((uint64(12) * p64 * z3_64_mag) & uint64(63))) & uint64(63)
            else:
                term64 = (uint64(12) * p64 * z3_64_mag) & uint64(63)
            lhs64 = (uint64(64)
                     - ((uint64(3) * p4_64) & uint64(63))
                     - term64
                     + ((uint64(396) * p64) & uint64(63))) & uint64(63)
            if is_qr(lhs64, qr64):
                z63 = uz % uint64(63)
                z3_63_mag = (z63 * z63 * z63) % uint64(63)
                if is_neg:
                    term63 = (uint64(63) - ((uint64(12) * p63 * z3_63_mag) % uint64(63))) % uint64(63)
                else:
                    term63 = (uint64(12) * p63 * z3_63_mag) % uint64(63)
                lhs63 = (uint64(1260)
                         - ((uint64(3) * p4_63) % uint64(63))
                         - term63
                         + ((uint64(396) * p63) % uint64(63))) % uint64(63)
                if is_qr(lhs63, qr63):
                    if (p65 % uint64(5) != uint64(0)) and (p65 % uint64(13) != uint64(0)):
                        z65 = uz % uint64(65)
                        z3_65_mag = (z65 * z65 * z65) % uint64(65)
                        if is_neg:
                            term65 = (uint64(65) - ((uint64(12) * p65 * z3_65_mag) % uint64(65))) % uint64(65)
                        else:
                            term65 = (uint64(12) * p65 * z3_65_mag) % uint64(65)
                        lhs65 = (uint64(1300)
                                 - ((uint64(3) * p4_65) % uint64(65))
                                 - term65
                                 + ((uint64(396) * p65) % uint64(65))) % uint64(65)
                        if is_qr(lhs65, qr65):
                            pos = cuda.atomic.add(cand_count, 0, 1)
                            if pos < max_cand:
                                cand_p[pos] = p; cand_z[pos] = z
                    else:
                        pos = cuda.atomic.add(cand_count, 0, 1)
                        if pos < max_cand:
                            cand_p[pos] = p; cand_z[pos] = z
        z -= step3p

def checa_exato(p, z, target):
    for ps in (p, -p):
        den = 3 * ps
        num = ps*ps*ps + z*z*z - target
        if num % den: continue
        xy = num // den
        delta = ps*ps - 4*xy
        if delta < 0: continue
        r = math.isqrt(delta)
        if r*r != delta or (ps+r)%2: continue
        x = (ps+r)//2; y = (ps-r)//2
        if x**3 + y**3 + z**3 == target:
            return (x, y, z)
    return None

def main():
    print(f"TARGET={TARGET}  P=[{P_MIN},{P_MAX}]  Z=[{Z_LO},{Z_HI}]  SINAL={Z_SINAL}", flush=True)
    print(f"Offsets: {NUM_OFF}/{STEP} ({100*NUM_OFF/STEP:.2f}%)", flush=True)

    if os.path.exists(OUT_SOL):
        os.remove(OUT_SOL)

    n_gpus = len(cuda.gpus)
    print(f"GPUs detectadas: {n_gpus}", flush=True)

    # Pre-aloca buffers em cada GPU sequencialmente na thread principal
    gpu_ctx = {}
    for gid in range(n_gpus):
        cuda.select_device(gid)
        d_off = cuda.to_device(OFFSETS)
        d_cp = cuda.device_array(MAX_CAND, dtype=np.int64)
        d_cz = cuda.device_array(MAX_CAND, dtype=np.int64)
        d_cnt = cuda.device_array(1, dtype=np.int32)
        # Warmup individual por GPU
        kernel_ziter[64, TPB](
            np.int64(P_MIN), d_off, np.int64(NUM_OFF), np.int64(1), np.int64(STEP),
            MASK31, MASK37, MASK43, MASK61, QR64, QR63, QR65,
            np.int64(TARGET), np.int64(Z_LO), np.int64(Z_HI),
            d_cp, d_cz, d_cnt, np.int32(MAX_CAND),
        )
        cuda.synchronize()
        gpu_ctx[gid] = (d_off, d_cp, d_cz, d_cnt)
        print(f"GPU {gid} inicializada e aquecida.", flush=True)

    P_MID = P_MIN + (P_MAX - P_MIN) // 2
    P_MID -= (P_MID - P_MIN) % STEP

    lock = threading.Lock()
    cuda_lock = threading.Lock() # Serializa apenas o despacho para evitar disputa de contexto
    estado = {"p0": P_MIN, "p1": P_MID, "t0": time.time(),
              "iter_z": 0, "p_proc": 0, "solucoes": []}

    if os.path.exists(CHECKPOINT):
        try:
            ck = json.load(open(CHECKPOINT))
            estado["p0"] = ck.get("p0", estado["p0"])
            estado["p1"] = ck.get("p1", estado["p1"])
        except Exception:
            pass

    def registrar_solucao(res):
        with lock:
            if res not in estado["solucoes"]:
                estado["solucoes"].append(res)
                novo = True
            else:
                novo = False
        if novo:
            with open(OUT_SOL, "a") as f:
                f.write(f"{TARGET} = {res[0]}^3 + {res[1]}^3 + {res[2]}^3\n")
            print(f"\n>>> SOLUCAO ENCONTRADA: {TARGET} = {res[0]}^3 + {res[1]}^3 + {res[2]}^3 <<<\n", flush=True)

    def worker_ziter(gpu_id, p_start, p_end, key):
        d_off, d_cp, d_cz, d_cnt = gpu_ctx[gpu_id]
        p_atual = estado[key]
        t_last = time.time()
        zeros = np.zeros(1, dtype=np.int32)

        while p_atual < p_end:
            n_blocos = min(BATCH_BLOCOS, (p_end - p_atual) // STEP)
            if n_blocos <= 0:
                break

            total = int(n_blocos) * int(NUM_OFF)
            grid = (total + TPB - 1) // TPB

            # Troca contexto e dispara o kernel de forma segura
            with cuda_lock:
                cuda.select_device(gpu_id)
                d_cnt.copy_to_device(zeros)
                kernel_ziter[grid, TPB](
                    np.int64(p_atual), d_off, np.int64(NUM_OFF), np.int64(n_blocos), np.int64(STEP),
                    MASK31, MASK37, MASK43, MASK61, QR64, QR63, QR65,
                    np.int64(TARGET), np.int64(Z_LO), np.int64(Z_HI),
                    d_cp, d_cz, d_cnt, np.int32(MAX_CAND),
                )

            # Sincroniza fora do lock para as duas GPUs rodarem em paralelo real
            cuda.select_device(gpu_id)
            cuda.synchronize()

            with cuda_lock:
                cuda.select_device(gpu_id)
                qtd = int(d_cnt.copy_to_host()[0])
                if qtd > 0:
                    n_copy = min(qtd, MAX_CAND)
                    cp = d_cp[:n_copy].copy_to_host()
                    cz = d_cz[:n_copy].copy_to_host()

            p_proc = n_blocos * NUM_OFF
            zspan = max(1, (Z_HI - Z_LO))
            iter_z = p_proc * max(1, zspan // max(1, 3 * (p_atual + 1)))
            with lock:
                estado["iter_z"] += int(iter_z)
                estado["p_proc"] += int(p_proc)

            if qtd > 0:
                for pi, zi in zip(cp, cz):
                    res = checa_exato(int(pi), int(zi), TARGET)
                    if res:
                        registrar_solucao(res)

            p_atual += n_blocos * STEP
            with lock:
                estado[key] = int(p_atual)

            if time.time() - t_last > 60:
                with lock:
                    tmp = CHECKPOINT + ".tmp"
                    json.dump({"p0": estado["p0"], "p1": estado["p1"]}, open(tmp, "w"))
                    os.replace(tmp, CHECKPOINT)
                dt = time.time() - estado["t0"]
                ips = estado["iter_z"] / max(1e-9, dt)
                print(f"CKPT GPU{gpu_id}: p={p_atual:.4e} | sols={len(estado['solucoes'])} | "
                      f"iter_z={estado['iter_z']:.3e} | {ips:.2e} iter/s | t={dt/60:.1f}min",
                      flush=True)
                t_last = time.time()

        print(f"GPU{gpu_id} (ziter) finalizada.", flush=True)

    if n_gpus >= 2:
        t0 = threading.Thread(target=worker_ziter, args=(0, P_MIN, P_MID, "p0"))
        t1 = threading.Thread(target=worker_ziter, args=(1, P_MID, P_MAX, "p1"))
        t0.start(); t1.start()
        t0.join(); t1.join()
    else:
        worker_ziter(0, P_MIN, P_MAX, "p0")

    dt = time.time() - estado["t0"]
    print(f"FIM em {dt/60:.2f} min | solucoes={len(estado['solucoes'])}", flush=True)
    for s in estado["solucoes"]:
        print(f"  {TARGET} = {s[0]}^3 + {s[1]}^3 + {s[2]}^3", flush=True)

if __name__ == "__main__":
    main()