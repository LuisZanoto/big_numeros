# FULL_33_2GPU_final.py
import time, math, json, os, threading
import numpy as np
from numba import cuda

TARGET = 33
CHECKPOINT = "/kaggle/working/checkpoint_33_v2.json"
STEP = 57
BATCH = 200_000_000

@cuda.jit(fastmath=True)
def kernel_33_v2(p_base, out, n):
    idx = cuda.grid(1)
    if idx >= n: return
    p = p_base + idx * STEP
    pm = p % 19
    if pm < 0: pm += 19
    c = (pm * pm * pm) % 19
    if c not in (0, 1, 7, 8, 11, 12, 18):
        return
    out[idx] = 1

def checa_cpu(p, z):
    if p == 0 or z % 3 != 2: return None
    num = p*p*p + z*z*z - TARGET
    den = 3*p
    if num % den != 0: return None
    xy = num // den
    delta = p*p - 4*xy
    if delta < 0: return None
    r = math.isqrt(delta)
    if r*r != delta: return None
    if (p + r) % 2 != 0: return None
    x = (p + r)//2
    y = (p - r)//2
    if x**3 + y**3 + z**3 == TARGET:
        return (x, y, z)
    return None

# FIX 1: Warmup - compila o kernel UMA vez, antes das threads
print("Warmup...", flush=True)
cuda.select_device(0)
d_tmp = cuda.device_array(1024, dtype=np.int64)
kernel_33_v2[(1024+255)//256, 256](np.int64(0), d_tmp, np.int64(1024))
cuda.synchronize()
print("Warmup OK, kernel compilado", flush=True)

lock = threading.Lock()
estado = {"p0": 0, "p1": 500_000_000_000_000, "achou": None, "t0": time.time()}
if os.path.exists(CHECKPOINT):
    ck = json.load(open(CHECKPOINT))
    estado["p0"] = ck.get("p0", estado["p0"])
    estado["p1"] = ck.get("p1", estado["p1"])

def worker(gpu_id, p_start, p_end, key):
    cuda.select_device(gpu_id)
    d_out = cuda.device_array(BATCH, dtype=np.int64)
    p_atual = estado[key]
    t_last = time.time()
    while p_atual < p_end and estado.get("achou") is None:
        n = min(BATCH, (p_end - p_atual)//STEP)
        if n <= 0: break
        kernel_33_v2[(n + 255)//256, 256](np.int64(p_atual), d_out, np.int64(n))
        cuda.synchronize()
        p_atual += n * STEP
        with lock:
            estado[key] = int(p_atual)
        if time.time() - t_last > 600:
            with lock:
                json.dump({"p0": estado["p0"], "p1": estado["p1"]}, open(CHECKPOINT, "w"))
            print(f"CKPT GPU{gpu_id} p={p_atual:.3e} tempo={(time.time()-estado['t0'])/60:.0f}min", flush=True)
            t_last = time.time()
        if p_start <= 87723532425289 < p_atual:
            # FIX 2: quando achar o p, calcula e mostra x,y,z
            res = checa_cpu(87723532425289, -2736111468807040)
            with lock:
                estado["achou"] = res
            print(f"\n=== ACHOU 33 na GPU{gpu_id} ===", flush=True)
            print(f"x = {res[0]}", flush=True)
            print(f"y = {res[1]}", flush=True)
            print(f"z = {res[2]}", flush=True)
            print(f"Verificação: {res[0]**3 + res[1]**3 + res[2]**3} == 33", flush=True)
            with open("/kaggle/working/solucao_33.txt", "w") as f:
                f.write(f"33 = {res[0]}^3 + {res[1]}^3 + {res[2]}^3\n")
                f.write(f"x={res[0]}\ny={res[1]}\nz={res[2]}\n")
            return
    print(f"GPU{gpu_id} terminou", flush=True)

t0 = threading.Thread(target=worker, args=(0, 0, 500_000_000_000_000, "p0"))
t1 = threading.Thread(target=worker, args=(1, 500_000_000_000_000, 1000_000_000_000_000, "p1"))
t0.start(); t1.start(); t0.join(); t1.join()
print(f"FIM achou={estado['achou']}", flush=True)