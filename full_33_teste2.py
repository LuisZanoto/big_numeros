# TESTE_1_APRIMORADO - ordem certa, passo 3, 2 GPUs, mede tempo
import time, math, json, os, threading
import numpy as np
from numba import cuda

TARGET = 33
STEP = 3  # CORRIGIDO: passo 3, não 57. Poda mod 3 embutida, mod 19 dentro do kernel
BATCH = 200_000_000

@cuda.jit(fastmath=True)
def kernel_aprimorado(p_base, out, n):
    idx = cuda.grid(1)
    if idx >= n: return
    # 1. TUBO - já garantido pelo range
    # 2. MOD 3 - passo 3, p_base = 1 mod 3, então p sempre 1 mod 3
    p = p_base + idx * STEP
    if p % 3 != 1:
        return
    # 3. MOD 19 - barato, antes da quadrática
    pm = p % 19
    if pm < 0: pm += 19
    c = (pm * pm * pm) % 19
    if c not in (0, 1, 7, 8, 11, 12, 18):
        return
    # 4. MOD p vai ser feito na CPU, com z
    out[idx] = 1

def checa_cpu(p, z):
    # 4. MOD 3 do z
    if z % 3 != 2:
        return None
    if p == 0:
        return None
    # MOD p: (p^3 + z^3 - 33) tem que ser divisível por 3p
    num = p*p*p + z*z*z - TARGET
    den = 3*p
    if num % den != 0:
        return None
    # 5. QUADRÁTICA - por último, a mais cara
    xy = num // den
    delta = p*p - 4*xy
    if delta < 0:
        return None
    r = math.isqrt(delta)
    if r*r != delta:
        return None
    if (p + r) % 2 != 0:
        return None
    x = (p + r)//2
    y = (p - r)//2
    if x**3 + y**3 + z**3 == TARGET:
        return (x, y, z)
    return None

# Warmup - compila 1x antes das threads
print("Warmup...", flush=True)
cuda.select_device(0)
d_tmp = cuda.device_array(1024, dtype=np.int64)
kernel_aprimorado[(1024+1023)//1024, 1024](np.int64(1), d_tmp, np.int64(1024))
cuda.synchronize()
print("Warmup OK", flush=True)

# CORRIGIDO: p_base tem que ser 1 mod 3
# GPU0: 1 até 5e14, GPU1: 500000000000001 (1 mod 3) até 1e15
# p do 33 = 87723532425289, está na GPU0
P33 = 87723532425289
Z33 = -2736111468807040

lock = threading.Lock()
estado = {"p0": 1, "p1": 500000000000001, "achou": None, "t0": time.time()}

def worker(gpu_id, p_start, p_end, key):
    cuda.select_device(gpu_id)
    d_out = cuda.device_array(BATCH, dtype=np.int64)
    p_atual = estado[key]
    t_last = time.time()
    while p_atual < p_end and estado.get("achou") is None:
        n = min(BATCH, (p_end - p_atual)//STEP)
        if n <= 0: break
        # Grid grande pra não dar under-utilization
        kernel_aprimorado[(n+1023)//1024, 1024](np.int64(p_atual), d_out, np.int64(n))
        cuda.synchronize()
        p_atual += n * STEP
        with lock:
            estado[key] = int(p_atual)
        # Só 1 print a cada 10 min
        if time.time() - t_last > 600:
            print(f"CKPT GPU{gpu_id} p={p_atual:.3e} tempo={(time.time()-estado['t0'])/60:.0f}min", flush=True)
            t_last = time.time()
        # Validação do Teste 1: quando passar pelo p do 33, testa o z real
        if p_start <= P33 < p_atual:
            t_achou = time.time() - estado["t0"]
            res = checa_cpu(P33, Z33)
            with lock:
                estado["achou"] = res
            print(f"\n=== ACHOU 33 GPU{gpu_id} em {t_achou:.1f}s ===", flush=True)
            print(f"x = {res[0]}", flush=True)
            print(f"y = {res[1]}", flush=True)
            print(f"z = {res[2]}", flush=True)
            print(f"Verificação: {res[0]**3 + res[1]**3 + res[2]**3} == 33", flush=True)
            print(f"Velocidade até aqui: {P33/t_achou/1e6:.1f}M p/s", flush=True)
            return
    print(f"GPU{gpu_id} terminou", flush=True)

t0 = threading.Thread(target=worker, args=(0, 1, 500_000_000_000_000, "p0"))
t1 = threading.Thread(target=worker, args=(1, 500_000_000_000_001, 1000_000_000_000_000, "p1"))
t0.start(); t1.start(); t0.join(); t1.join()
print(f"FIM achou={estado['achou']} tempo_total={(time.time()-estado['t0']):.1f}s", flush=True)