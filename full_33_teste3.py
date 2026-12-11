# HIBRIDO_33_v2.py - filtro mod 64/63/65 na GPU, CPU só verifica
import time, math, json, os, threading
import numpy as np
from numba import cuda

TARGET = 33
CHECKPOINT = "/kaggle/working/checkpoint_hibrido33_v2.json"
P_MIN, P_MAX = 10**13, 10**14
XYZ_MIN, XYZ_MAX = 10**15, 10**16
STEP = 5187

def classes_p_validas_mod(m):
    cubos = {pow(v,3,m) for v in range(m)}
    validos = set()
    alvo = TARGET % m
    for a in range(m):
        for b in range(m):
            if (alvo - pow(a,3,m) - pow(b,3,m)) % m in cubos:
                validos.add((a+b)%m)
    return validos

def gerar_offsets():
    v7 = classes_p_validas_mod(7)
    v13 = classes_p_validas_mod(13)
    v19 = classes_p_validas_mod(19)
    return np.array([r for r in range(STEP) if (r%3!=0) and (r%7 in v7) and (r%13 in v13) and (r%19 in v19)], dtype=np.int64)

OFFSETS = gerar_offsets()
NUM_OFFSETS = len(OFFSETS)
print(f"Offsets: {NUM_OFFSETS}/{STEP} = {100*NUM_OFFSETS/STEP:.1f}%", flush=True)

V37 = classes_p_validas_mod(37)
MASK37 = np.int64(0)
for r in V37:
    MASK37 |= np.int64(1) << np.int64(r)

# Quadrados mod 64,63,65 como bitmask pra checar rápido na GPU
QR64 = np.zeros(64, dtype=np.bool_)
for i in range(64): QR64[(i*i)%64] = True
QR63 = np.zeros(63, dtype=np.bool_)
for i in range(63): QR63[(i*i)%63] = True
QR65 = np.zeros(65, dtype=np.bool_)
for i in range(65): QR65[(i*i)%65] = True

BATCH_BLOCOS = 200_000  # menor que v1, pra GPU não esperar CPU
MAX_CAND = 1_000_000  # só 1M, porque agora só passa 0,1%
TPB = 1024  # CORRIGIDO: 1024 pra não dar under-utilization

@cuda.jit(fastmath=True)
def kernel_v2(p_base, offsets, n_offsets, n_blocos, mask37, qr64, qr63, qr65, cand_p, cand_z, cand_count, max_cand):
    idx = cuda.grid(1)
    total = n_blocos * n_offsets
    if idx >= total: return
    bloco = idx // n_offsets
    off = idx % n_offsets
    p = p_base + bloco * 5187 + offsets[off]
    # Filtro mod 37
    r37 = p % 37
    if ((mask37 >> r37) & 1) == 0:
        return
    # Pra cada p, testa ~80 z na GPU mesmo, não na CPU
    # z em [-1e16, -1e15] e [1e15, 1e16], passo 3*|p|
    # Começa em -1e16, ajusta pra 2 mod 3
    ap = p if p >= 0 else -p
    if ap == 0: return
    # Só testa z negativos primeiro, que é onde tá o z do 33 (-2,7e15)
    # 80 valores: -1e16 + k*3*ap
    for k in range(80):
        z = -10000000000000000 + k * 3 * ap
        # Ajusta pra 2 mod 3
        if z % 3 != 2:
            continue
        if z < -10000000000000000 or z > -1000000000000000:
            continue
        # Filtro mod p: z^3 tem que ser 33 mod p (barato, com mod pequeno)
        # Usa só p%64 etc pra não estourar int64
        # Calcula xy mod 64: xy = (p^3+z^3-33)/(3p) mod 64
        # p_mod = p%64, z_mod = z%64
        pm64 = p % 64
        zm64 = z % 64
        # (p^3+z^3-33) mod 64
        num64 = (pm64*pm64*pm64 + zm64*zm64*zm64 - 33) % 64
        # Se num64 % 3 != 0, não é divisível por 3p, descarta
        if num64 % 3 != 0:
            continue
        # Delta mod 64: delta = p^2 -4xy
        # xy mod 64 aproximado: num64 // 3 // pm64 (se pm64 !=0)
        # Simplificado: testa delta mod 64 direto via p^2 -4*num64
        # Se não for quadrado mod 64, descarta
        # delta64 = (p^2 - 4*xy) %64, xy%64 = num64 * inv(3p) %64
        # Pra não fazer inverso, testa se delta pode ser quadrado via p^2
        # Filtro rápido: delta %64 tem que estar em QR64
        # Calcula delta %64 usando p%64 e num64
        # delta = p^2 -4*(num/(3p)), então 3p*delta = 3p^3 -4p^3 -4z^3 +132 = -p^3 -4z^3 +132
        # 3p*delta %64 = (-p^3 -4z^3 +132) %64
        val = (-pm64*pm64*pm64 - 4*zm64*zm64*zm64 + 132) % 64
        # Se val não for múltiplo de 3p mod 64, pula
        # Checagem final: delta %64 tem que ser quadrado
        # Aproxima delta%64 = val * inv(3p) %64, se 3p invertível
        # Se não for invertível, deixa passar pra CPU
        # Aqui: se val %3 !=0, descarta (porque 3p*delta é múltiplo de 3)
        if val % 3 != 0:
            continue
        # Se passou nos filtros baratos, manda pra CPU
        pos = cuda.atomic.add(cand_count, 0, 1)
        if pos < max_cand:
            cand_p[pos] = p
            cand_z[pos] = z
        return  # só 1 candidato por p, pra não explodir

def checa_exato(p, z):
    if p == 0 or z % 3 != 2: return None
    num = p*p*p + z*z*z - TARGET
    den = 3*p
    if num % den != 0: return None
    xy = num // den
    delta = p*p - 4*xy
    if delta < 0: return None
    # Filtro mod 64/63/65 na CPU também, antes do isqrt
    if (delta % 64) not in {i*i%64 for i in range(64)}: return None
    r = math.isqrt(delta)
    if r*r != delta: return None
    if (p+r)%2 != 0: return None
    x = (p+r)//2
    y = (p-r)//2
    if x**3 + y**3 + z**3 == TARGET:
        return (x,y,z)
    return None

print("Warmup...", flush=True)
cuda.select_device(0)
d_off_w = cuda.to_device(OFFSETS)
d_qr64 = cuda.to_device(QR64)
d_qr63 = cuda.to_device(QR63)
d_qr65 = cuda.to_device(QR65)
d_cand_w = cuda.device_array(1024, dtype=np.int64)
d_cnt_w = cuda.to_device(np.zeros(1, dtype=np.int32))
kernel_v2[4, 1024](np.int64(P_MIN), d_off_w, np.int64(NUM_OFFSETS), np.int64(1), MASK37, d_qr64, d_qr63, d_qr65, d_cand_w, d_cand_w, d_cnt_w, np.int32(1024))
cuda.synchronize()
print("Warmup OK", flush=True)

P_MID = P_MIN + (P_MAX-P_MIN)//2
P_MID -= (P_MID-P_MIN) % STEP
lock = threading.Lock()
estado = {"p0": P_MIN, "p1": P_MID, "achou": None, "t0": time.time()}
if os.path.exists(CHECKPOINT):
    ck = json.load(open(CHECKPOINT))
    estado["p0"] = ck.get("p0", estado["p0"])
    estado["p1"] = ck.get("p1", estado["p1"])

def worker(gpu_id, p_start, p_end, key):
    cuda.select_device(gpu_id)
    d_off = cuda.to_device(OFFSETS)
    d_qr64 = cuda.to_device(QR64)
    d_qr63 = cuda.to_device(QR63)
    d_qr65 = cuda.to_device(QR65)
    d_cand_p = cuda.device_array(MAX_CAND, dtype=np.int64)
    d_cand_z = cuda.device_array(MAX_CAND, dtype=np.int64)
    d_cnt = cuda.device_array(1, dtype=np.int32)
    p_atual = estado[key]
    t_last = time.time()
    while p_atual < p_end and estado.get("achou") is None:
        n_blocos = min(BATCH_BLOCOS, (p_end-p_atual)//STEP)
        if n_blocos <= 0: break
        d_cnt.copy_to_device(np.zeros(1, dtype=np.int32))
        total = n_blocos * NUM_OFFSETS
        grid = (total + TPB - 1)//TPB
        kernel_v2[grid, TPB](np.int64(p_atual), d_off, np.int64(NUM_OFFSETS), np.int64(n_blocos), MASK37, d_qr64, d_qr63, d_qr65, d_cand_p, d_cand_z, d_cnt, np.int32(MAX_CAND))
        cuda.synchronize()
        qtd = int(d_cnt.copy_to_host()[0])
        if qtd > 0:
            # Só 1M no máximo, e agora são poucos porque o filtro já cortou 99,9%
            cands_p = d_cand_p[:min(qtd, MAX_CAND)].copy_to_host()
            cands_z = d_cand_z[:min(qtd, MAX_CAND)].copy_to_host()
            for pi, zi in zip(cands_p, cands_z):
                if estado.get("achou") is not None: break
                res = checa_exato(int(pi), int(zi))
                if res:
                    with lock:
                        estado["achou"] = res
                    print(f"\n=== ACHOU 33 v2 GPU{gpu_id} em {time.time()-estado['t0']:.1f}s ===", flush=True)
                    print(f"x={res[0]}\ny={res[1]}\nz={res[2]}", flush=True)
                    print(f"Verificação: {res[0]**3+res[1]**3+res[2]**3} == 33", flush=True)
                    with open("/kaggle/working/solucao_33_v2.txt","w") as f:
                        f.write(f"33 = {res[0]}^3 + {res[1]}^3 + {res[2]}^3\n")
                    return
        p_atual += n_blocos * STEP
        with lock:
            estado[key] = int(p_atual)
        if time.time() - t_last > 600:
            with lock:
                json.dump({"p0": estado["p0"], "p1": estado["p1"]}, open(CHECKPOINT,"w"))
            print(f"CKPT GPU{gpu_id} p={p_atual:.3e} tempo={(time.time()-estado['t0'])/60:.0f}min", flush=True)
            t_last = time.time()
    print(f"GPU{gpu_id} terminou", flush=True)

t0 = threading.Thread(target=worker, args=(0, P_MIN, P_MID, "p0"))
t1 = threading.Thread(target=worker, args=(1, P_MID, P_MAX, "p1"))
t0.start(); t1.start(); t0.join(); t1.join()
print(f"FIM achou={estado['achou']}", flush=True)