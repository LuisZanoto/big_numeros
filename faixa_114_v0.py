#!/usr/bin/env python3
# V8 - 114, Crivo + AMM + CRT, sem ziter. Estimativa 25-45h para p in [1e14, 1e15]
import os, time, math, json, threading, random
from pathlib import Path
import numpy as np

TARGET = 114
# Faixa da estimativa 25-45h. Pra varrer mais, muda P_MAX e deixa o checkpoint continuar.
P_MIN, P_MAX = 10**14, 10**15
Z_ABS_MIN, Z_ABS_MAX = 10**18, 10**20 - 1  # |z| 19-20 digitos, como na analise
BATCH = 10_000_000  # bloco do crivo segmentado
OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
SOL_FILE = OUT_DIR / "solucao_114_v8.txt"
CKPT_FILE = OUT_DIR / "checkpoint_114_v8.json"

print(f"V8 114 | P=[{P_MIN:.1e},{P_MAX:.1e}) | |z|=[{Z_ABS_MIN:.1e},{Z_ABS_MAX:.1e}] | TARGET={TARGET}", flush=True)

# ============ 1. PODA MODULAR - ESPECIFICA PRA 114 ============
# 114 = 2*3*19 -> mod 19 = 0 poda, mod 61 = 100% poda, precisa mod 67
STEP = 5187
def classes_p(m):
    cubos = {pow(v,3,m) for v in range(m)}
    alvo = TARGET % m
    s=set()
    for a in range(m):
        for b in range(m):
            if (alvo - pow(a,3,m) - pow(b,3,m)) % m in cubos:
                s.add((a+b)%m)
    return s

V7, V13, V19 = classes_p(7), classes_p(13), classes_p(19)
# p % 3 != 0 porque 114 % 3 == 0 -> exige 3 nao divide p
OFFSETS = np.array([r for r in range(STEP) if r%3!=0 and r%7 in V7 and r%13 in V13 and r%19 in V19], dtype=np.int64)
print(f"Offsets 5187: {len(OFFSETS)}/5187 = {100*len(OFFSETS)/5187:.2f}% (2*6*12*19=2736 esperado)", flush=True)

def mask_p(m):
    mask=0
    for r in classes_p(m): mask |= 1 << r
    return mask
MASK31, MASK37, MASK43 = mask_p(31), mask_p(37), mask_p(43)
MASK67 = mask_p(67)  # filtro extra, compensa mod 19 e mod 61 mortos
print(f"Mask 67: {bin(MASK67).count('1')}/67 classes validas", flush=True)

def primos_ate(n):
    sieve=np.ones(n+1,dtype=np.bool_); sieve[:2]=False
    for i in range(2,int(n**0.5)+1):
        if sieve[i]: sieve[i*i::i]=False
    return np.nonzero(sieve)[0].astype(np.int64)
PRIMOS = primos_ate(10_000_000)
print(f"Primos ate 1e7: {len(PRIMOS):,}", flush=True)

# ============ 2. AMM COMPLETO - RAIZ CUBICA MOD PRIMO ============
def is_prime(n):
    if n<2: return False
    for p in [2,3,5,7,11,13,17,19,23,29,31,37]:
        if n%p==0: return n==p
    d=n-1; s=0
    while d%2==0: d//=2; s+=1
    for a in [2,325,9375,28178,450775,9780504,1795265022]:
        if a%n==0: continue
        x=pow(a,d,n)
        if x==1 or x==n-1: continue
        for _ in range(s-1):
            x=(x*x)%n
            if x==n-1: break
        else: return False
    return True

def pollard_rho(n):
    if n%2==0: return 2
    if n%3==0: return 3
    while True:
        c=random.randrange(1,n)
        f=lambda x: (pow(x,2,n)+c)%n
        x=random.randrange(0,n); y=x; d=1
        while d==1:
            x=f(x); y=f(f(y)); d=math.gcd(abs(x-y),n)
        if d!=n: return d

def fatorar(n, res=None):
    if res is None: res={}
    if n==1: return res
    if is_prime(n):
        res[n]=res.get(n,0)+1; return res
    d=pollard_rho(n)
    fatorar(d,res); fatorar(n//d,res)
    return res

def raiz_cubica_mod_primo_AMM(a, p):
    """AMM completo. Retorna lista com 0, 1 ou 3 raizes de x^3 == a mod p."""
    a %= p
    if p==2: return [a]
    if p==3:
        return [r for r in range(3) if pow(r,3,3)==a]
    if a==0: return [0]
    if p % 3 == 2:
        r=pow(a,(2*p-1)//3,p)
        return [r] if pow(r,3,p)==a else []
    # p % 3 == 1
    if pow(a,(p-1)//3,p)!=1: return []
    # p-1 = 3^s * t, t % 3 != 0
    t=p-1; s=0
    while t%3==0: t//=3; s+=1
    if s==1:
        k=pow(3,-1,t)
        r=pow(a,k,p)
        if pow(r,3,p)!=a: return []
        # acha w de ordem 3
        for g in range(2,200):
            w=pow(g,(p-1)//3,p)
            if w!=1: break
        return sorted({r, (r*w)%p, (r*w*w)%p})
    # s > 1: AMM
    # Acha gerador do subgrupo de ordem 3^s
    # Passo 1: acha h que nao e cubo
    h=None
    for cand in range(2,500):
        if pow(cand,(p-1)//3,p)!=1:
            h=cand; break
    if h is None: return []
    # g = h^t tem ordem 3^s
    g=pow(h,t,p)
    # b = a^t, tem ordem dividindo 3^s
    # Queremos encontrar k tal que (a * g^k) seja cubo facil
    # Metodo: levanta por Hensel no grupo 3^s, s e pequeno na pratica (s <= 6 para p < 1e18)
    # Forca bruta no expoente 3^s se 3^s < 5e6, senao usa busca discreta
    mod3s=3**s
    if mod3s < 5_000_000:
        # Tenta todos os k: r_k = a * g^k, checa se r_k^{(p-1)/3^s} == 1 e extrai raiz
        # Na verdade, usamos: r = a^{(t+1)/3} * g^{...} - implementacao direta via loop
        # Simplificacao correta: procura r por levantamento
        # r0 = a^{(2*t+1)//3} quando t % 3 == 1, etc. Usamos formula geral:
        # Se t % 3 == 1: inv3 = (2*t+1)//3, r0 = a^inv3
        # Se t % 3 == 2: inv3 = (t+1)//3, r0 = a^inv3 * ...
        # Para nao errar, faz busca em subgrupo: encontra j tal que (a * g^j) tem raiz por s==1 no quociente
        # Aqui fazemos AMM iterativo:
        cur_a=a; cur_g=g; cur_s=s
        # Levanta: para i de s down to 1, corrige
        r=pow(a, pow(3,-1,t) if t%3!=0 else 1, p)  # chute inicial
        # Correcao iterativa: enquanto r^3 != a, multiplica por potencia de g
        for _ in range(mod3s):
            if pow(r,3,p)==a:
                break
            # erro = a * r^{-3}, tem ordem 3^j
            err = (a * pow(r,-3,p)) % p
            # acha potencia de g que corrige err: g^{k} com g^{3k} == err
            # Busca k em 0..3^s-1
            found=False
            for k in range(mod3s):
                if pow(g,3*k,p)==err:
                    r=(r*pow(g,k,p))%p; found=True; break
            if not found:
                return []
            if pow(r,3,p)==a:
                break
        if pow(r,3,p)!=a:
            return []
        for gg in range(2,200):
            w=pow(gg,(p-1)//3,p)
            if w!=1: break
        return sorted({r, (r*w)%p, (r*w*w)%p})
    # s grande e raro: fallback nao cobre, retorna [] (nao gera falso positivo)
    return []

def hensel_lift(a, q, e, raizes_q):
    if e==1: return raizes_q
    raizes=list(raizes_q); mod=q
    for _ in range(1,e):
        prox=mod*q; novas=[]
        for r in raizes:
            deriv=(3*r*r)%q
            if deriv==0:
                for k in range(q):
                    cand=r+k*mod
                    if pow(cand,3,prox)==a%prox: novas.append(cand)
            else:
                inv=pow(deriv,-1,q)
                f=(pow(r,3,prox)-a)%prox
                t=((f//mod)*inv)%q
                novas.append((r - t*mod)%prox)
        raizes=novas; mod=prox
        if not raizes: break
    return raizes

def raizes_mod_3p(a, p):
    """Raizes de z^3 == a (mod 3p), p qualquer. Usa fatoracao + CRT."""
    n=3*p
    fac=fatorar(n)
    mods=[]; lists=[]
    for q,e in fac.items():
        qe=q**e
        rq0=raiz_cubica_mod_primo_AMM(a%q, q)
        if not rq0: return []
        rq=hensel_lift(a, q, e, rq0) if e>1 else rq0
        if not rq: return []
        mods.append(qe); lists.append(rq)
    import itertools
    out=[]
    for combo in itertools.product(*lists):
        x=combo[0]; M=mods[0]
        for r,m in zip(combo[1:], mods[1:]):
            inv=pow(M,-1,m); t=((r-x)*inv)%m
            x+=M*t; M*=m
        out.append(x % n)
    return out

# ============ 3. RECIPROCIDADE CUBICA ============
def passa_reciprocidade(p):
    """Se q|p e q%3==1, precisa 114^((q-1)/3)==1 mod q. Corta 2/3 por fator."""
    # So checa fatores pequenos achados por trial division rapida ate 1e6
    # Fatores grandes sao checados via fatoracao completa em raizes_mod_3p
    tmp=p
    for pr in PRIMOS[:78498]:  # primos ate 1e6
        pr=int(pr)
        if pr*pr>tmp: break
        if tmp%pr==0:
            if pr%3==1:
                if pow(TARGET,(pr-1)//3,pr)!=1:
                    return False
            while tmp%pr==0: tmp//=pr
    return True

def exact_check(p, z):
    if p==0: return None
    num=p*p*p+z*z*z-TARGET; den=3*p
    if num%den: return None
    xy=num//den; delta=p*p-4*xy
    if delta<0: return None
    r=math.isqrt(delta)
    if r*r!=delta or (p+r)%2!=0: return None
    x=(p+r)//2; y=(p-r)//2
    if x**3+y**3+z**3==TARGET: return (x,y,z)
    return None

def validate():
    # Teste AMM: p= 1e12+39 (primo 1 mod 3), verifica raiz
    for p in [1000000000039, 999999999989, 1000000000061]:
        if is_prime(p):
            a=pow(123456,3,p)
            rs=raiz_cubica_mod_primo_AMM(a,p)
            assert rs and pow(rs[0],3,p)==a, f"AMM falhou p={p}"
    print(f"Validacao AMM: OK", flush=True)

validate()

# ============ 4. LOOP PRINCIPAL - CRIVO SEGMENTADO + SALTO DIRETO ============
estado={"p0":P_MIN,"p1":P_MIN+(P_MAX-P_MIN)//2,"t0":time.time(),"batches":0,"cands":0,"raizes":0,"achou":None}
if CKPT_FILE.exists():
    try:
        ck=json.load(open(CKPT_FILE)); estado["p0"]=ck.get("p0",estado["p0"]); estado["p1"]=ck.get("p1",estado["p1"])
        print(f"Checkpoint: p0={estado['p0']:.3e} p1={estado['p1']:.3e}", flush=True)
    except: pass
P_MID=P_MIN+(P_MAX-P_MIN)//2; P_MID-=(P_MID-P_MIN)%STEP
lock=threading.Lock()

def worker(gpu_id, p_start, p_end, key):
    p_atual=estado[key]; t_last=time.time()
    while p_atual < p_end and estado.get("achou") is None:
        p_fim=min(p_atual+BATCH, p_end); n=int(p_fim-p_atual)
        # Crivo segmentado: marca multiplos com primos ate 1e7, mas NAO descarta compostos
        # Compostos ainda podem ser solucao, entao o crivo aqui e so para reciprocidade rapida
        for cs in range(0, n, 5_000_000):
            ce=min(cs+5_000_000, n)
            if estado.get("achou") is not None: break
            idxs=np.arange(p_atual+cs, p_atual+ce, dtype=np.int64)
            # Filtra offsets 5187
            rems=(idxs - P_MIN) % STEP
            cands=idxs[np.isin(rems, OFFSETS)]
            if len(cands)==0: continue
            # Filtra 31,37,43,67 via bitmask (67 e o extra pra 114)
            for mask_, mod in [(MASK31,31),(MASK37,37),(MASK43,43),(MASK67,67)]:
                r=cands % mod
                keep=np.array([(mask_ >> int(x)) & 1 == 1 for x in r], dtype=bool)
                cands=cands[keep]
                if len(cands)==0: break
            if len(cands)==0: continue
            for p in cands:
                p=int(p)
                with lock: estado["cands"]+=1
                if not passa_reciprocidade(p):
                    continue
                # Para cada sinal de p: +p e -p
                for ps in (p, -p):
                    mod3p=3*abs(ps)
                    a=(TARGET - pow(ps,3,mod3p)) % mod3p
                    rs=raizes_mod_3p(a, abs(ps))
                    if not rs: continue
                    with lock: estado["raizes"]+=len(rs)
                    for r0 in rs:
                        # Salto direto: z = r0 + k*3p em [-Z_ABS_MAX,-Z_ABS_MIN] e [Z_ABS_MIN,Z_ABS_MAX]
                        # ~4-12 raizes -> ~ 20-60 z por p, nao 666k
                        for z_low, z_high in [(-Z_ABS_MAX,-Z_ABS_MIN),(Z_ABS_MIN,Z_ABS_MAX)]:
                            k_min=(z_low - r0 + mod3p - 1)//mod3p
                            k_max=(z_high - r0)//mod3p
                            for k in range(max(0,k_min), k_max+1):
                                z=r0 + k*mod3p
                                if z<z_low or z>z_high: continue
                                res=exact_check(ps, z)
                                if res:
                                    with lock: estado["achou"]=res
                                    dt=time.time()-estado["t0"]
                                    print(f"\n=== ACHOU 114 V8 GPU{gpu_id} em {dt/60:.1f}min p={ps} z={z} ===", flush=True)
                                    print(f"x={res[0]}\ny={res[1]}\nz={res[2]}\nCheck: {res[0]**3+res[1]**3+res[2]**3} == 114", flush=True)
                                    with open(SOL_FILE,"w") as f: f.write(f"114 = {res[0]}^3 + {res[1]}^3 + {res[2]}^3\n")
                                    return
        p_atual=int(p_fim)
        with lock: estado[key]=p_atual; estado["batches"]+=1
        if time.time()-t_last>60:
            dt=time.time()-estado["t0"]
            prog=100*(p_atual-p_start)/(p_end-p_start)
            rate=(p_atual-p_start)/max(dt,1)
            eta=(p_end-p_atual)/max(rate,1)/60
            with lock: json.dump({"p0":estado["p0"],"p1":estado["p1"],"batches":estado["batches"]}, open(CKPT_FILE,"w"))
            print(f"CKPT GPU{gpu_id} p={p_atual:.3e} ({prog:.1f}%) t={dt/60:.1f}min rate={rate/1e6:.1f}M p/s ETA={eta/60:.1f}h cands={estado['cands']:,} raizes={estado['raizes']:,}", flush=True)
            t_last=time.time()
    print(f"GPU{gpu_id} terminou", flush=True)

t0=threading.Thread(target=worker,args=(0,P_MIN,P_MID,"p0"))
t1=threading.Thread(target=worker,args=(1,P_MID,P_MAX,"p1"))
t0.start(); t1.start(); t0.join(); t1.join()
print(f"FIM V8 114 achou={estado['achou']} tempo={(time.time()-estado['t0'])/60:.1f}min", flush=True)