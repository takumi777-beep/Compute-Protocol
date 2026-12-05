#!/usr/bin/env python3
"""p2p_node.py - hardened TCP barter node (stdlib only)."""
import argparse, asyncio, hashlib, random, statistics, struct, time

Q, M, N, K = 1 << 12, 64, 64, 8
L0, TAU, ALPHA = 40_000, 60.0, 8.0
MANIFEST = b"hardened-llm-manifest/v1"

def H(*p):
    h = hashlib.blake2b(digest_size=16)
    for a in p: h.update(a if isinstance(a, bytes) else str(a).encode())
    return h.digest()

def row(layer, i):
    return [random.Random(H(MANIFEST, layer, i)).randrange(-Q, Q) for _ in range(M)]

def matvec(rows, x):                       # split-K: exact int32 per 256-block
    out = []
    for rw in rows:
        acc = 0
        for b in range(0, M, 256):
            part = 0
            for j in range(b, min(b + 256, M)): part += rw[j] * x[j]
            acc += part
        out.append(max(-32768, min(32767, acc // Q)))
    return out

def enc(v): return struct.pack(f"<{len(v)}h", *v)
def dec(b): return list(struct.unpack(f"<{len(b)//2}h", b))
def samples(rid): return random.Random(H("fs", rid)).sample(range(N), K)

async def send(w, t, *p):
    body = bytes([t]) + b"".join(p)
    w.write(struct.pack(">I", len(body)) + body)
    await w.drain()

class Node:
    def __init__(s, port, layer):
        s.port, s.layer = port, layer
        s.W = [row(layer, i) for i in range(N)]
        s.pinned = N * M * 2
        s.owed, s.sigma, s.head, s.t = {}, {}, {}, {}
        s.names, s.helloed, s.pending = {}, set(), {}
        s.checks = s.fails = 0
        s.audit_us = []

    def cap(s, who): return min(L0 * s.sigma.get(who, 0.5), ALPHA * s.pinned)

    def decay(s, who):
        now = time.time()
        s.owed[who] = s.owed.get(who, 0.0) * pow(2.718281828459045,
                                                -(now - s.t.get(who, now)) / TAU)
        s.t[who] = now

    async def on_req(s, w, who, body):                    # server side
        rid, xb = body[:8], body[8:]
        s.decay(who)
        if s.owed.get(who, 0.0) >= s.cap(who):            # LAW 3, socket-level
            await send(w, 0x04, rid, struct.pack("<d", s.owed[who])); return
        y = matvec(s.W, dec(xb))
        wt = N * M
        rec = H(s.head.get(who, H("genesis", who)), rid, who, H(xb), H(enc(y)), wt)
        s.head[who] = rec
        s.owed[who] = s.owed.get(who, 0.0) + wt
        await send(w, 0x03, rid, enc(y), struct.pack("<I", wt), rec)

    async def on_resp(s, who, body):                      # verifier side
        rid, rest = body[:8], body[8:]
        if rid not in s.pending: return
        fut, x, pl, t0 = s.pending.pop(rid)
        yb, wb, rec = rest[:2 * N], rest[2 * N:2 * N + 4], rest[2 * N + 4:2 * N + 20]
        y, wt = dec(yb), struct.unpack("<I", wb)[0]
        S = samples(rid)                                  # LAW 4
        ok = all(matvec([row(pl, i)], x)[0] == y[i] for i in S)
        s.checks += 1; s.audit_us.append((time.perf_counter() - t0) * 1e6)
        if ok:
            s.owed[who] = s.owed.get(who, 0.0) - wt
            s.head[who] = rec                             # LAW 1
            s.sigma[who] = min(1.0, s.sigma.get(who, 0.5) + 1e-3)
            fut.set_result(y)
        else:
            s.fails += 1
            s.sigma[who] = s.sigma.get(who, 0.5) * 0.7
            fut.set_result(None)

    async def request(s, w, x):
        pl = int(s.names[w].split("/L")[1])
        rid = struct.pack("<Q", random.getrandbits(64))
        fut = asyncio.get_running_loop().create_future()
        s.pending[rid] = (fut, x, pl, time.perf_counter())
        await send(w, 0x02, rid, enc(x))
        return await asyncio.wait_for(fut, 5.0)

    async def handle(s, r, w, who=None):
        try:
            while True:
                n = struct.unpack(">I", await r.readexactly(4))[0]
                body = await r.readexactly(n)
                t, body = body[0], body[1:]
                if t == 0x01:
                    who = body.decode(); s.names[w] = who
                    if w not in s.helloed:
                        s.helloed.add(w)
                        await send(w, 0x01, f"{s.port}/L{s.layer}".encode())
                elif t == 0x02: await s.on_req(w, who or "?", body)
                elif t == 0x03: await s.on_resp(who or "?", body)
                elif t == 0x04:
                    rid = body[:8]; debt = struct.unpack("<d", body[8:16])[0]
                    e = s.pending.pop(rid, None)
                    if e and not e[0].done(): e[0].set_result(("LOCK", debt))
        except (asyncio.IncompleteReadError, ConnectionError):
            pass

    async def accept(s, r, w): await s.handle(r, w)

    async def connect(s, addr):
        while True:
            try:
                r, w = await asyncio.open_connection(*addr)
                await send(w, 0x01, f"{s.port}/L{s.layer}".encode())
                asyncio.create_task(s.handle(r, w))
                return w
            except OSError:
                await asyncio.sleep(0.5)

async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--peer"); ap.add_argument("--leech", action="store_true")
    ap.add_argument("--tokens", type=int, default=300)
    a = ap.parse_args()
    nd = Node(a.port, a.layer)
    srv = await asyncio.start_server(nd.accept, "127.0.0.1", a.port)
    print(f"[{a.port}] layer {a.layer} up  pinned={nd.pinned}B", flush=True)
    if not a.peer:
        async with srv: await srv.serve_forever()
    host, p = a.peer.rsplit(":", 1)
    w = await nd.connect((host, int(p)))
    while w not in nd.names: await asyncio.sleep(0.02)
    lat = []
    for i in range(a.tokens):
        x = [random.randrange(-Q, Q) for _ in range(M)]
        try: res = await nd.request(w, x)
        except asyncio.TimeoutError: print("timeout"); break
        if isinstance(res, tuple):
            print(f"[{a.port}] LOCKED_OUT debt {res[1]:.0f} WU >= cap {nd.cap(nd.names[w]):.0f}"
                  f" after {len(lat)} tokens", flush=True); break
        if res is None: print(f"[{a.port}] FRAUD at token {i}"); break
        lat.append((time.perf_counter()))
        if i < 3: print(f"  tok{i} ok", flush=True)
    if nd.audit_us:
        print(f"[{a.port}] served {len(lat)} tokens | audits {nd.checks} "
              f"p50 {statistics.median(nd.audit_us):.1f}us fails {nd.fails} "
              f"debt {[f'{k}={v:.0f}' for k, v in nd.owed.items()]}", flush=True)
    await asyncio.sleep(0.3)

if __name__ == "__main__":
    try: asyncio.run(main())
    except KeyboardInterrupt: pass