#!/usr/bin/env python3
"""p2p_chat_app.py - split-layer LLM chat over verified barter TCP.
LAW1 edge-local heads / LAW2 canonical int / LAW3 admission-by-debt / LAW4 sample-before-pay."""
import argparse, asyncio, hashlib, hmac, json, os, queue, random, secrets, struct
import threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MID = os.environ.get("P2P_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
MAXF, RATE, HS_TO, TAU, ALPHA, K_AUD = 65536, 50.0, 2.0, 60.0, 1.0, 8
L0_BASE, MAXNEW, MAXCTX = 4_000_000, 64, 192
P = int("FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD129024E088A67CC74020BBEA63B139B22"
        "514A08798E3404DDEF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245E485B576625E"
        "7EC6F44C42E9A637ED6B0BFF5CB6F406B7EDEE386BFB5A899FA5AE9F24117C4B1FE64928665"
        "1ECE45B3DC2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F83655D23DCA3AD961C"
        "62F356208552BB9ED529077096966D670C354E4ABC9804F1746C08CA18217C32905E462E36CE"
        "3BE39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9DE2BCBF6955817183995497CEA"
        "956AE515D2261898FA051015728E5A8AACAA68FFFFFFFFFFFFFFFF", 16)
G, DEV = 2, ("cuda" if torch.cuda.is_available() else "cpu")


def H(*p):
    h = hashlib.blake2b(digest_size=16)
    for a in p: h.update(a if isinstance(a, bytes) else str(a).encode())
    return h.digest()


def mac(k, *p): return hmac.new(k, b"\x1f".join(p), hashlib.blake2b).digest()[:32]


def frame(t, *p):
    b = bytes([t]) + b"".join(p)
    return struct.pack(">I", len(b)) + b


async def send(w, t, *p): w.write(frame(t, *p)); await w.drain()


async def rframe(r):
    n = struct.unpack(">I", await r.readexactly(4))[0]
    if not 1 <= n <= MAXF: raise ValueError(f"frame {n}")
    b = await r.readexactly(n)
    return b[0], b[1:]


class Bad(Exception): pass


class Conn:
    __slots__ = ("r", "w", "pl", "seq", "head", "seed", "tok", "ts", "dead", "ready")
    def __init__(s, r, w):
        s.r, s.w, s.pl, s.head, s.seed, s.seq = r, w, None, None, None, 0
        s.tok, s.ts, s.dead = RATE, time.monotonic(), False
        s.ready = None


async def hs(c, layer, dialer):
    x = secrets.randbelow(P - 3) + 2
    dy, nc = pow(G, x, P).to_bytes(256, "big"), secrets.token_bytes(32)
    if dialer:
        await send(c.w, 0x01, dy, nc, bytes([layer]))
        t, p = await rframe(c.r)
        if t != 0x02 or len(p) != 321: raise Bad("ack")
        dy2, ns, pl, tag = p[:256], p[256:288], p[288], p[289:]
        sid = H(b"id", dy2)[:8]
        sk = H(pow(int.from_bytes(dy2, "big"), x, P).to_bytes(256, "big"), nc, ns)
        if not hmac.compare_digest(tag, mac(sk, b"chal", nc, ns, sid)): raise Bad("srv tag")
        await send(c.w, 0x03, mac(sk, b"auth", nc, ns, sid))
        c.pl = pl
    else:
        t, p = await rframe(c.r)
        if t != 0x01 or len(p) != 289: raise Bad("hello")
        dy2, nc2, pl2 = p[:256], p[256:288], p[288]
        ns = secrets.token_bytes(32)
        sk = H(pow(int.from_bytes(dy2, "big"), x, P).to_bytes(256, "big"), nc2, ns)
        sid = H(b"id", dy)[:8]
        await send(c.w, 0x02, dy, ns, bytes([layer]), mac(sk, b"chal", nc2, ns, sid))
        t, p = await rframe(c.r)
        if t != 0x03 or not hmac.compare_digest(p, mac(sk, b"auth", nc2, ns, sid)): raise Bad("cli tag")
        c.pl = pl2
    c.seed = H(b"gen", sk)


class Engine:
    def __init__(s):
        s.tk = AutoTokenizer.from_pretrained(MID)
        s.m = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32).to(DEV).eval()
        s.L, s.HID, s.audl = len(s.m.model.layers), s.m.config.hidden_size, None
        s.half = s.L // 2
        s.audl = s.L - 1
        s.aud = {}

    def load_audit(s, layer, idxs):
        W = s.m.model.layers[layer].self_attn.o_proj.weight.detach().cpu()
        rows, sc = [], []
        for i in idxs:
            r = W[i]; a = float(r.abs().max()) / 127.0 + 1e-9
            rows.append(torch.clamp(torch.round(r / a), -127, 127).to(torch.int32)); sc.append(a)
        s.aud[layer] = (list(idxs), torch.stack(rows), sc)

    def run(s, h, lo, hi):
        T = h.shape[1]
        pos = torch.arange(T).unsqueeze(0).to(DEV)
        cos, sin = s.m.model.rotary_emb(h, pos)
        mk = torch.triu(torch.full((T, T), float("-inf")), 1)[None, None].to(DEV)
        for i in range(lo, hi):
            o = s.m.model.layers[i](h, attention_mask=mk, position_ids=pos,
                                   position_embeddings=(cos, sin))
            h = o[0] if isinstance(o, tuple) else o
        return h

    def head(s, h): return s.m.lm_head(s.m.model.norm(h))[:, -1, :]

    def audit_dims(s, layer, xv, idxs):
        _, w8, sc = s.aud[layer]
        xi = xv.cpu().to(torch.int64)
        return [int(((w8[j].to(torch.int64) * xi).sum() >> 12).item()) * sc[j] for j in range(len(idxs))]


class Node:
    def __init__(s, e, port, layer):
        s.e, s.port, s.layer = e, port, layer
        s.rng = range(0, e.half) if layer == 0 else range(e.half, e.L)
        s.pinned = max(1, len(s.rng) * e.HID * e.HID)
        s.owed, s.sigma, s.t, s.pend, s.buf = {}, {}, {}, {}, {}
        s.checks = s.fails = 0

    def cap(s, w): return min(L0_BASE * s.sigma.get(w, .5), ALPHA * s.pinned)

    def decay(s, w):
        now = time.time()
        s.owed[w] = s.owed.get(w, 0.0) * 2.718281828459045 ** (-(now - s.t.get(w, now)) / TAU)
        s.t[w] = now

    def close(s, c):
        c.dead = True
        try: c.w.close()
        except Exception: pass

    def on_vec(s, c, p):
        s.buf.setdefault(p[:8], {})[struct.unpack("<I", p[8:12])[0]] = (p[12:16], p[16:])

    def on_aud(s, p):
        layer, nb = struct.unpack("<I", p[:4])[0], p[4]
        o = 5
        idxs = list(struct.unpack(f"<{nb}i", p[o:o + 4 * nb])); o += 4 * nb
        sc = list(struct.unpack(f"<{nb}d", p[o:o + 8 * nb])); o += 8 * nb
        w = struct.unpack(f"<{nb * s.e.HID}b", p[o:o + nb * s.e.HID])
        s.e.aud[layer] = (idxs, torch.tensor(w, dtype=torch.int32).view(nb, s.e.HID), sc)
        if s.ready_ev: s.ready_ev.set()

    async def on_req(s, c, p):                              # 0x07 rid|count
        rid = p[:8]
        s.decay(c.pid_of(c) if False else c.seed[:8])
        who = c.seed[:8]
        if s.owed.get(who, 0.0) >= s.cap(who):
            await send(c.w, 0x06, rid, struct.pack("<d", s.owed[who])); return
        n = struct.unpack("<I", p[8:12])[0]
        vecs = s.buf.pop(rid, {})
        if len(vecs) != n: await send(c.w, 0x0A, rid, b"short"); return
        with torch.inference_mode():
            h = torch.stack([torch.frombuffer(vecs[i][1], dtype=torch.int16).float()
                             * struct.unpack("<f", vecs[i][0])[0] for i in sorted(vecs)]).to(DEV)[None]
            h = s.e.run(h, s.rng.start, s.rng.stop)
            xi = h[0, -1]
            a = float(xi.abs().max()) / 32767. + 1e-12
            xi16 = torch.clamp(torch.round(xi / a), -32768, 32767).to(torch.int16)
            L = s.layer_get()
            dims = s.e.audit_dims(L, xi16, s.e.aud[L][0]) if L in s.e.aud else []
            t = int(s.e.head(h)[0].argmax())
        yb = struct.pack(f"<{s.e.HID}h", *xi16.tolist())
        db = struct.pack(f"<{len(dims)}d", *dims)
        wt = len(s.rng) * s.e.HID * s.e.HID // 1024
        seq = c.seq
        rec = H(c.head or c.seed, struct.pack("<I", seq), rid, H(struct.pack("<f", a)),
                H(yb), H(db), struct.pack("<I", wt))
        c.head, c.seq = rec, seq + 1
        s.owed[who] = s.owed.get(who, 0.0) + wt
        await send(c.w, 0x05, rid, struct.pack("<I", seq), struct.pack("<f", a), yb, db,
                   struct.pack("<i", t), struct.pack("<I", wt), rec)

    def layer_get(s): return s.rng.stop - 1

    async def on_resp(s, c, p):                             # 0x05
        rid = p[:8]; e = s.pend.pop(rid, None)
        if e is None: return
        who = c.seed[:8]
        seq = struct.unpack("<I", p[8:12])[0]
        if seq != c.seq:
            print(f"[{s.port}] FRAUD seq {seq}!={c.seq}", flush=True)
            s.fails += 1; s.sigma[who] = s.sigma.get(who, .5) * .7
            e[0].set_result(None); s.close(c); return
        a = struct.unpack("<f", p[12:16])[0]
        yb = p[16:16 + 2 * s.e.HID]
        k = len(s.e.aud[s.e.audl][0])
        db = p[16 + 2 * s.e.HID:16 + 2 * s.e.HID + 8 * k]
        tok = struct.unpack("<i", p[16 + 2 * s.e.HID + 8 * k:20 + 2 * s.e.HID + 8 * k])[0]
        wt = struct.unpack("<I", p[20 + 2 * s.e.HID + 8 * k:24 + 2 * s.e.HID + 8 * k])[0]
        rec = p[24 + 2 * s.e.HID + 8 * k:40 + 2 * s.e.HID + 8 * k]
        exp = H(c.head or c.seed, struct.pack("<I", seq), rid, H(struct.pack("<f", a)),
                H(yb), H(db), struct.pack("<I", wt))
        good = hmac.compare_digest(rec, exp)
        if good:                                            # LAW 4: FS spot sample
            d = struct.unpack(f"<{k}d", db)
            mine = s.e.audit_dims(s.e.audl, torch.frombuffer(yb, dtype=torch.int16), s.e.aud[s.e.audl][0])
            good = all(abs(x - y) <= 0.05 * max(1.0, abs(y)) for x, y in zip(mine, d))
        s.checks += 1
        if not good:
            print(f"[{s.port}] FRAUD receipt/audit", flush=True)
            s.fails += 1; s.sigma[who] = s.sigma.get(who, .5) * .7
            e[0].set_result(None); s.close(c); return
        c.head, c.seq = rec, seq + 1
        s.owed[who] = s.owed.get(who, 0.0) - wt
        s.sigma[who] = min(1.0, s.sigma.get(who, .5) + 1e-3)
        e[0].set_result(tok)

    async def serve_aud(s, c, p):
        layer = struct.unpack("<I", p[:4])[0]
        idxs = list(struct.unpack(f"<{len(p[4:]) // 4}i", p[4:]))
        s.e.load_audit(layer, idxs)
        _, w8, sc = s.e.aud[layer]
        await send(c.w, 0x09, struct.pack("<I", layer), bytes([len(idxs)]),
                   b"".join(struct.pack("<i", i) for i in idxs),
                   b"".join(struct.pack("<d", v) for v in sc),
                   struct.pack(f"<{w8.numel()}b", *w8.flatten().tolist()))

    async def handle(s, c, dialer):
        try: await asyncio.wait_for(hs(c, s.layer, dialer), HS_TO)
        except (Bad, asyncio.TimeoutError, asyncio.IncompleteReadError, ConnectionError):
            print(f"[{s.port}] HANDSHAKE REJECT", flush=True); s.close(c); return
        print(f"[{s.port}] link pid {c.seed[:8].hex()} peer-layer {c.pl}", flush=True)
        try:
            while True:
                t, p = await rframe(c.r)
                if t == 0x04: s.on_vec(c, p)
                elif t in (0x07, 0x08):
                    now = time.monotonic()
                    c.tok = min(RATE, c.tok + (now - c.ts) * RATE); c.ts = now
                    if c.tok < 1.0: print(f"[{s.port}] RATE LIMIT drop", flush=True); s.close(c); return
                    c.tok -= 1.0
                    if t == 0x07: await s.on_req(c, p)
                    else: await s.serve_aud(c, p)
                elif t == 0x09: s.on_aud(p)
                elif t == 0x05: await s.on_resp(c, p)
                elif t == 0x06:
                    e = s.pend.pop(p[:8], None)
                    if e and not e[0].done(): e[0].set_result(("LOCK", struct.unpack("<d", p[8:16])[0]))
                elif t == 0x0A:
                    e = s.pend.pop(p[:8], None)
                    if e and not e[0].done(): e[0].set_result(None)
        except (ValueError, asyncio.IncompleteReadError, ConnectionError):
            pass
        s.close(c)

    async def accept(s, r, w): await s.handle(Conn(r, w), False)

    async def step(s, c, h):
        rid = secrets.token_bytes(8)
        fut = asyncio.get_running_loop().create_future()
        s.pend[rid] = (fut, time.perf_counter())
        for i in range(h.shape[1]):
            xi = h[0, i]
            a = float(xi.abs().max()) / 32767. + 1e-12
            b = struct.pack(f"<{s.e.HID}h", *torch.clamp(torch.round(xi / a), -32768, 32767).to(torch.int16).tolist())
            await send(c.w, 0x04, rid, struct.pack("<I", i), struct.pack("<f", a), b)
        await send(c.w, 0x07, rid, struct.pack("<I", h.shape[1]))
        return await fut


async def dial(nd, host, port):
    while True:
        try: r, w = await asyncio.open_connection(host, port)
        except OSError: await asyncio.sleep(.5); continue
        c = Conn(r, w)
        s = nd
        asyncio.create_task(nd.handle(c, True))
        for _ in range(200):
            if c.seed or c.dead: break
            await asyncio.sleep(.02)
        if not c.seed: await asyncio.sleep(.5); continue
        nd.ready_ev = asyncio.Event()
        idxs = sorted(random.Random(H(b"aud", nd.e.audl)).sample(range(nd.e.HID), K_AUD))
        await send(c.w, 0x08, struct.pack("<I", nd.e.audl), b"".join(struct.pack("<i", i) for i in idxs))
        try: await asyncio.wait_for(nd.ready_ev.wait(), 15.0)
        except asyncio.TimeoutError: print("[warn] audit rows not received", flush=True)
        return c


Q_Q, LOOP = queue.Queue(), None
STATE = {"node": None, "conn": None, "eng": None, "mode": "init", "peer": None}


async def generate(prompt):
    nd, e = STATE["node"], STATE["eng"]
    if (STATE["conn"] is None or STATE["conn"].dead) and STATE["peer"]:
        STATE["mode"] = "reconnecting"
        try: STATE["conn"] = await asyncio.wait_for(dial(nd, *STATE["peer"]), 8.0)
        except asyncio.TimeoutError: STATE["conn"] = None
    c = STATE["conn"]
    ids = e.tk.apply_chat_template([{"role": "user", "content": prompt}],
                                   add_generation_prompt=True, return_tensors="pt")["input_ids"].to(DEV)
    out, txt = ids, ""
    with torch.inference_mode():
        for _ in range(MAXNEW):
            h = e.run(e.m.model.embed_tokens(out[:, -MAXCTX:]), 0, e.half)
            nxt = None
            if c is not None and not c.dead:
                try:
                    r = await asyncio.wait_for(nd.step(c, h), 30.0)
                    if isinstance(r, tuple): STATE["mode"] = f"locked:{r[1]:.0f}WU"
                    elif isinstance(r, int): nxt, STATE["mode"] = r, "p2p"
                except (asyncio.TimeoutError, ConnectionError): c.dead = True
            if nxt is None:
                if STATE["mode"] == "p2p": STATE["mode"] = "local-fallback"
                nxt = int(e.head(e.run(h, e.half, e.L))[0].argmax())
            out = torch.cat([out, torch.tensor([[nxt]], device=DEV)], 1)
            piece = e.tk.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
            d, txt = piece[len(txt):], piece
            if d:
                who = c.seed[:8] if c and c.seed else b""
                yield d, {"mode": STATE["mode"], "checks": nd.checks, "fails": nd.fails,
                          "debt": round(nd.owed.get(who, 0)), "cap": round(nd.cap(who)) if who else 0}
            if nxt == e.tk.eos_token_id: break


async def pump(q, prompt):
    try:
        async for d, st in generate(prompt): q.put((d, st))
    except Exception as ex: q.put((f"\n[error {type(ex).__name__}: {ex}]", {}))
    q.put(None)


PAGE = """<!doctype html><meta charset=utf-8><title>P2P Chat</title><style>
*{box-sizing:border-box}body{margin:0;background:#0d1117;color:#e6edf3;font:15px/1.5 system-ui}
#h{position:sticky;top:0;background:#161b22;border-bottom:1px solid #30363d;padding:9px 16px;
font:12px ui-monospace;color:#8b949e;display:flex;gap:18px;flex-wrap:wrap}
#b{max-width:820px;margin:0 auto;padding:14px 14px 90px}#m div{margin:10px 0;padding:10px 14px;
border-radius:10px;white-space:pre-wrap}.u{background:#1f6feb26;border:1px solid #1f6feb55}
.a{background:#161b22;border:1px solid #30363d}#f{position:fixed;bottom:0;left:0;right:0;
background:#0d1117;border-top:1px solid #30363d;padding:12px}#f div{max-width:820px;margin:0 auto;
display:flex;gap:8px}textarea{flex:1;background:#161b22;color:#e6edf3;border:1px solid #30363d;
border-radius:8px;padding:10px;font:inherit;height:52px;resize:none}
button{background:#238636;color:#fff;border:0;border-radius:8px;padding:0 18px;font-weight:600;cursor:pointer}
#s{color:#3fb950}#s.bad{color:#f85149}</style>
<div id=h><span>mode <b id=s>init</b></span><span id=st>x</span><span>FS audit k=8</span></div>
<div id=b><div id=m></div></div>
<div id=f><div><textarea id=i placeholder="Message…"></textarea><button onclick=g()>Send</button></div></div>
<script>
const m=document.getElementById('m'),s=document.getElementById('s'),st=document.getElementById('st');
i.addEventListener('keydown',e=>{if(e.key=='Enter'&&!e.shiftKey){e.preventDefault();g()}});
function g(){const p=i.value.trim();if(!p)return;i.value='';const u=document.createElement('div');
u.className='u';u.textContent=p;m.append(u);const a=document.createElement('div');a.className='a';m.append(a);
const es=new EventSource('/gen?p='+encodeURIComponent(p));
es.onmessage=e=>{const d=JSON.parse(e.data);if(d.done){es.close();return}a.textContent+=d.t;
window.scrollTo(0,document.body.scrollHeight);const k=d.st;if(k){s.textContent=k.mode;
s.className=k.mode=='p2p'?'':'bad';st.textContent=`verified ${k.checks} / fails ${k.fails} / debt ${k.debt} of ${k.cap} WU`}};
es.onerror=()=>es.close()}
</script>"""


class Web(BaseHTTPRequestHandler):
    def log_message(s, *a): pass

    def do_GET(s):
        u = urlparse(s.path)
        if not u.path.startswith("/gen"):
            b = PAGE.encode()
            s.send_response(200); s.send_header("Content-Type", "text/html; charset=utf-8")
            s.send_header("Content-Length", str(len(b))); s.end_headers(); s.wfile.write(b); return
        p = (parse_qs(u.query).get("p") or [""])[0]
        s.send_response(200); s.send_header("Content-Type", "text/event-stream")
        s.send_header("Cache-Control", "no-cache"); s.end_headers()
        q = queue.Queue()
        fut = asyncio.run_coroutine_threadsafe(pump(q, p), LOOP)
        try:
            while True:
                it = q.get()
                if it is None: break
                s.wfile.write(b"data: " + json.dumps({"t": it[0], "st": it[1]}).encode() + b"\n\n")
                s.wfile.flush()
                if fut.done() and q.empty(): break
        except (BrokenPipeError, ConnectionResetError): fut.cancel(); return
        s.wfile.write(b'data: {"done":1}\n\n'); s.wfile.flush()


async def main():
    global LOOP
    ap = argparse.ArgumentParser()
    ap.add_argument("--layer", type=int, choices=[0, 1], required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--peer"); ap.add_argument("--web-port", type=int, default=0)
    a = ap.parse_args()
    LOOP = asyncio.get_running_loop()
    e = Engine()
    nd = Node(e, a.port, a.layer)
    STATE.update(node=nd, eng=e)
    srv = await asyncio.start_server(nd.accept, "127.0.0.1", a.port)
    print(f"[{a.port}] layer {a.layer} blocks {nd.rng.start}-{nd.rng.stop - 1} dev {DEV} "
          f"pinned {nd.pinned} L0 {L0_BASE}", flush=True)
    if a.web_port:
        threading.Thread(target=ThreadingHTTPServer(("127.0.0.1", a.web_port), Web).serve_forever,
                         daemon=True).start()
        print(f"[web] http://127.0.0.1:{a.web_port}", flush=True)
    if a.peer:
        host, p = a.peer.rsplit(":", 1)
        STATE["peer"] = (host, int(p))
        STATE["conn"] = await dial(nd, host, int(p))
        print(f"[{a.port}] audit rows pinned layer {e.audl} k={K_AUD}", flush=True)
    async with srv: await srv.serve_forever()


if __name__ == "__main__":
    try: asyncio.run(main())
    except KeyboardInterrupt: pass