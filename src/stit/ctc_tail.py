"""Acoustic tail verifier: the CTC prefix-end posterior over the expected phones (numpy only).

RESEARCH PROTOTYPE (docs/research/ctc-tail.md). STIT never runs a model: the caller supplies the frame
log-posteriors (T x V) of a phone CTC recogniser, its token inventory and the expected IPA. Question answered: given
the audio, after which expected phone does it stop? There is no word language model, so a recogniser cannot
"complete" a cut word from context: only the acoustics of the frames enter.

Primitive (``prefix_forward``): one CTC forward pass in log space over the extended label sequence
``blank l1 blank l2 ... lL blank`` gives, at the last frame, the log-likelihood that the audio holds exactly the
first k targets for every k = 0..L (the forward variables of states s <= 2k depend only on targets 1..k). Repeated
labels follow the CTC rule: two identical consecutive targets need a blank frame between them. A prefix that cannot
fit in T frames is -inf.

Verifier (``verify``): with a uniform prior over the end position k, the posterior P(k | audio) gives
P(complete) = P(L | audio), the posterior mass on ">= m phones missing" and the expected number of missing phones.
Margins log P(complete) - max_{k<L} log P(prefix k) are reported raw, per frame and per phone. The verdict is
ABSTAINED (with the reason) when the reference is empty, a phone has no recogniser token, the audio is shorter than
the minimal CTC path, or the best prefix explains the audio poorly (``fit`` below ``fit_floor``: a wrong reference
or unreadable audio, where "truncated" would be a false claim), or when the best prefix is spread so thinly over
the speech frames (``prefix_rate`` below ``min_rate`` tokens per frame) that it explains the audio only by stretching
a few phones (the signature of a wrong reference whose first words happen to fit).

``fit`` is a GOP-like per-frame score: (max_k log P(prefix k) - sum_t max_v log p(v | t)) / T, i.e. how far the best
constrained explanation falls below the unconstrained best path, per frame (0 = the reference explains every frame
as well as the recogniser's own best guess; more negative = worse). Thresholds are NOT calibrated here.
"""
from __future__ import annotations

import unicodedata

import numpy as np

from .observation import ABSTAINED, MEASURED, config_sha256, make
from .phonetics import segment

NAME, VERSION = "ctc_tail", "0"
NEG = -np.inf
DEFAULTS = {"min_missing": 2, "p_flag": 0.5, "fit_floor": None, "min_rate": None, "rules": ["exact", "equiv", "unlength", "split"],
            "equiv": {}}
COMPLETE, MISSING = "complete", "missing"


def _lse(*xs):
    """Element-wise log(sum(exp)) of equally shaped arrays, -inf safe (pure)."""
    m = np.maximum.reduce(xs)
    fin = np.isfinite(m)
    safe = np.where(fin, m, 0.0)
    acc = sum(np.exp(x - safe) for x in xs)
    with np.errstate(divide="ignore"):
        return np.where(fin, safe + np.log(acc), NEG)


def _shift(a, n: int):
    """``a`` moved right by ``n`` places, -inf filled (pure)."""
    return np.concatenate([np.full(min(n, len(a)), NEG), a[:len(a) - n]]) if n < len(a) else np.full(len(a), NEG)


def min_frames(targets) -> int:
    """Frames the shortest CTC path for ``targets`` needs: one per label plus one blank per repeated pair (pure)."""
    t = list(targets)
    return len(t) + sum(1 for a, b in zip(t, t[1:]) if a == b)


def prefix_forward(logp, targets, blank: int) -> dict:
    """CTC forward pass in log space (pure).

    ``logp``: T x V frame log-posteriors; ``targets``: label ids (no blank); returns
    ``{"prefix": array(L + 1), "full": float, "T": int, "L": int}`` where ``prefix[k]`` is log P(audio holds exactly
    targets[:k]) and ``full == prefix[L]`` is the ordinary CTC log-likelihood. -inf where infeasible."""
    lp = np.asarray(logp, dtype=np.float64)
    if lp.ndim != 2:
        raise ValueError("logp must be T x V")
    T = lp.shape[0]
    tg = [int(x) for x in targets]
    if any(x == blank for x in tg):
        raise ValueError("targets must not contain the blank id")
    L = len(tg)
    if T == 0:
        pre = np.full(L + 1, NEG)
        return {"prefix": pre, "full": float(pre[L]), "T": 0, "L": L}
    S = 2 * L + 1
    ext = np.array([blank if s % 2 == 0 else tg[s // 2] for s in range(S)], dtype=np.int64)
    skip = np.zeros(S, dtype=bool)                  # s may be entered from s - 2: a label unlike the previous label
    for s in range(3, S, 2):
        skip[s] = ext[s] != ext[s - 2]
    a = np.full(S, NEG)
    a[0] = lp[0, ext[0]]
    if S > 1:
        a[1] = lp[0, ext[1]]
    for t in range(1, T):
        a = _lse(a, _shift(a, 1), np.where(skip, _shift(a, 2), NEG)) + lp[t, ext]
    pre = np.empty(L + 1)
    pre[0] = a[0]
    for k in range(1, L + 1):
        pre[k] = _lse(np.array(a[2 * k - 1]), np.array(a[2 * k]))
    return {"prefix": pre, "full": float(pre[L]), "T": T, "L": L}


def end_posterior(prefix) -> np.ndarray:
    """P(end after target k | audio) for k = 0..L under a uniform prior over k (pure); all zeros if none feasible."""
    p = np.asarray(prefix, dtype=np.float64)
    if not np.isfinite(p).any():
        return np.zeros_like(p)
    m = p[np.isfinite(p)].max()
    w = np.where(np.isfinite(p), np.exp(p - m), 0.0)
    return w / w.sum()


def free_path(logp) -> float:
    """Log-probability of the recogniser's own best frame-wise path (sum_t max_v log p) (pure)."""
    lp = np.asarray(logp, dtype=np.float64)
    return float(lp.max(axis=1).sum()) if lp.size else 0.0


def viterbi_states(logp, targets, blank: int, k: int | None = None):
    """Best CTC state path for targets[:k] ending at the last frame -> list of label positions per frame (index into
    targets, or -1 for a blank frame); None if infeasible (pure). Used for diagnostics (tail fit), not for the
    verdict."""
    lp = np.asarray(logp, dtype=np.float64)
    tg = [int(x) for x in targets][: (len(targets) if k is None else k)]
    if blank in tg:
        raise ValueError("viterbi_states: blank id inside targets (CTC targets must exclude blank)")
    if tg and (min(tg) < 0 or max(tg) >= lp.shape[1]):
        raise ValueError("viterbi_states: target id outside logp vocabulary")
    T, L = lp.shape[0], len(tg)
    if T == 0 or T < min_frames(tg):
        return None
    S = 2 * L + 1
    ext = np.array([blank if s % 2 == 0 else tg[s // 2] for s in range(S)], dtype=np.int64)
    skip = np.zeros(S, dtype=bool)
    for s in range(3, S, 2):
        skip[s] = ext[s] != ext[s - 2]
    d = np.full(S, NEG)
    d[0] = lp[0, ext[0]]
    if S > 1:
        d[1] = lp[0, ext[1]]
    bp = np.zeros((T, S), dtype=np.int8)               # 0 stay, 1 from s-1, 2 from s-2
    for t in range(1, T):
        c = np.stack([d, _shift(d, 1), np.where(skip, _shift(d, 2), NEG)])
        b = c.argmax(axis=0)
        bp[t] = b
        d = c[b, np.arange(S)] + lp[t, ext]
    s = S - 1 if S == 1 or d[S - 1] >= d[S - 2] else S - 2
    if not np.isfinite(d[s]):
        return None
    path = [s]
    for t in range(T - 1, 0, -1):
        s -= int(bp[t, s])
        path.append(s)
    return [(-1 if s % 2 == 0 else s // 2) for s in path[::-1]]

def phone_frames(path, owner, n_phones):
    """Exact labelled frames per phone from a `viterbi_states` path.

    `path`: label positions (-1 blank, 0..len(owner)-1 token index).
    `owner[i]`: phone index token i came from (1-to-1 identity when the
    mapping had no splits/drops). Returns list of n_phones frame lists
    (empty for dropped/zero-frame phones). Fail-closed: raises
    ValueError on a None path, out-of-range states (the S69-04
    extended-state misuse fails here deterministically), or owner
    entries outside [0, n_phones). This is the canonical primitive;
    span summaries derive from it without pooling internal blanks.
    """
    if path is None:
        raise ValueError("phone_frames: path is None (infeasible alignment); "
                         "handle abstention explicitly before calling")
    owner = [int(o) for o in owner]
    if any(o < 0 or o >= n_phones for o in owner):
        raise ValueError("phone_frames: owner index outside [0, n_phones)")
    frames = [[] for _ in range(n_phones)]
    for t, s in enumerate(path):
        if s == -1:
            continue
        if s < -1 or s >= len(owner):
            raise ValueError(
                f"phone_frames: state {s} at frame {t} outside "
                f"{{-1}} union [0, {len(owner)}) — extended-state indices "
                f"(2j+1) are not label positions; see viterbi_states")
        frames[owner[s]].append(t)
    return frames


def phone_spans(path, owner, n_phones):
    """(start, end_exclusive) span per phone from its labelled frames
    (see `phone_frames`); None for phones with no labelled frame. For
    split phones the span is the bounding box and may include internal
    blank frames — use `phone_frames` when exact frames matter."""
    return [(f[0], f[-1] + 1) if f else None for f in phone_frames(path, owner, n_phones)]


# ------------------------------------------------------------------ expected phones and the notation mapping layer

def expected_phones(ipa: str, equiv: dict | None = None) -> list:
    """Expected IPA (space-separated words) -> canonical phones, word by word (pure). Segmenting the whole sentence
    at once would merge two identical phones across a word boundary into one long phone; here each word keeps its
    own phones, so ``la a`` stays three phones and the CTC rule puts a blank between the two ``a``."""
    out = []
    for w in (ipa or "").split():
        out += segment(w, equiv=equiv)
    return out


def _strip_marks(p: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", p) if not unicodedata.combining(c))


def map_phones(phones: list, inventory: dict, cfg: dict | None = None) -> dict:
    """Map canonical phones to recogniser token ids through explicit, recorded rules (pure).

    ``inventory``: token -> id. Rules, tried in the order of ``cfg["rules"]``:
    ``exact`` (the phone is a token); ``equiv`` (an explicit table ``cfg["equiv"]`` phone -> token or token list; an empty list is a declared drop,
    counted as ``equiv_drop``);
    ``unlength`` (``ː`` removed: a long phone emitted once, never as two tokens, which CTC would need a blank to
    separate); ``split`` (the longest-match decomposition into tokens, e.g. a diphthong the inventory lacks);
    ``strip_marks`` (combining diacritics removed: merges contrasts, off by default).
    Phones and tokens are compared in NFC. Returns ``{"ids", "owner", "rules": {rule: n}, "unmapped": [phone, ...]}``; ``owner[i]`` = index of the phone that
    token i came from. ``collapsed``: [phone, tokens, rule] for every phone not matched exactly (an ejective, implosive
    or click mapped to its plain counterpart, a long phone emitted once, a split diphthong): the verifier can check
    its POSITION, never the contrast it carries. ``dropped``: the declared drops. Any unmapped phone must make the
    caller ABSTAIN: a phone is never dropped silently."""
    c = {**DEFAULTS, **(cfg or {})}
    # tokens are compared in NFC on both sides: an inventory may spell a nasal vowel as base + combining tilde while
    # the canonical phones use the precomposed letter (the same phone, a different byte string)
    _nfc = {}
    for k, v in inventory.items():
        nk = unicodedata.normalize("NFC", k)
        if nk in _nfc and _nfc[nk] != v:
            raise ValueError(
                f"map_phones: NFC collision in inventory: {nk!r} maps to both "
                f"{_nfc[nk]} and {v} (refusing silent overwrite)")
        _nfc[nk] = v
    inventory = _nfc
    inv_rev = {v: k for k, v in inventory.items()}
    ids, owner, used, unmapped, collapsed, dropped = [], [], {}, [], [], []

    def split(p):
        res, i = [], 0
        while i < len(p):
            for j in range(len(p), i, -1):
                if p[i:j] in inventory:
                    res.append(inventory[p[i:j]])
                    i = j
                    break
            else:
                return None
        return res

    for j, p in enumerate(phones):
        p = unicodedata.normalize("NFC", p)
        got, rule = None, None
        for r in c["rules"]:
            if r == "exact" and p in inventory:
                got = [inventory[p]]
            elif r == "equiv" and p in c["equiv"]:
                v = c["equiv"][p]
                v = [v] if isinstance(v, str) else list(v)
                if not v:                       # a DECLARED drop (e.g. a modifier letter segmented on its own)
                    used["equiv_drop"] = used.get("equiv_drop", 0) + 1
                    dropped.append(p)
                    rule = "dropped"
                    break
                v = [unicodedata.normalize("NFC", x) for x in v]
                got = [inventory[x] for x in v] if all(x in inventory for x in v) else None
            elif r == "unlength" and "ː" in p and p.replace("ː", "") in inventory:
                got = [inventory[p.replace("ː", "")]]
            elif r == "split" and len(p) > 1:
                got = split(p.replace("ː", "")) if "ː" in p else split(p)
            elif r == "strip_marks" and _strip_marks(p) != p:
                q = _strip_marks(p)
                got = [inventory[q]] if q in inventory else split(q)
            if got:
                rule = r
                break
            got = None
        if rule == "dropped":
            continue
        if not got:
            unmapped.append(p)
            continue
        used[rule] = used.get(rule, 0) + 1
        if rule != "exact":                     # the contrast this phone carries is not tested beyond its tokens
            collapsed.append([p, [inv_rev[g] for g in got], rule])
        ids += got
        owner += [j] * len(got)
    return {"ids": ids, "owner": owner, "rules": used, "unmapped": unmapped, "collapsed": collapsed,
            "dropped": dropped}


# ------------------------------------------------------------------ the verifier

def verify(logp, targets, blank: int, cfg: dict | None = None, n_phones: int | None = None,
           tail_frames: int = 50) -> dict:
    """Tail verdict for one clip against an already mapped target id sequence (pure).

    Returns ``{"status": MEASURED | ABSTAINED, "reason", "verdict": complete | missing | None, "p_complete",
    "p_missing_ge_m", "expected_missing", "k_hat", "L", "T", "margin_raw", "margin_per_frame", "margin_per_phone",
    "fit", "fit_full", "tail_fit"}``. ``n_phones``: the phone count when phones map to several tokens (the margin per
    phone uses it); missing counts are in TOKENS of the mapped sequence."""
    c = {**DEFAULTS, **(cfg or {})}
    lp = np.asarray(logp, dtype=np.float64)
    tg = [int(x) for x in targets]
    T, L = lp.shape[0], len(tg)
    out = {"status": MEASURED, "reason": "", "verdict": None, "L": L, "T": T}
    if L == 0:
        return {**out, "status": ABSTAINED, "reason": "empty reference: nothing to verify"}
    if T < min_frames(tg):
        return {**out, "status": ABSTAINED,
                "reason": f"audio shorter than the minimal CTC path ({T} < {min_frames(tg)} frames)"}
    f = prefix_forward(lp, tg, blank)
    pre = f["prefix"]
    post = end_posterior(pre)
    free = free_path(lp)
    best = float(pre[np.isfinite(pre)].max())
    alt = pre[:L][np.isfinite(pre[:L])]
    margin = float(pre[L] - alt.max()) if len(alt) else float("inf")
    m = int(c["min_missing"])
    k_hat = int(np.argmax(post))
    vit = viterbi_states(lp, tg, blank, k_hat)
    tail_fit = None
    if vit is not None:
        ext_ids = [blank if s < 0 else tg[s] for s in vit]
        g = lp[np.arange(T), ext_ids] - lp.max(axis=1)
        tail_fit = round(float(g[-tail_frames:].mean()), 4)
    out.update({
        "p_complete": float(post[L]),
        "p_missing_ge_m": float(post[: L - m + 1].sum()) if L - m + 1 > 0 else 0.0,
        "expected_missing": float((post * (L - np.arange(L + 1))).sum()),
        "k_hat": k_hat,
        "margin_raw": margin,
        "margin_per_frame": margin / T,
        "margin_per_phone": margin / (n_phones or L),
        "fit": (best - free) / T,
        "fit_full": (float(pre[L]) - free) / T if np.isfinite(pre[L]) else None,
        "tail_fit": tail_fit,
    })
    nb = np.flatnonzero(lp.argmax(axis=1) != blank)
    speech = int(nb[-1] - nb[0] + 1) if len(nb) else 0
    out["speech_frames"] = speech
    out["prefix_rate"] = k_hat / speech if speech else 0.0
    if c["fit_floor"] is not None and out["fit"] < c["fit_floor"]:
        out.update(status=ABSTAINED, reason=f"reference does not explain the audio (fit {out['fit']:.3f} < floor "
                                            f"{c['fit_floor']}): a wrong reference or unreadable audio")
        return out
    if c["min_rate"] is not None and out["prefix_rate"] < c["min_rate"]:
        out.update(status=ABSTAINED, reason=f"the best prefix explains the audio only by stretching ({k_hat} tokens "
                                            f"over {speech} speech frames < {c['min_rate']} per frame): a wrong "
                                            f"reference, not a truncation")
        return out
    out["verdict"] = MISSING if out["p_missing_ge_m"] >= c["p_flag"] else COMPLETE
    return out


def verify_ipa(logp, ipa: str, inventory: dict, blank: int, cfg: dict | None = None) -> dict:
    """``verify`` from the expected IPA: word-wise phones, the mapping layer, then the posterior (pure). ABSTAINED
    when a phone has no token, with the phones named."""
    ph = expected_phones(ipa, (cfg or {}).get("ipa_equiv"))
    mp = map_phones(ph, inventory, cfg)
    if mp["unmapped"]:
        return {"status": ABSTAINED, "verdict": None, "L": len(ph),
                "reason": "phones without a recogniser token: " + " ".join(sorted(set(mp["unmapped"]))),
                "mapping": mp["rules"], "unmapped": mp["unmapped"]}
    r = verify(logp, mp["ids"], blank, cfg, n_phones=len(ph))
    r["mapping"] = mp["rules"]
    r["n_phones"] = len(ph)
    return r


def evaluator(cfg: dict | None = None, upstream: list | None = None, weights_sha256: str | None = None) -> dict:
    """Identity: thresholds, mapping rules and the recogniser (``upstream`` / ``weights_sha256``) are all part of it."""
    c = {**DEFAULTS, **(cfg or {})}
    ev = {"name": NAME, "version": VERSION, "weights_sha256": weights_sha256, "config_sha256": config_sha256(c)}
    if upstream:
        ev["upstream"] = upstream
    return ev


def observe(item: str, system: str, result: dict, ev: dict, lang=None, condition=None, cluster=None) -> list:
    """stit.observation/0 records for one ``verify`` / ``verify_ipa`` result (pure): ``tail_missing_acoustic``
    (bool), ``p_complete`` and ``expected_missing`` (floats); all ABSTAINED with the same reason when abstaining."""
    k = dict(item=item, system=system, evaluator=ev, lang=lang, condition=condition, cluster=cluster)
    if result["status"] != MEASURED:
        return [make(measure=m, status=ABSTAINED, reason=result["reason"], **k)
                for m in ("tail_missing_acoustic", "p_complete", "expected_missing")]
    return [make(measure="tail_missing_acoustic", value=result["verdict"] == MISSING, **k),
            make(measure="p_complete", value=round(result["p_complete"], 6), unit="probability", **k),
            make(measure="expected_missing", value=round(result["expected_missing"], 4), unit="tokens", **k)]


# ------------------------------------------------------------------ forward-backward: edits at every position
#
# RESEARCH PROTOTYPE (docs/research/ctc-tail.md §5). With the full forward variables A[t, s] and backward variables
# Bk[t, s] over the extended sequence, the likelihood of the reference with an edit at expected position q is one
# junction sum over frames, because A[t, s] for s <= 2q depends only on the labels before q and Bk[t, s] for
# s >= 2q only on the labels from q on. Every score is exactly the ordinary CTC likelihood of the edited label
# sequence (the tests check this against a direct forward pass on the edited sequence and against a brute-force sum
# over all frame paths). A log-likelihood RATIO against the unedited reference is a sequence score, not a probability
# that the audio has a defect there.

def _ext(tg, blank):
    S = 2 * len(tg) + 1
    ext = np.array([blank if s % 2 == 0 else tg[s // 2] for s in range(S)], dtype=np.int64)
    skip = np.zeros(S, dtype=bool)
    for s in range(3, S, 2):
        skip[s] = ext[s] != ext[s - 2]
    return ext, skip


def forward_backward(logp, targets, blank: int) -> dict:
    """Full CTC forward ``A`` (T x S) and backward ``Bk`` ((T + 1) x S, row T = -inf) in log space (pure).

    ``A[t, s]``: log P(frames 0..t, in state s at t); ``Bk[t, s]``: log P(frames t..T-1 | in state s at t), both
    including the emission at t. ``full`` = log P(audio | reference); ``prefix`` as in ``prefix_forward``."""
    lp = np.asarray(logp, dtype=np.float64)
    tg = [int(x) for x in targets]
    if any(x == blank for x in tg):
        raise ValueError("targets must not contain the blank id")
    T, L = lp.shape[0], len(tg)
    ext, skip = _ext(tg, blank)
    S = len(ext)
    A = np.full((max(T, 1), S), NEG)
    Bk = np.full((T + 1, S), NEG)
    if T == 0:
        return {"A": A[:0], "Bk": Bk, "full": NEG, "prefix": np.full(L + 1, NEG), "T": 0, "L": L, "ext": ext}
    E = lp[:, ext]
    A[0, 0] = E[0, 0]
    if S > 1:
        A[0, 1] = E[0, 1]
    for t in range(1, T):
        a = A[t - 1]
        A[t] = _lse(a, _shift(a, 1), np.where(skip, _shift(a, 2), NEG)) + E[t]
    Bk[T - 1, S - 1] = E[T - 1, S - 1]
    if S > 1:
        Bk[T - 1, S - 2] = E[T - 1, S - 2]
    skip_from = np.zeros(S, dtype=bool)               # s may move to s + 2
    skip_from[:S - 2] = skip[2:]
    for t in range(T - 2, -1, -1):
        b = Bk[t + 1]
        nxt1 = np.concatenate([b[1:], [NEG]])
        nxt2 = np.concatenate([b[2:], [NEG, NEG]])
        Bk[t] = _lse(b, nxt1, np.where(skip_from, nxt2, NEG)) + E[t]
    pre = np.empty(L + 1)
    pre[0] = A[T - 1, 0]
    for k in range(1, L + 1):
        pre[k] = _lse(np.array(A[T - 1, 2 * k - 1]), np.array(A[T - 1, 2 * k]))
    return {"A": A, "Bk": Bk, "full": float(pre[L]), "prefix": pre, "T": T, "L": L, "ext": ext}


def _lse_axis0(x):
    m = np.max(x, axis=0)
    fin = np.isfinite(m)
    safe = np.where(fin, m, 0.0)
    with np.errstate(divide="ignore"):
        return np.where(fin, safe + np.log(np.exp(x - safe).sum(axis=0)), NEG)


def deletion_scores(fb: dict, targets, n: int = 1) -> np.ndarray:
    """log P(audio | reference without labels q..q+n-1) for every q = 0..L-n (pure; array of length L - n + 1).

    Junction: the path leaves the left part (the blank after label q-1, or label q-1 itself when it differs from
    label q+n) at frame t and enters label q+n at frame t + 1; deleting up to the end is the prefix likelihood."""
    A, Bk, T, L = fb["A"], fb["Bk"], fb["T"], fb["L"]
    tg = [int(x) for x in targets]
    out = np.full(max(L - n + 1, 0), NEG)
    if T == 0:
        return out
    for q in range(0, L - n + 1):
        if q + n == L:
            out[q] = fb["prefix"][q]
            continue
        r = 2 * (q + n) + 1
        terms = [A[:-1, 2 * q] + Bk[1:T, r]]
        if q > 0 and tg[q - 1] != tg[q + n]:
            terms.append(A[:-1, 2 * q - 1] + Bk[1:T, r])
        v = _lse_axis0(np.concatenate(terms)) if T > 1 else NEG
        if q == 0:                                       # the path starts directly in label n
            v = _lse(np.array(v), np.array(Bk[0, r]))
        out[q] = float(v)
    return out


def wildcard_emission(logp, blank: int, exclude=None) -> np.ndarray:
    """Per-frame log of the summed posterior of every non-blank token (minus ``exclude``'s) (pure): the emission of a
    wildcard phone, "some phone other than the expected one"."""
    lp = np.asarray(logp, dtype=np.float64)
    keep = np.ones(lp.shape[1], dtype=bool)
    keep[blank] = False
    if exclude is not None:
        keep[int(exclude)] = False
    return _lse_axis0(lp[:, keep].T)


def wildcard_scores(fb: dict, logp, targets, blank: int, mode: str = "substitute", n: int = 1) -> np.ndarray:
    """log P(audio | reference edited at q) with ``n`` wildcard phones (pure).

    ``mode="substitute"``: labels q..q+n-1 replaced by n wildcards (q = 0..L-n); for n = 1 the wildcard excludes the
    expected token, so the ratio to the reference is a segmentation-free goodness-of-pronunciation score.
    ``mode="insert"``: n wildcards inserted before label q (q = 0..L; q = L appends at the end). Wildcards are
    distinct labels (no blank needed between them or next to a neighbour). Emission: ``wildcard_emission``."""
    lp = np.asarray(logp, dtype=np.float64)
    A, Bk, T, L = fb["A"], fb["Bk"], fb["T"], fb["L"]
    tg = [int(x) for x in targets]
    if mode == "substitute":
        qs = list(range(0, L - n + 1))
        right = [2 * (q + n) for q in qs]
    elif mode == "insert":
        qs = list(range(0, L + 1))
        right = [2 * q for q in qs]
    else:
        raise ValueError(mode)
    Q = len(qs)
    if T == 0 or Q == 0:
        return np.full(Q, NEG)
    nb = wildcard_emission(lp, blank)
    if mode == "substitute" and n == 1:
        w = np.stack([wildcard_emission(lp, blank, exclude=tg[q]) for q in qs], axis=1)     # T x Q
    else:
        w = np.repeat(nb[:, None], Q, axis=1)
    pb = lp[:, blank]
    # entry into the first wildcard at frame t from the left part at t - 1 (blank 2q or label 2q - 1)
    ent = np.full((T, Q), NEG)
    for i, q in enumerate(qs):
        left = A[:-1, 2 * q] if q == 0 else _lse(A[:-1, 2 * q], A[:-1, 2 * q - 1])
        ent[1:, i] = left
        if q == 0:
            ent[0, i] = 0.0
    M = 2 * n - 1                                       # W1 b W2 b ... Wn
    X = np.full((Q, M), NEG)
    exit_ = np.full(Q, NEG)
    rb = np.array(right)
    rl = rb + 1
    has_rl = rl < Bk.shape[1]
    ends = np.array([(r == 2 * L) for r in right])     # the right part is only the final blank: may end in W
    for t in range(T):
        prev = X
        X = np.full((Q, M), NEG)
        X[:, 0] = _lse(prev[:, 0], ent[t]) + w[t]
        for m in range(1, M):
            emis = w[t] if m % 2 == 0 else pb[t]
            cands = [prev[:, m], prev[:, m - 1]]
            if m % 2 == 0:
                cands.append(prev[:, m - 2])
            X[:, m] = _lse(*cands) + emis
        if t + 1 < T:
            nxt = _lse(Bk[t + 1, rb], np.where(has_rl, Bk[t + 1, np.minimum(rl, Bk.shape[1] - 1)], NEG))
            exit_ = _lse(exit_, X[:, M - 1] + nxt)
    exit_ = _lse(exit_, np.where(ends, X[:, M - 1], NEG))
    return exit_


def edit_scan(logp, targets, blank: int, max_n: int = 3, spans=None, modes=("delete", "substitute", "insert")) -> dict:
    """Log-likelihood ratios against the unedited reference for every edit and position (pure).

    Returns ``{"full", "delete": {n: llr[q]}, "substitute": {n: llr[q]}, "insert": {n: llr[q]}, "spans": [[q, n,
    llr]], "best": {mode: [llr, q, n]}}``; ``spans`` (optional [(q, n)], e.g. whole words) adds deletions of those
    exact spans. LLR > 0: the edited sequence explains the audio better than the reference. Not a probability.
    Substitutions are scanned for n = 1 only: a run of wildcards whose emission includes the expected tokens always
    explains the audio at least as well as the reference, so its ratio is not a substitution score."""
    tg = [int(x) for x in targets]
    fb = forward_backward(logp, tg, blank)
    full = fb["full"]
    out = {"full": full, "T": fb["T"], "L": fb["L"], "best": {}}
    for mode in modes:
        d = {}
        for n in range(1, (1 if mode == "substitute" else max_n) + 1):
            if mode == "delete":
                v = deletion_scores(fb, tg, n)
            else:
                v = wildcard_scores(fb, logp, tg, blank, mode, n)
            d[n] = v - full
        out[mode] = d
        best = max(((float(v[q]), q, n) for n, v in d.items() for q in range(len(v)) if np.isfinite(v[q])),
                   default=(NEG, None, None))
        out["best"][mode] = list(best)
    if spans:
        out["spans"] = [[q, n, float(deletion_scores(fb, tg, n)[q] - full)] for q, n in spans
                        if 0 <= q and q + n <= len(tg)]
    return out


def verify_head(logp, targets, blank: int, cfg: dict | None = None, n_phones: int | None = None) -> dict:
    """The leading-side mirror of ``verify`` (pure): CTC is time-symmetric, so the prefix posterior of the reversed
    audio over the reversed reference is the posterior of the START position. ``k_hat`` counts the reference labels
    from the end that the audio holds; "missing" = the audio lacks the first labels."""
    lp = np.asarray(logp, dtype=np.float64)[::-1]
    return verify(lp, list(targets)[::-1], blank, cfg, n_phones=n_phones)
