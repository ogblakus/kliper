#!/usr/bin/env python3
"""clip: darmowy auto-clipper (yt-dlp + faster-whisper + heurystyka/LLM + OpenCV + ffmpeg)."""
import argparse, json, os, re, subprocess, sys, time, math, shutil, urllib.request
from pathlib import Path
import numpy as np

APP = Path(__file__).resolve().parent                     # .../Clipper/app
ROOT = Path(os.environ.get("CLIPPER_HOME", APP.parent))   # .../Clipper
OUT = Path(os.environ.get("CLIPPER_OUT", ROOT / "Klipy"))
WORK = Path(os.environ.get("CLIPPER_WORK", ROOT / "work"))
YUNET = APP / "models" / "yunet.onnx"
FONTS = APP / "fonts"

def log(*a): print("[clip]", *a, file=sys.stderr, flush=True)
def run(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)

# ---------------------------------------------------------------- download
CLIENTS = ["default", "tv", "web_safari", "android_vr", "ios", "mweb", "tv_embedded", "web_embedded"]
def ytdlp_extra():
    """yt-dlp cookie args from settings: cookies.txt file (preferred) or browser (default off)."""
    f = os.environ.get("CLIP_COOKIES_FILE", "").strip()
    if f and Path(f).exists(): return ["--cookies", f]
    b = os.environ.get("CLIP_COOKIES_BROWSER", "").strip()
    return ["--cookies-from-browser", b] if b else []

def _slug(t, n=50):
    import unicodedata
    t = (t or "").translate(str.maketrans("łŁøØđĐ", "lLoOdD")); t = unicodedata.normalize("NFKD", t).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Za-z0-9]+", "_", t).strip("_")[:n].strip("_")

def _folder_name(info, wdir):
    """Readable folder name: <date>_<title>__<youtubeId>. Reuses an existing folder of the same video (also the old plain-ID one)."""
    yid = info["id"]
    for c in list(wdir.glob(f"*__{yid}")) + [wdir / yid]:
        if c.is_dir(): return c.name
    t = _slug(info.get("title"))
    return f"{time.strftime('%Y-%m-%d')}_{t}__{yid}" if t else yid

def download(url, wdir, lang="auto"):
    if Path(url).exists():  # local file
        vid = re.sub(r"\W+", "_", Path(url).stem)[:40]
        d = wdir / vid; d.mkdir(parents=True, exist_ok=True)
        dst = d / "video.mp4"
        if not dst.exists(): shutil.copy(url, dst)
        return vid, d, {"title": Path(url).stem, "id": vid}
    env = dict(os.environ)
    ytdlp = [sys.executable, "-m", "yt_dlp", *ytdlp_extra()]
    info = None
    errs = []
    for clients in CLIENTS:
        ea = [] if clients == "default" else ["--extractor-args", f"youtube:player_client={clients}"]
        try:
            j = subprocess.run(ytdlp + ea + ["-J", "--no-playlist", url], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=180)
            if j.returncode: errs.append(j.stderr.strip()[-300:]); log("info fail", clients, j.stderr.strip()[-200:])
            if j.returncode == 0:
                info = json.loads(j.stdout); fmts = [f for f in info.get("formats", []) if f.get("vcodec") not in (None, "none")]
                if fmts: break
                info = None
        except Exception as e:
            log("info fail", clients, e)
    if not info:
        bot = any("Sign in" in e or "bot" in e for e in errs)
        raise SystemExit(("BOTCHECK: " if bot else "") + "yt-dlp nie mógł pobrać filmu. Ostatni błąd: " + (errs[-1] if errs else "?"))
    vid = _folder_name(info, wdir); d = wdir / vid; d.mkdir(parents=True, exist_ok=True)
    (d / "info.json").write_text(encoding="utf-8", data=json.dumps({k: info.get(k) for k in ["id","title","duration","heatmap","uploader","license","webpage_url","chapters","tags","description","language"]}, ensure_ascii=False))
    import threading
    th = threading.Thread(target=fetch_autosubs, args=(info, d, lang), daemon=True); th.start()  # in parallel with the video download
    dst = d / "video.mp4"
    if not dst.exists():
        fmt = "bv*[height<=1080][vcodec^=avc1]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/b"
        ea = [] if clients == "default" else ["--extractor-args", f"youtube:player_client={clients}"]
        log("download", url, "client", clients)
        run(ytdlp + ea + ["-f", fmt, "--merge-output-format", "mp4", "--no-playlist", "-o", str(d / "video.%(ext)s"), url], env=env)
        if not dst.exists():
            c = [p for p in d.glob("video.*") if p.suffix in (".mkv", ".webm")]
            run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(c[0]), "-c:v", "libx264", "-preset", "veryfast", "-c:a", "aac", str(dst)])
    th.join(30)
    return vid, d, info

def autosub_key(ac, lang, info_lang=""):
    """Prefer {lang}-orig, then the video's {info_lang}-orig, else the first *-orig track."""
    if not ac: return None
    req, info = (lang or "").split("-")[0], (info_lang or "").split("-")[0]
    for code in (req, info):
        if code and code != "auto" and f"{code}-orig" in ac: return f"{code}-orig"
    keys = [k for k in ac if k.endswith("-orig")] + ([info] if info and info in ac else [])
    return keys[0] if keys else None

def fetch_autosubs(info, d, lang="auto"):
    """Fast path: YouTube auto-captions (json3, word timings) in the original language -> d/autosubs.json."""
    out = d / "autosubs.json"
    if out.exists(): return
    try:
        ac = info.get("automatic_captions") or {}
        key = autosub_key(ac, lang, info.get("language") or "")
        if not key: return
        url = next((f["url"] for f in ac[key] if f.get("ext") == "json3"), None)
        if not url: return
        import urllib.request
        ev = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=25).read().decode("utf-8")).get("events", [])
        words = []
        for e in ev:
            t0 = e.get("tStartMs", 0) / 1000; segs = [x for x in e.get("segs") or [] if x.get("utf8", "").strip()]
            for i, x in enumerate(segs):
                s0 = t0 + x.get("tOffsetMs", 0) / 1000
                for k, w in enumerate(x["utf8"].split()): words.append({"w": w, "s": round(s0 + 0.01 * k, 3), "e": 0, "p": 0.5})
            if words: words[-1]["e"] = t0 + (e.get("dDurationMs") or 0) / 1000
        for i, w in enumerate(words):
            nx = words[i + 1]["s"] if i + 1 < len(words) else w["s"] + 0.5
            est = w["s"] + 0.12 + 0.065 * len(w["w"])  # YouTube gives only word starts: estimate the end so pauses stay visible
            w["e"] = round(max(w["s"] + 0.05, min(nx - 0.02, est, w["e"] or est)), 3)
        if len(words) > 50:
            out.write_text(json.dumps({"language": key.split("-")[0], "words": words}, ensure_ascii=False), encoding="utf-8"); log(f"autosubs {key} words={len(words)}")
    except Exception as e:
        log("autosubs unavailable:", e)

# ---------------------------------------------------------------- transcribe
def _cuda_dlls():
    """Windows: make pip-installed NVIDIA cuBLAS/cuDNN DLLs visible to ctranslate2."""
    if os.name != "nt": return
    import site
    for sp in site.getsitepackages():
        for bdir in Path(sp).glob("nvidia/*/bin"):
            try: os.add_dll_directory(str(bdir))
            except OSError: pass
            os.environ["PATH"] = str(bdir) + os.pathsep + os.environ.get("PATH", "")

_WM = {}
def load_whisper(model_name):
    if model_name in _WM: return _WM[model_name]
    from faster_whisper import WhisperModel
    dev = os.environ.get("CLIP_DEVICE", "auto"); m = None
    if dev in ("auto", "cuda"):
        try:
            _cuda_dlls(); import ctranslate2
            if ctranslate2.get_cuda_device_count() > 0:
                m = WhisperModel(model_name, device="cuda", compute_type="float16"); m._gpu = True
                log("whisper on GPU (CUDA float16)")
        except Exception as e:
            log("GPU unavailable, using CPU:", e); m = None
    if m is None:
        m = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=max(2, (os.cpu_count() or 4) - 1)); m._gpu = False  # leave 1 core for the system
    _WM[model_name] = m; return m

def _drop_loops(ws):
    """Whisper hallucination: the same word repeated 4+ times in a row ("ktop ktop ktop ...") -> drop the whole run."""
    out, i = [], 0
    while i < len(ws):
        j = i
        k = re.sub(r"[^\w]", "", ws[i]["w"].lower())
        while j + 1 < len(ws) and re.sub(r"[^\w]", "", ws[j + 1]["w"].lower()) == k: j += 1
        if j - i + 1 >= 4: i = j + 1; continue
        out += ws[i:j + 1]; i = j + 1
    return out

def _drop_repeat_segs(segs):
    """Drop a segment that repeats the previous segment verbatim (hallucination loop)."""
    out, prev = [], ""
    for s in segs:
        t = re.sub(r"\s+", " ", (getattr(s, "text", "") or "")).strip().lower()
        if t and t == prev: continue
        if t: prev = t
        out.append(s)
    return out

def _drop_phrase_loops(ws):
    """Drop a multi-word phrase said 3+ times in a row. Cached transcripts have no segment breaks."""
    ws = _drop_loops(ws)
    if len(ws) < 6: return ws
    toks = [re.sub(r"[^\w]", "", w["w"].lower()) for w in ws]
    drop = [False] * len(ws); i = 0
    while i < len(ws):
        found = False
        for n in range(2, 7):
            if i + 3 * n > len(ws): continue
            gram = toks[i:i + n]
            if not any(gram) or toks[i:i + 3 * n] != gram * 3: continue
            j = i + 3 * n
            while j + n <= len(ws) and toks[j:j + n] == gram: j += n
            for k in range(i, j): drop[k] = True
            i = j; found = True; break
        if not found: i += 1
    return [w for w, d in zip(ws, drop) if not d]

def _words(segs, offset):
    segs = _drop_repeat_segs(segs)
    return _drop_phrase_loops([{"w": w.word.strip(), "s": round(w.start + offset, 3), "e": round(w.end + offset, 3), "p": round(w.probability, 3)}
            for s in segs for w in (s.words or []) if w.word.strip()])

def _run_whisper(m, audio, lang, beam, prompt, offset=0.0):
    # condition_on_previous_text=False stops the loop feeding itself. compression_ratio_threshold
    # (2.4) and no_speech_threshold (0.6) are the library defaults and already fail compressed or
    # silent segments. hallucination_silence_threshold drops end-card silence that still emits text.
    kw = dict(language=None if lang == "auto" else lang, word_timestamps=True, vad_filter=True, beam_size=beam,
              initial_prompt=prompt or None, condition_on_previous_text=False, hallucination_silence_threshold=2.0)
    words = None
    # batched pipeline is ~2x faster but faster-whisper 1.2 often returns words for only a few segments -> verify, else fall back
    if os.environ.get("CLIP_BATCHED", "1" if m._gpu else "0") == "1" and len(audio) > 16000 * 40:
        try:
            from faster_whisper import BatchedInferencePipeline
            segs, inf = BatchedInferencePipeline(m).transcribe(audio, batch_size=16 if m._gpu else 8, **kw); segs = list(segs)
            words = _words(segs, offset); ntxt = sum(len(s.text.split()) for s in segs)
            if len(words) < 0.8 * ntxt: log(f"batched: words missing ({len(words)}/{ntxt}), falling back"); words = None
        except Exception as e: log("batched unavailable:", e); words = None
    if words is None: segs, inf = m.transcribe(audio, **kw); words = _words(segs, offset)
    return words, inf.language

def _ensure_wav(d):
    wav = d / "audio16k.wav"
    if not wav.exists() or wav.stat().st_size < 1000:
        tmp = d / "audio16k.part.wav"
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(d / "video.mp4"), "-vn", "-ac", "1", "-ar", "16000", str(tmp)])
        tmp.replace(wav)
    return wav

def _audio(d):
    wav = _ensure_wav(d)
    import wave
    with wave.open(str(wav)) as f:
        return np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(np.float32) / 32768

def transcribe(d, lang, model_name, prompt=None, beam=5, regions=None):
    """Full transcription, or (regions=[(s,e),...]) only those parts, merged into coarse words from YouTube subtitles."""
    tj = d / f"transcript_{model_name}.json"
    if tj.exists():
        c = json.loads(tj.read_text(encoding="utf-8")); c["words"] = _drop_phrase_loops(c["words"])
        if not c.get("regions") or regions is None or all(any(a >= x - 1 and b <= y + 1 for x, y in c["regions"]) for a, b in regions): return c
    log(f"transcribe model={model_name} lang={lang} beam={beam} " + (f"regions={len(regions)} ({sum(b-a for a,b in regions)/60:.1f} min)" if regions else "full"))
    audio = _audio(d); m = load_whisper(model_name)
    if not regions:
        words, L = _run_whisper(m, audio, lang, beam, prompt)
        res = {"language": L, "words": words}
    else:
        base = json.loads((d / "autosubs.json").read_text(encoding="utf-8")); L = base["language"] if lang == "auto" else lang
        fine = []
        for a, b in regions:
            w, _ = _run_whisper(m, audio[int(a * 16000): int(b * 16000)], L, beam, prompt, offset=a)
            fine += [x for x in w if a + 0.3 <= x["s"] <= b - 0.3]  # drop cut words at region edges
        cov = lambda t: any(a + 0.3 <= t <= b - 0.3 for a, b in regions)
        res = {"language": L, "regions": regions, "words": sorted([x for x in base["words"] if not cov(x["s"])] + fine, key=lambda x: x["s"])}
    tj.write_text(encoding="utf-8", data=json.dumps(res, ensure_ascii=False))
    return res

def candidate_regions(d, words, lang, heat, n, dmin, dmax, pad=8.0):
    """Pick ~2n best windows on coarse (YouTube) words, return merged padded regions to re-transcribe."""
    loud, hop = loudness_curve(d)
    ms = find_moments(words, lang, loud, hop, heat, n + 3, dmin, dmax)
    R = sorted((max(0, m["start"] - pad), m["end"] + pad) for m in ms); out = []
    for a, b in R:
        if out and a <= out[-1][1] + 2: out[-1] = (out[-1][0], max(out[-1][1], b))
        else: out.append((a, b))
    return [(round(a, 2), round(b, 2)) for a, b in out]

def loudness_curve(d, hop=0.5):
    wav = _ensure_wav(d)
    import wave
    with wave.open(str(wav)) as f:
        x = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    n = int(16000 * hop); k = len(x) // n
    rms = np.sqrt((x[:k*n].reshape(k, n) ** 2).mean(1) + 1e-9)
    db = 20 * np.log10(rms)
    return (db - np.median(db)) / (db.std() + 1e-6), hop

# ---------------------------------------------------------------- moment finding
HOOK = {
 "en": "why how what secret truth mistake never always nobody everyone imagine biggest worst best actually crazy insane problem wrong stop most important reason here's listen realized changed shocking surprising truth lie money million billion die dead love hate fear afraid",
 "pl": "dlaczego jak co sekret prawda błąd nigdy zawsze nikt każdy wyobraź największy najgorszy najlepszy naprawdę szalone problem źle stop najważniejsze powód słuchaj zrozumiałem zmieniło szok kłamstwo pieniądze milion miliard śmierć kocham nienawidzę strach boję",
}
EMO = {
 "en": "amazing incredible terrible horrible love hate scared angry funny laugh cried shocked unbelievable wow huge massive powerful beautiful painful hard fail failed success win lost",
 "pl": "niesamowite niewiarygodne straszne okropne kocham nienawidzę przerażony wściekły śmieszne płakałem szok wow ogromne potężne piękne bolesne trudne porażka sukces wygrałem straciłem kurde",
}
WEAK_START = {"and","but","so","because","or","also","then","which","that","i","um","uh","yeah","like",
              "i","a","ale","więc","bo","że","no","to","też","który","która","czyli","eee","yyy"}
STOP = set("the a an and or but so to of in on at for with is are was were be been it this that i you we they he she my your our their not do did have has had just like yeah um uh me him her them as from by what when there here can will would about if all one get got know think really very".split()) | \
       set("i w na z że to się nie jest jak do co ale o a tak po za od dla czy jest być są był była mi mnie ja ty my oni ona on go jej ich tego tym ten ta te no też już tylko bardzo może więc bo".split())

EXTRA_STOP = set("then those there's there these they're that's what's it's i've i'm don't didn't going gonna because about would could should which where while every something thing things people really actually right yeah okay jest żeby jakby właśnie wtedy który która które tutaj teraz bardzo jeszcze wszystko trochę mówi".split())
_LEAD = STOP | EXTRA_STOP | WEAK_START
_CONJ = {"aby", "że", "ze", "and", "that", "but", "or", "nor", "because", "which", "oraz", "albo"}
# Fillers/articles/conjunctions that are not the start of a sentence. Pronouns and
# question words (What, He, co, jak…) stay, so a title is not cut mid-thought.
_LEAD_FILL = {
    "um", "uh", "erm", "hmm", "mm", "uhh", "umm", "like", "yeah", "yep", "well", "ok", "okay",
    "eee", "yyy", "ehm",
    "the", "an", "a",
    "and", "but", "or", "so",
    "ale", "więc", "bo", "że", "ze", "aby", "oraz", "albo",
}
# Stripped from the end after punctuation is gone, repeatedly (PL + EN).
# A title that ends on one of these is unfinished. Polish and English function words,
# plus auxiliaries that point at a word that never arrived ("będzie", "is", "will").
_TRAIL = _CONJ | {
    "i", "a", "ale", "że", "ze", "jednak", "więc", "bo", "aby", "oraz", "albo", "czyli",
    "and", "but", "so", "that", "because", "or", "nor", "which", "while", "although", "though",
    "um", "uh", "like", "yeah", "just", "also", "then", "eee", "yyy", "to", "if", "no",
    "tym", "tego", "tej", "ten", "ta", "te", "się", "sie", "jest", "są", "sa", "będzie", "bedzie",
    "który", "ktory", "która", "ktora", "które", "ktore", "gdzie", "czy", "jak", "na", "w", "z",
    "do", "od", "po", "za", "dla", "o", "u", "ku", "we", "ze", "co",
    "the", "an", "of", "is", "will", "one", "as", "with", "for", "from", "at", "in", "on",
    "into", "than", "this", "it", "be", "are", "was", "were", "been", "by", "or",
}
# Verbs that mean nothing once their complement was cut off ("równało się tym").
_HOLLOW = {"równało", "rownalo", "równał", "rownal", "równa", "znaczyło", "oznacza", "oznaczało", "polegało", "polega"}
TITLE_MAX = 70
_CLIP_FILE = re.compile(r"^clip_\d+\.", re.I)
_SENT_END = re.compile(r"[.!?…][\"'”»)\]]*$")
# Promo / end-card / URL. A window that matches is rejected, not merely scored down.
PROMO = re.compile(
    r"follow\s+(?:me|us)|subscri\w*|subskry\w*|obserwuj\w*|"
    r"link\s+in\s+(?:the\s+)?description|link\s+w\s+opisie|"
    r"zostaw\w*\s+(?:lajk\w*|łapk\w*|sub\w*)|"
    r"kod\s+rabatow\w*|(?:promo|discount)\s+code|sponsor\w*|"
    r"on\s+instagram\w*|na\s+instagram\w*|on\s+tiktok|na\s+tiktok\w*|"
    r"on\s+facebook\w*|na\s+facebook\w*|"
    r"@[\w.]{3,}|\bwww\b|\bhttps?\b|https?://|"
    r"\.(?:com|pl|net|org|gg|youtube)\b|youtube\.com",
    re.I)
MIN_RAW = -2.0  # below this (about 3/10) a window is not used to fill the requested clip count

# Years, prices, percents and times are speech. A dot only makes a token junk when it is
# not a decimal (www.kondy.pl, .ploplesy). $200K / 1.5 / 3:45 / 10% stay.
_NUMBER = re.compile(r"^[\$€£¥]?\d+(?:[.,:]\d+)*%?(?:[kmb])?$", re.I)

def _script(c):
    o = ord(c)
    if c.isascii() or 0x00C0 <= o <= 0x024F: return "lat"
    if 0x0400 <= o <= 0x052F: return "cyr"
    return "other"

def _junk_token(w):
    """Domains, URLs, @handles and mixed Latin/Cyrillic tokens. Numbers are kept."""
    raw = (w or "").strip().strip("\"'“”„«»()[]")
    if not raw: return True
    body = re.sub(r"[.!?…,;:]+$", "", raw).lstrip("-–—")
    if not body: return True
    if "@" in body: return True
    low = re.sub(r"[^\w]", "", body.lower())
    if low in {"www", "http", "https", "com", "youtube"} or re.search(r"https?://|www\.", body, re.I):
        return True
    if _NUMBER.fullmatch(body): return False
    if "." in body or "/" in body: return True  # domain, path, .ploplesy — not a decimal
    letters = [c for c in body if c.isalpha()]
    if not letters and not any(c.isdigit() for c in body): return True  # emoji, bare punctuation
    kinds = {_script(c) for c in letters}
    if "lat" in kinds and "cyr" in kinds: return True
    return False

def _median_wps(words, bucket=20.0):
    if not words: return 2.0
    counts = {}
    for w in words: b = int(w["s"] // bucket); counts[b] = counts.get(b, 0) + 1
    rates = sorted(c / bucket for c in counts.values())
    return rates[len(rates) // 2] if rates else 2.0

def _repetitive(toks):
    """Same phrase three times and covering most of the window, or very few unique words."""
    n = len(toks)
    if n >= 8 and len(set(toks)) / n < 0.4: return True
    for k in range(2, 6):
        if k * 3 > n: break
        i = 0
        while i + k * 3 <= n:
            g = toks[i:i + k]
            if any(g) and toks[i:i + k * 3] == g * 3:
                j = i + k * 3
                while j + k <= n and toks[j:j + k] == g: j += k
                if (j - i) / n >= 0.4: return True
            i += 1
    return False

def _sent_punct(text):
    return bool(_SENT_END.search((text or "").strip()))

def sentences(words):
    """Split on punctuation, a capitalized segment start, or a real pause.

    hard_end / hard_start mark punctuation boundaries. A pause or a segment start
    is only a soft edge: find_moments grows the window back to punctuation when
    the preset length still allows it.
    """
    if not words:
        return []
    groups = []
    cur = []
    for i, w in enumerate(words):
        cur.append(i)
        if i + 1 >= len(words):
            groups.append((cur, "punct" if _sent_punct(w["w"]) else "end"))
            break
        gap = words[i + 1]["s"] - w["e"]
        nxt = words[i + 1]["w"].strip().lstrip("\"'“”„«»(")
        punct = _sent_punct(w["w"])
        cap = bool(nxt[:1].isupper())
        if punct or gap > 0.8 or (cap and gap >= 0.45) or (len(cur) > 60 and gap > 0.35):
            reason = "punct" if punct else ("seg" if cap and gap >= 0.45 else "gap")
            groups.append((cur, reason))
            cur = []
    res = []
    for idxs, reason in groups:
        i1 = idxs[-1]
        text = " ".join(words[j]["w"] for j in idxs)
        hard_end = _sent_punct(words[i1]["w"]) or _sent_punct(text)
        res.append({
            "i0": idxs[0], "i1": i1, "s": words[idxs[0]]["s"], "e": words[i1]["e"],
            "end_ok": hard_end or reason in ("seg", "gap", "end"), "hard_end": hard_end,
            "text": text,
        })
    for k, x in enumerate(res):
        x["hard_start"] = k == 0 or res[k - 1]["hard_end"]
        x["start_ok"] = k == 0 or res[k - 1]["end_ok"]
    return res

def norm(t): return re.sub(r"[^\wąćęłńóśźż']", "", t.lower())

def score_window(sents, a, b, words, lang, loud, hop, heat, dur_total, rate=None):
    L = "pl" if lang == "pl" else "en"
    hook_set, emo_set = set(HOOK[L].split()) | set(HOOK["en"].split()), set(EMO[L].split())
    first = sents[a]; s, e = first["s"], sents[b]["e"]; D = e - s
    toks = [norm(words[j]["w"]) for j in range(first["i0"], sents[b]["i1"] + 1)]
    ftoks = [norm(words[j]["w"]) for j in range(first["i0"], first["i1"] + 1)]
    sc, why = 0.0, []
    bare = [t for t in toks if t]
    win = " ".join(sents[k]["text"] for k in range(a, b + 1))
    if D >= 12:
        wps = len(bare) / D; med = _median_wps(words) if rate is None else rate
        if wps < 1.0 or wps < 0.4 * med: return -99.0, ["sparse"]  # not enough speech to be a clip
    if _repetitive(bare): return -99.0, ["loop"]
    if PROMO.search(win): return -99.0, ["promo"]
    h = sum(t in hook_set for t in ftoks) + 1.5 * first["text"].strip().endswith("?") + 0.8 * any(t.isdigit() for t in ftoks)
    h += 0.6 * any(t in ("you", "your", "ty", "ciebie", "twój", "wy") for t in ftoks)
    sc += min(h, 4) * 1.2; why.append(f"hook={h:.1f}")
    if ftoks and ftoks[0] in WEAK_START: sc -= 1.5; why.append("weak_start")
    if len(ftoks) < 3 or len(ftoks) > 35: sc -= 0.7
    emo = sum(t in emo_set or t in hook_set for t in toks) / max(len(toks), 1) * 30
    sc += min(emo, 3); why.append(f"emo={emo:.1f}")
    q = sum(sents[k]["text"].strip().endswith("?") for k in range(a, b + 1)); ex = sum(sents[k]["text"].strip().endswith("!") for k in range(a, b + 1))
    sc += min(q, 2) * 0.4 + min(ex, 3) * 0.4
    wps = len(toks) / D; sc += max(0, min(wps - 2.0, 1.5)); why.append(f"wps={wps:.1f}")
    if not re.search(r"[.!?…]$", sents[b]["text"]): sc -= 1.0; why.append("no_end")
    nxt = sents[b]["i1"] + 1
    if nxt < len(words) and words[nxt]["s"] - words[sents[b]["i1"]]["e"] < 0.25: sc -= 0.8; why.append("tight_end")
    lz = loud[int(s / hop): int(e / hop) + 1]
    if len(lz): lv = float(np.percentile(lz, 90)); sc += max(-1, min(lv, 2)) * 0.6; why.append(f"loud={lv:.1f}")
    if heat:
        hv = [x["value"] for x in heat if x["end_time"] > s and x["start_time"] < e]
        if hv:
            # Replay heat used to add up to +6, and every kept clip sits in a hot
            # region, so the 1–10 map clamped them all to 10. Keep a small nudge
            # above this video's own typical level.
            local = float(np.mean(hv))
            base = float(np.median([x["value"] for x in heat]))
            sc += float(max(-0.8, min((local - base) * 2.5, 1.5)))
            why.append(f"heat={local:.2f}")
    sc += -abs(D - 38) / 40  # prefer ~30-45s
    if s < 8: sc -= 0.5  # intro (opening seconds)
    return sc, why

def clip_bounds(words, i0, i1, head=0.15, tail=0.4):
    """Start just before word i0 (never inside previous word), end 0.3-0.5s after word i1 but never into word i1+1."""
    s = words[i0]["s"] - head
    if i0 > 0: s = max(s, min(words[i0-1]["e"], words[i0]["s"]))
    e = words[i1]["e"] + tail
    if i1 + 1 < len(words): e = min(e, words[i1+1]["s"] - 0.08)
    e = max(e, words[i1]["e"] + 0.05)
    return round(max(0, min(s, words[i0]["s"])), 3), round(e, 3)

def snap_bounds(words, s, e):
    """For manual nudges: never start or end inside a word."""
    for w in words:
        if w["s"] < s < w["e"]: s = w["s"]
        if w["s"] < e < w["e"]: e = w["e"] + 0.1
    inside = [i for i, w in enumerate(words) if w["s"] >= s - 0.01 and w["e"] <= e + 0.01]
    if inside:
        cs, ce = clip_bounds(words, inside[0], inside[-1])
        s = min(s, cs) if s > words[inside[0]]["s"] - 0.3 else s
        e = max(e, words[inside[-1]]["e"] + 0.05)
        if inside[-1] + 1 < len(words): e = min(e, max(words[inside[-1]+1]["s"] - 0.05, words[inside[-1]]["e"] + 0.05))
    return round(max(0, s), 3), round(e, 3)

def apply_edits(words, edits):
    """edits: {"<start_time>": {"w": text, "del": bool}} -> caption words."""
    if not edits: return words
    out = []
    for w in words:
        ed = edits.get(f"{w['s']:.3f}")
        if ed:
            if ed.get("del") or not ed.get("w", "").strip(): continue
            w = dict(w, w=ed["w"].strip())
        out.append(w)
    return out

def clip_rating(sc):
    """Absolute map of one raw score. 10 needs a clearly strong raw, not a hot window."""
    return int(max(1, min(10, round(4.8 + 0.32 * float(sc)))))

def rate_batch(raws):
    """1–10 for the clips of one video: absolute quality, then spread by rank.

    A weak raw score cannot become 10 by being the least-bad of a hot video,
    and mixed raw scores do not collapse to the same integer.
    """
    raws = [float(x) for x in raws]
    n = len(raws)
    if not n:
        return []
    def absolute(s):
        return max(1.0, min(10.0, 4.8 + 0.32 * s))
    if n == 1 or max(raws) - min(raws) < 0.6:
        return [int(max(1, min(10, round(absolute(s))))) for s in raws]
    lo, hi = min(raws), max(raws)
    span = hi - lo
    best = absolute(hi)
    if hi < 8:
        best = min(best, 7.4)
    elif hi < 12:
        best = min(best, 9.2)
    else:
        best = max(best, 9.6)
    spread = min(4.0, 0.9 * span)
    out = []
    for s in raws:
        rel = (s - lo) / span
        target = best - (1 - rel) * spread
        target = min(target, absolute(s) + 1.0)
        if s < 8:
            target = min(target, 8.4)
        if s < 3:
            target = min(target, 6.4)
        if s < 0:
            target = min(target, 5.2)
        out.append(int(max(1, min(10, round(target)))))
    return out

def _stub_sentence(sents, i):
    """A pause-split scrap ('What', 'He'), not a sentence that can open its own clip."""
    nwords = sents[i]["i1"] - sents[i]["i0"] + 1
    return nwords <= 5 and (sents[i]["e"] - sents[i]["s"]) <= 3.2

def _fit_sentence_window(sents, a, b, dmin, dmax, use_hard=True):
    """Nudge edges onto a sentence boundary. Never drop a window that already fits min/max.

    Only a short leading scrap is pulled in, so a clip still starts at "What".
    A full neighbouring sentence is left alone: swallowing it is what made five
    requested clips collapse into two or three overlapping ones.
    """
    def dur(i, j):
        return sents[j]["e"] - sents[i]["s"]
    def one(i):
        return sents[i]["e"] - sents[i]["s"]
    orig = (a, b)
    orig_ok = dmin <= dur(a, b) <= dmax
    if dur(a, b) > dmax:
        return None
    aa, bb = a, b
    if use_hard:
        while aa > 0 and not sents[aa]["hard_start"] and _stub_sentence(sents, aa - 1) and dur(aa - 1, bb) <= dmax:
            aa -= 1
        # A window that already ends a sentence and is long enough stays put.
        # Pulling in the next short fragment (an outro, a promo) must not replace it.
        if dur(aa, bb) < dmin or not sents[bb]["end_ok"]:
            while bb + 1 < len(sents) and not sents[bb]["hard_end"] and one(bb + 1) < dmin and dur(aa, bb + 1) <= dmax:
                if dur(aa, bb) >= dmin and sents[bb]["end_ok"]:
                    break
                bb += 1
    if dur(aa, bb) < dmin:
        # A breath under ~3.5s is still this answer. Polish speech (and Polish
        # autosubs) pause longer than 1.5s between short clauses, and refusing
        # to join them left only the two sentences that were already long enough.
        # A neighbour that can be its own clip is not swallowed.
        while bb + 1 < len(sents) and dur(aa, bb) < dmin and dur(aa, bb + 1) <= dmax:
            if one(bb + 1) >= dmin or sents[bb + 1]["s"] - sents[bb]["e"] > 3.5:
                break
            bb += 1
        while aa > 0 and dur(aa, bb) < dmin and dur(aa - 1, bb) <= dmax:
            if one(aa - 1) >= dmin or sents[aa]["s"] - sents[aa - 1]["e"] > 3.5:
                break
            aa -= 1
    if dmin <= dur(aa, bb) <= dmax:
        return aa, bb
    if orig_ok:
        return orig
    return None

def _plain_title(parts):
    """Last-resort line when a non-junk window has no polished sentence. Still never promo."""
    speech = clean_speech(" ".join(p for p in parts if p))
    if not speech or PROMO.search(speech):
        return ""
    words = [w for w in speech.split() if not _is_lead_fill(w)]
    _strip_trail(words)
    phrase = _shorten_phrase(" ".join(words))
    bits = [w for w in phrase.split() if w]
    _strip_trail(bits)
    if bits:
        bits[-1] = re.sub(r"[,;:]+$", "", bits[-1])
    phrase = " ".join(b for b in bits if b).strip()
    if len(phrase) < 15 or len(bits) < 3 or PROMO.search(phrase):
        return ""
    if phrase.lower().strip(" .") in {"best spoken moment", "najlepszy moment filmu"}:
        return ""
    return _cap_first(phrase)

def find_moments(words, lang, loud, hop, heat, n, dmin=20, dmax=60, regions=None):
    sents = sentences(words)
    if not sents:
        return []
    dur_total = words[-1]["e"]; rate = _median_wps(words)
    use_hard = any(s["hard_end"] for s in sents)
    inreg = lambda s, e: not regions or any(s >= a + 0.3 and e <= b - 0.3 for a, b in regions)
    cands, seen = [], set()
    for a in range(len(sents)):
        for b in range(a, len(sents)):
            raw_d = sents[b]["e"] - sents[a]["s"]
            if raw_d > dmax:
                break
            fit = _fit_sentence_window(sents, a, b, dmin, dmax, use_hard)
            raw_span = (a, b) if dmin <= raw_d <= dmax else None

            def _add(span):
                if not span or not inreg(sents[span[0]]["s"], sents[span[1]]["e"]):
                    return "skip"
                if span in seen:
                    return "seen"
                seen.add(span)
                sc, why = score_window(sents, span[0], span[1], words, lang, loud, hop, heat, dur_total, rate)
                cands.append((sc, span[0], span[1], why))
                return sc

            # Snap first. A mid-sentence slice is kept only when the snap is missing or junk,
            # so it cannot outrank the full sentence or delete a good window.
            sc_fit = _add(fit)
            if raw_span and raw_span != fit and sc_fit != "seen" and (sc_fit == "skip" or (isinstance(sc_fit, float) and sc_fit <= -50)):
                _add(raw_span)
    cands.sort(key=lambda c: -c[0])
    titles = {}

    def _title_for(a2, b2, parts):
        key = (a2, b2)
        if key not in titles:
            titles[key] = clip_title(parts, lang) or _plain_title(parts)
        return titles[key]

    def _hits(s, e, into):
        # Speech that actually overlaps. The old rule demanded a 1s gap, so the
        # next clip was dropped whenever the pause was only a fraction of a second.
        return any(not (e <= p["ss"] + 0.05 or s >= p["ee"] - 0.05) for p in into)

    def _place(bs, be, into, ss, ee):
        for p in into:
            if be <= p["start"] + 0.02 or bs >= p["end"] - 0.02:
                continue
            if ee <= p["ss"] + 0.08:
                be = min(be, p["start"])
            elif ss >= p["ee"] - 0.08:
                bs = max(bs, p["end"])
            else:
                return None
        if be - bs < 1:
            return None
        return round(max(0, bs), 3), round(be, 3)

    def _take(c, fill, into):
        sc, a2, b2, why = c
        if sc <= -50:
            return False, (why[0] if why else "junk")
        if not fill and sc < MIN_RAW:
            return False, "threshold"
        s, e = sents[a2]["s"], sents[b2]["e"]
        if _hits(s, e, into):
            return False, "overlap"
        parts = [clean_speech(sents[k]["text"]) for k in range(a2, b2 + 1)]
        parts = [p for p in parts if p]
        if not parts:
            return False, "no-speech"
        title = _title_for(a2, b2, parts)
        if not title:
            return False, "no-title"
        bs, be = clip_bounds(words, sents[a2]["i0"], sents[b2]["i1"])
        placed = _place(bs, be, into, s, e)
        if not placed:
            return False, "overlap"
        bs, be = placed
        into.append({"start": bs, "end": be, "score": clip_rating(sc), "score_raw": round(sc, 2),
                     "why": why, "hook": parts[0], "text": clean_speech(" ".join(parts)), "sents": parts,
                     "title": title, "ss": s, "ee": e, "a": a2, "b": b2})
        return True, ""

    def _pack(order, fill, into):
        for c in order:
            if len(into) >= n:
                break
            if any(p["a"] == c[1] and p["b"] == c[2] for p in into):
                continue
            _take(c, fill, into)
        return into

    picked = _pack(cands, False, [])
    if len(picked) < n:
        # Weaker windows fill the gaps. Junk (promo, loop, sparse) stays out.
        _pack(cands, True, picked)
    # One long window can sit on top of two clips that do not touch each other.
    # Split it only when that raises the count. Higher scores stay if they are not the blocker.
    guard = 0
    while len(picked) < n and guard < n:
        guard += 1
        split = False
        for i in sorted(range(len(picked)), key=lambda i: picked[i]["ss"] - picked[i]["ee"]):
            blocker = picked[i]
            base = [q for j, q in enumerate(picked) if j != i]
            added = 0
            for c in cands:
                if c[0] <= -50 or len(base) >= n:
                    continue
                s, e = sents[c[1]]["s"], sents[c[2]]["e"]
                if e <= blocker["ss"] + 0.05 or s >= blocker["ee"] - 0.05:
                    continue
                if any(p["a"] == c[1] and p["b"] == c[2] for p in base):
                    continue
                ok, _reason = _take(c, True, base)
                if ok:
                    added += 1
            if added >= 2 and len(base) > len(picked):
                picked = base
                split = True
                break
        if not split:
            break
    picked_keys = {(p["a"], p["b"]) for p in picked}
    for c in cands:
        a2, b2 = c[1], c[2]
        if (a2, b2) in picked_keys:
            continue
        sc, why = c[0], c[3]
        s, e = sents[a2]["s"], sents[b2]["e"]
        if sc <= -50:
            reason = why[0] if why else "junk"
        elif _hits(s, e, picked):
            reason = "overlap"
        elif len(picked) >= n:
            reason = "cap"
        else:
            parts = [clean_speech(sents[k]["text"]) for k in range(a2, b2 + 1)]
            parts = [p for p in parts if p]
            reason = "no-title" if not parts or not _title_for(a2, b2, parts) else "left-out"
        log(f"drop {s:.1f}-{e:.1f} raw={sc:.2f} {reason} | {sents[a2]['text'][:48]}")
    for m in picked:
        m.pop("ss", None); m.pop("ee", None); m.pop("a", None); m.pop("b", None)
    picked.sort(key=lambda m: -m["score_raw"])
    for m, r in zip(picked, rate_batch([m["score_raw"] for m in picked])):
        m["score"] = r
    return picked

def _cap_first(s):
    return (s[:1].upper() + s[1:]) if s else s

def sent_strength(text, lang):
    """Same hook/emotion cues as score_window, plus a bonus for a finished sentence."""
    L = "pl" if lang == "pl" else "en"
    hook_set, emo_set = set(HOOK[L].split()) | set(HOOK["en"].split()), set(EMO[L].split())
    raw = re.sub(r"\s+", " ", text or "").strip(" \"'“”„«»")
    toks = [norm(w) for w in raw.split() if norm(w)]
    if not toks: return -99.0
    h = sum(t in hook_set for t in toks) + 1.5 * raw.endswith("?") + 0.8 * any(any(c.isdigit() for c in t) for t in toks)
    h += 0.6 * any(t in ("you", "your", "ty", "ciebie", "twój", "twoj", "wy") for t in toks)
    emo = sum(t in emo_set or t in hook_set for t in toks) / max(len(toks), 1) * 30
    sc = min(h, 4) * 1.2 + min(emo, 3)
    if re.search(r"[.!?…]$", raw): sc += 1.5
    if toks[0] in WEAK_START: sc -= 1.5
    content = [t for t in toks if t not in _LEAD and len(t) > 2]
    if len(toks) < 3 or len(content) < 2: sc -= 4
    if PROMO.search(raw): sc -= 3
    return sc

def _title_ok(t):
    if not t: return False
    if t.lower().strip(" .") in {"best spoken moment", "najlepszy moment filmu"}: return False
    if re.search(r"[,;:]\s*$", t): return False
    last = norm(t.split()[-1])
    if last in _TRAIL and not (last == "one" and len(t.split()) >= 2 and t.split()[-2][:1].isupper()):
        return False
    if PROMO.search(t): return False
    return True

def _is_lead_fill(w):
    """True for a filler, article or dangling conjunction. Keeps What / He / I."""
    raw = (w or "").strip().strip("\"'“”„«»()[]").strip(".,;:!?…")
    if not raw:
        return True
    b = norm(raw)
    if not b:
        return True
    if b == "i" and raw[:1] not in ("I", "İ"):
        return True  # Polish "i", not the English pronoun
    return b in _LEAD_FILL

def _strip_trail(words):
    while words and norm(words[-1]) in _TRAIL:
        if norm(words[-1]) == "one" and len(words) >= 2 and words[-2][:1].isupper():
            break  # "Allegro One", not the dangling English "one"
        words.pop()
    return words

def _shorten_phrase(phrase, limit=TITLE_MAX):
    """Cut on a clause boundary when there is one, otherwise on a word. Never mid-word."""
    phrase = (phrase or "").strip()
    if len(phrase) <= limit:
        return phrase
    head = phrase[:limit]
    if limit < len(phrase) and not phrase[limit].isspace():
        sp = head.rfind(" ")
        head = head[:sp] if sp > 0 else ""
    head = head.rstrip()
    cut = -1
    for sep in (", ", "; ", " and ", " but ", " because ", " or ", " i ", " ale ", " że ", " bo "):
        cut = max(cut, head.rfind(sep))
    if cut >= 40:
        head = head[:cut]
    return head.strip(" \t,;:–—-…")

def _glue_dashes(text):
    """Keep '$3 - 5' and 'well - known'. A lone dash used to be dropped, leaving '$3 5'."""
    text = re.sub(r"(\d)\s*[-–—]\s*(\d)", r"\1-\2", text or "")
    text = re.sub(
        r"([A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]{2})\s+[-–—]\s+([A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]{2})",
        r"\1-\2", text)
    return text

def clean_speech(text):
    """Drop the same non-speech tokens burned subtitles and titles already skip."""
    text = _glue_dashes(text)
    return " ".join(w for w in re.sub(r"\s+", " ", text or "").split() if not _junk_token(w)).strip()

_CLAUSE_VERBS = set("""is are was were am do does did has have had can could would should will
tell tells told say says said make makes made go goes went see saw know knew think thought want
needs give gives gave get gets got take took look come came buy bought wear wore cost costs
changed change listen stop imagine trust fail failed return returned forget forgets
mieliśmy miał miała miało mam masz ma mają jest są był była było daje dają idzie poszedł
powiedział powiedziała chodzi kosztował kupiłem kupił nosiłem nosił wyszło wyszla""".split())

def _has_verb(text):
    for w in re.findall(r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż']+", text or ""):
        t = norm(w)
        if t in _CLAUSE_VERBS or t in {"would", "could", "should", "have", "had", "been"}:
            return True
        if len(t) > 3 and re.search(r"(łem|łam|liśmy|łyśmy|ował|owała|owało|esz|isz|asz|ała|ało|ały|ali|eli|uje|ują|enia)$", t):
            return True
        if t.endswith("ed") and len(t) > 4:
            return True
    return False

def _closed_clause(phrase):
    """Drop a tail that cannot finish a thought, and a hollow verb left without its object."""
    words = [w for w in (phrase or "").split() if w]
    _strip_trail(words)
    while words and norm(words[-1]) in _HOLLOW:
        words.pop()
        _strip_trail(words)
    phrase = " ".join(words).strip()
    if "," not in phrase:
        return phrase
    left, right = phrase.rsplit(",", 1)
    if not (_has_verb(left) and not _has_verb(right)):
        return phrase
    extra = []
    for w in right.split():
        b = _bare_word(w)
        if not b or norm(b) in _TRAIL or norm(b) in _GRAM or norm(b) in _HOLLOW:
            continue
        if b[:1].isupper() or any(ch.isdigit() for ch in b):
            extra.append(b)
    phrase = (left.strip() + (" " + " ".join(extra) if extra else "")).strip()
    words = phrase.split()
    _strip_trail(words)
    while words and norm(words[-1]) in _HOLLOW:
        words.pop()
    return " ".join(words).strip()

def clean_title(text):
    """One clause that can stand alone: no dangling ending, about 40–70 characters."""
    text = _glue_dashes(text)
    words = [w for w in re.sub(r"\s+", " ", text or "").strip().split() if not _junk_token(w)]
    words = [w.strip(" \t\"'“”„«»()[]") for w in words]
    words = [w for w in words if w]
    while words and _is_lead_fill(words[0]):
        words.pop(0)
    _strip_trail(words)
    phrase = re.sub(r"[\s,;:–—\-…]+$", "", " ".join(words)).strip()
    phrase = _closed_clause(phrase)
    phrase = _shorten_phrase(phrase)
    bits = [w for w in phrase.split() if w]
    _strip_trail(bits)
    if bits:
        bits[-1] = re.sub(r"[,;:]+$", "", bits[-1])
        if not bits[-1]:
            bits.pop()
        _strip_trail(bits)
    phrase = _closed_clause(" ".join(bits).strip())
    # A trim that stops on "worth" or "widocznego" is not a finished thought.
    if not phrase or _open_ending(phrase):
        return ""
    toks = [norm(w) for w in phrase.split() if norm(w)]
    if len(toks) < 3 or len(phrase) < 12:
        return ""
    if len(phrase) < 15 and not _has_verb(phrase):
        return ""
    if all(t in _LEAD or t in _TRAIL for t in toks):
        return ""
    phrase = _cap_first(phrase)
    if not _title_ok(phrase):
        return ""
    return phrase

def _complete_sentences(parts):
    """Join a short pause-split fragment to the next . ! ? . A long chunk stays its own line."""
    out, buf = [], []
    for p in parts:
        p = re.sub(r"\s+", " ", p or "").strip()
        if not p:
            continue
        # Joining a long unfinished line to the next sentence hid the real clause
        # ("…równało się tym" + "Allegro One daje drzewka…").
        if buf and len(" ".join(buf)) >= 40:
            out.append(" ".join(buf))
            buf = []
        buf.append(p)
        if _sent_punct(p):
            out.append(" ".join(buf))
            buf = []
    if buf:
        out.append(" ".join(buf))
    return out

# A sentence can be grammatical and still be a bad short title: it only points at
# something said earlier ("Polegało to na tym, że…", "He said…").
_BAD_LEADS = (
    "polegało to na tym, że", "polegało to na tym że", "polegało to na tym",
    "to znaczy, że", "to znaczy że", "to znaczy",
    "to jest", "to było", "to byl",
    "it was", "it is", "it's", "that's", "that is", "this is",
    "he said that", "he said", "she said that", "she said", "they said that", "they said", "i said",
    "powiedział, że", "powiedziała, że", "powiedział że", "powiedziała że",
    "natomiast",
)
_BAD_ONE = {"and", "but", "so", "because", "ale", "więc", "że", "ze", "bo", "natomiast", "czyli", "oraz", "albo"}
_DANGLING = {"to", "tym", "tego", "tej", "it", "this", "that", "he", "she", "they", "on", "ona", "ono", "oni"}
# Grammatical words that are not hashtags. "przesyłek" is the inflected filler from the
# Allegro example, not the topic of the clip.
_GRAM = _LEAD | {
    "każde", "każda", "każdy", "każdą", "każdym", "sobie", "przez", "żeby", "odebranych",
    "odebrane", "odebrany", "przesyłek", "polegało", "polega", "natomiast", "właśnie", "daje", "dają",
    "jakby", "jeśli", "kiedy", "gdzie", "które", "który", "która", "potem", "wtedy", "razem",
}
_GENERIC_TAGS = ("#shorts", "#viral")

_HEDGE_RE = re.compile(r"(?i)\b(?:w rzeczywistości|tak naprawdę)\b")
_SUBORD = {"if", "jeśli", "jezeli", "jeżeli", "gdy", "gdyby", "because", "although", "though",
           "while", "when", "kiedy", "bo", "że", "ze", "który", "ktory", "which"}
_OPEN_LAST = {"worth", "warte", "wart", "warta", "warto"}

def _strip_fillers(text):
    """Drop leading and parenthetical fillers. Keep the comma so the next clause can stand alone."""
    s = text or ""
    s = re.sub(r"(?i),\s*\blike\b\s*,", ",", s)
    s = re.sub(r"(?i)^\s*like\b\s*,", "", s)
    s = re.sub(
        r"(?i)(?:,\s*)?\b(?:you know|i mean|na przykład|na przyklad|for example|kind of|sort of)\b\s*,?",
        ",", s)
    s = re.sub(r"\s*,\s*", ", ", s)
    s = re.sub(r"(?:,\s*){2,}", ", ", s)
    return re.sub(r"\s+", " ", s).strip(" ,")

def _bare_sub(text):
    """'If he invested…' with no main clause. 'If X, what would Y?' is the whole thought."""
    bits = (text or "").split()
    if not bits or norm(bits[0]) not in _SUBORD:
        return False
    return "," not in text and ";" not in text

def _open_ending(phrase):
    words = [w for w in (phrase or "").split() if w]
    if not words:
        return True
    last = norm(words[-1])
    if last in _OPEN_LAST:
        return True
    if last in _TRAIL and not (last == "one" and len(words) >= 2 and words[-2][:1].isupper()):
        return True
    if re.search(r"(ego|emu|ych|ymi)$", last):
        return True  # widocznego: the noun never arrived
    return False

def _best_title_clause(text):
    """A complete clause that fits. Never a 70-character chop through the last words."""
    text = _strip_fillers(text)
    if not text:
        return ""
    if len(text) > TITLE_MAX:
        tight = re.sub(r"\s+", " ", _HEDGE_RE.sub(" ", text)).strip(" ,")
        if tight and len(tight) < len(text):
            text = tight
    cands = []
    def consider(chunk):
        chunk = re.sub(r"\s+", " ", chunk or "").strip(" ,")
        if not chunk or _bare_sub(chunk):
            return
        t = clean_title(chunk)
        if t and not _open_ending(t) and not _bare_sub(t):
            cands.append((t, chunk))
    consider(text)
    bits = [b.strip() for b in re.split(r"[,;]", text) if b.strip()]
    for i, bit in enumerate(bits):
        consider(bit)
        if i < len(bits) - 1:
            consider(", ".join(bits[i:]))
    if not cands:
        return ""
    def whole(title, chunk):
        a = norm(re.sub(r"[.!?…]+$", "", title).split()[-1])
        b = norm(re.sub(r"[.!?…]+$", "", chunk).split()[-1])
        return a == b
    def rank(item):
        title, chunk = item
        # A number or a name is the point of the line ("GTA 6"). An uncut clause
        # beats a prefix that lost its last words ("treated you before").
        point = bool(re.search(r"\d", title)) or bool(_mid_names(title))
        return (point, _has_verb(title), whole(title, chunk), title.rstrip().endswith("?"), len(title))
    cands.sort(key=rank, reverse=True)
    return cands[0][0]

def _peel_lead(text):
    """Drop a lead-in that cannot open a short. Returns (core, peeled)."""
    raw = re.sub(r"\s+", " ", text or "").strip()
    low = raw.lower()
    for p in _BAD_LEADS:
        if low == p or low.startswith(p + " ") or low.startswith(p + ","):
            return raw[len(p):].lstrip(" ,"), True
    bits = raw.split(None, 1)
    if not bits:
        return "", True
    first, rest = bits[0], bits[1] if len(bits) > 1 else ""
    key = norm(first)
    if key in _BAD_ONE or (key in {"i", "a"} and first[:1].islower()):
        return rest, True
    if key == "i" and rest and norm(rest.split()[0]) in {"każde", "każda", "każdy", "to", "tym", "tego", "że", "więc"}:
        return rest, True
    return raw, False

def _bare_word(w):
    return (w or "").strip(".,;:!?…\"'“”„«»()[]")

def _mid_names(text):
    """Brand and person names. A capital word that only opens a sentence is not a name."""
    words = re.sub(r"\s+", " ", text or "").split()
    names = []
    i = 0
    while i < len(words):
        bare = _bare_word(words[i])
        sent_start = i == 0 or _sent_punct(words[i - 1])
        nxt = _bare_word(words[i + 1]) if i + 1 < len(words) else ""
        if bare[:1].isupper() and len(bare) >= 2 and (not sent_start or nxt[:1].isupper()):
            chunk = [bare]
            j = i + 1
            while j < len(words):
                nw = _bare_word(words[j])
                if not nw[:1].isupper() or len(nw) < 2:
                    break
                chunk.append(nw)
                j += 1
            if not (len(chunk) == 1 and norm(chunk[0]) in _GRAM):
                names.append(" ".join(chunk))
            i = j
            continue
        i += 1
    return names

def _hook_sentence(text, lang):
    """A title sentence that can stand alone. Empty when it only refers backwards."""
    core = clean_speech(text)
    peeled = True
    while core and peeled:
        core, peeled = _peel_lead(core)
    # "One that I went inside?" has no antecedent. Keep the clause that does.
    core = re.sub(r"(?i)^one that\b", "", core).strip(" ,")
    core = re.sub(r"(?i)^(that|which|who)\s+(i|we|you|he|she|they|ja|my|ty)\b", r"\2", core).strip(" ,")
    if not core:
        return ""
    words = core.split()
    head = norm(words[0])
    if head in {"każde", "każda", "każdy"} and not re.search(r"\d", words[1] if len(words) > 1 else ""):
        return ""  # "każde przesyłek…" without the number is a fragment
    if head in {"what", "why", "how", "who", "czy", "dlaczego", "jak", "co", "gdzie", "kiedy"} and len(words) < 5:
        return ""
    # "To" is a Polish subject ("To zmienia…"), not a dangling pronoun, when a verb follows.
    if head in _DANGLING and not re.search(r"\d", core) and not _mid_names(core) and not _has_verb(core):
        return ""
    return _best_title_clause(core)

def _content_words(text):
    freq = {}
    for w in re.findall(r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9$%]+", text or ""):
        t = norm(w)
        if len(t) < 4 or t in _GRAM or t.isdigit():
            continue
        freq[t] = freq.get(t, 0) + 1
    return [k for k, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))]

def _topic_title(parts, lang, video_title=""):
    """No standalone sentence: a short line from names and topic words."""
    blob = clean_speech(" ".join(parts))
    names = _mid_names(blob) or _mid_names(video_title or "")
    words = []
    if names:
        words.append(names[0])
    skip = set()
    if names:
        skip = {norm(x) for x in names[0].split()}
    for src in (video_title or "", blob):
        for w in _content_words(src):
            if w in skip or any(w in norm(n) for n in words):
                continue
            words.append(w)
            if len(words) >= 3:
                break
        if len(words) >= 3:
            break
    if not words:
        return ""
    if lang == "pl" and len(words) > 1:
        phrase = words[0] + " i " + " i ".join(words[1:])
    else:
        phrase = " ".join(words)
    phrase = _shorten_phrase(phrase, TITLE_MAX)
    return phrase[:1].upper() + phrase[1:] if phrase else ""

def _pick_title(parts, lang, video_title=""):
    parts = _complete_sentences(parts)
    if not parts:
        return "", ""
    scored = []
    for i, p in enumerate(parts):
        t = _hook_sentence(p, lang)
        if not t:
            continue
        sc = sent_strength(t, lang)
        if re.search(r"\d", t):
            sc += 3
        if t.rstrip().endswith("?"):
            sc += 2
        if _mid_names(p):
            sc += 2
        if _has_verb(t):
            sc += 5  # a clause with a verb beats a noun phrase that trails off
        else:
            sc -= 2
        if 40 <= len(t) <= TITLE_MAX:
            sc += 1.5
        scored.append((sc, -i, t, p))
    if scored:
        scored.sort(reverse=True)
        return scored[0][2], scored[0][3]
    topic = _topic_title(parts, lang, video_title)
    if topic and not PROMO.search(topic):
        return topic, " ".join(parts)
    return "", ""

def clip_title(parts, lang="en", video_title=""):
    """A hook that stands alone, or a short topic line. Never a lone stopword."""
    return _pick_title(parts, lang, video_title)[0]

def _clip_parts(m):
    parts = [s for s in (m.pop("sents", None) or []) if str(s).strip()]
    if parts: return parts
    blob = (m.get("text") or m.get("hook") or "").strip()
    parts = [p for p in re.split(r"(?<=[.!?…])\s+", blob) if p.strip()]
    return parts or ([blob] if blob else [])

def _tag_token(word):
    return re.sub(r"[^a-z0-9ąćęłńóśźż]", "", norm(word))

_PL_FREQ = None
_PL_COMMON = None
def _pl_freq():
    global _PL_FREQ, _PL_COMMON
    if _PL_FREQ is None:
        _PL_FREQ, _PL_COMMON = set(), set()
        p = APP / "dict" / "pl_50k.txt"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                w = line.split()
                if not w:
                    continue
                _PL_FREQ.add(w[0].lower())
                # Subtitle frequency. przykład / strony / jasona are not topics.
                if len(w) > 1 and w[1].isdigit() and int(w[1]) >= 2000:
                    _PL_COMMON.add(w[0].lower())
    return _PL_FREQ

def _too_common_pl(tok):
    _pl_freq()
    return norm(tok) in (_PL_COMMON or ())

# Ordinary words that are not a video's topic. "Owns" / "home" / "fatalna" are not #gta6.
_COMMON_EN = STOP | EXTRA_STOP | set("""owns own owned home house houses video official trailer reaction
news interview podcast episode music song best worst people world life story today year years time
real full live lives lived living part man woman new like just going make made know think look said went come want
need needs work money thing things really actually right okay yes yeah hello something anything everything
hotel hotels house houses shit fuck fucking bitch asshole damn
already still never always fatal premiere owner owners""".split())
_VERB_TAG = set("""owns own owned said says say went go goes going make makes made get gets got
know knows think thinks tell tells told want wants look looks see sees come comes came take takes
took give gives gave buy bought wear wore cost costs do does did has have had can could would
should will słuchamy sluchamy daje dają idzie mówi powiedział powiedziała mamy macie jest są
słucha słuchaj odbierasz odbiera""".split())
# Adverbs and light modifiers. They are not the topic of a clip.
_NOT_TOPIC = set("""dzisiaj teraz bardzo naprawdę tutaj potem wtedy właśnie trochę tylko już też może
really actually today still clearly good whole right just like very already never always something
anything everything okay yes yeah hello there here because however really actually""".split())

def _verb_tag(tok):
    t = norm(tok)
    if t in _VERB_TAG or t in _TRAIL:
        return True
    if re.search(r"(esz|asz|isz|amy|emy|imy|acie|ecie|ić|yć|ać|ować)$", t):
        return True
    if re.search(r"(ing|ed)$", t) and len(t) > 5:
        return True
    return False

def _infl_tag(tok):
    """Genitive and other filler forms: nowego, nadruku. Not a topic noun."""
    t = norm(tok)
    if re.search(r"(ego|emu|ych|ymi|iego|iej|ami|ach|owi)$", t):
        return True
    # Masculine genitive -u (nadruku). A short indeclinable (menu) is not this.
    return len(t) >= 6 and t.endswith("u") and not t.endswith("au")

def _known_word(tok, lang):
    t = norm(tok)
    if lang == "pl":
        return t in _pl_freq()
    return t in _COMMON_EN

_BAD_TAG = {"shit", "fuck", "fucking", "fucked", "bitch", "asshole", "damn", "crap",
            "kurwa", "kurwy", "kurwe", "chuj", "chuja", "pierdol", "jebac", "jebie"}

def _bad_tag(tok):
    t = norm(tok)
    return t in _BAD_TAG or t.startswith(("kurw", "pierdol", "jeb"))

def _ordinary(tok):
    """A normal word, including a simple plural (lives → live, hotels → hotel)."""
    t = norm(tok)
    forms = {t}
    if len(t) > 3 and t.endswith("s"):
        forms.add(t[:-1])
    if len(t) > 4 and t.endswith("es"):
        forms.add(t[:-2])
    bag = _COMMON_EN | _NOT_TOPIC | STOP | EXTRA_STOP
    return any(f in bag for f in forms)

def _video_topic(video_title):
    """At most one real topic from the video title. #gta6, not 'Lives' from a title-cased sentence."""
    words = re.findall(r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9]+", video_title or "")
    i = 0
    while i < len(words):
        if i + 1 < len(words) and words[i].isalpha() and words[i + 1].isdigit():
            tok = _tag_token(words[i] + words[i + 1])
            if tok and not _bad_tag(tok) and not _ordinary(tok):
                return tok
            i += 2
            continue
        i += 1
    for w in words:
        if not (w[:1].isupper() and len(w) >= 4):
            continue
        t = _tag_token(w)
        if not t or t in _GRAM or _ordinary(t) or _too_common_pl(t) or _verb_tag(t) or _infl_tag(t) or _bad_tag(t):
            continue
        if t in _pl_freq() and _too_common_pl(t):
            continue
        return t
    return ""

def _tag_ok(tok, n, proper, lang):
    """A hashtag has to be a topic. Numbers, profanity, fillers and inflected names are not."""
    t = _tag_token(tok)
    if not t or t.isdigit() or _bad_tag(t) or _ordinary(t) or _verb_tag(t) or _infl_tag(t) or _too_common_pl(t):
        return False
    if t in _GRAM or t in STOP or t in EXTRA_STOP or t in _NOT_TOPIC:
        return False
    if any(c.isalpha() for c in t) and t[-1:].isdigit():
        return True  # gta6
    if proper and not _too_common_pl(t):
        return True
    if lang == "pl":
        # A real Polish noun, not a one-off mistranscription (#prostutek) and not #przykład.
        return t in _pl_freq() and not _too_common_pl(t)
    return n >= 2 or proper

def _hashtags(text, lang, video_title=""):
    """Nouns and names from this clip, plus at most one title topic and two generic tags."""
    counts, names = {}, set()
    for w in re.findall(r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9]+", text or ""):
        t = _tag_token(w)
        if not t or t.isdigit():
            continue
        if len(t) >= 4 or t[-1:].isdigit():
            counts[t] = counts.get(t, 0) + 1
    for name in _mid_names(text):
        for bit in name.split():
            names.add(_tag_token(bit))
    found = []
    def add(tok):
        tok = _tag_token(tok)
        if tok and tok not in found:
            found.append(tok)
    # A capital that only opens a sentence is not a name (#predilusion). _mid_names already ignores those.
    for t, n in sorted(counts.items(), key=lambda kv: (-kv[1], -int(kv[0] in names), kv[0])):
        if _tag_ok(t, n, t in names, lang):
            add(t)
        if len(found) >= 6:
            break
    topic = _video_topic(video_title)
    core = []
    if topic and topic not in _GRAM and not _verb_tag(topic):
        core.append(topic)
    for t in found:
        if t not in core:
            core.append(t)
        if len(core) >= 4:
            break
    tags = ["#" + t for t in core[:4]]
    for g in _GENERIC_TAGS:
        if len([x for x in tags if x in _GENERIC_TAGS]) >= 2:
            break
        if g not in tags:
            tags.append(g)
    return tags

def _dedupe_tags(tags, used):
    """Later clips must not ship the same tag set as an earlier clip."""
    generic = [t for t in tags if t in _GENERIC_TAGS][:2]
    core = [t for t in tags if t not in _GENERIC_TAGS]
    seen = {tuple(sorted(x.lower() for x in row)) for row in used}
    while True:
        proposal = core + generic
        key = tuple(sorted(x.lower() for x in proposal))
        if key not in seen:
            if proposal:
                used.append(proposal)
            return proposal
        if len(core) > 1:
            core = core[:-1]
        elif generic:
            generic = generic[:-1]
        elif core:
            core = []
        else:
            return []

def _near_dup(a, b):
    def toks(s):
        return [norm(w) for w in re.findall(r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż0-9$]+", s or "") if len(norm(w)) > 2]
    ta, tb = toks(a), toks(b)
    if not ta or not tb:
        return False
    sa, sb = set(ta), set(tb)
    if len(sa & sb) >= 0.7 * min(len(sa), len(sb)):
        return True
    ja, jb = " ".join(ta), " ".join(tb)
    return ja in jb or jb in ja

def _context_sentence(parts, title):
    """One sentence from the window that is not the title and not a backwards reference."""
    cands = []
    for p in _complete_sentences(parts):
        t = clean_speech(p)
        if not t or PROMO.search(t):
            continue
        if _hook_sentence(p, "en") == "" and _peel_lead(t)[1]:
            continue
        if _near_dup(t, title):
            continue
        cands.append(_shorten_phrase(t, 120).rstrip(" ,;"))
    if not cands:
        return ""
    cands.sort(key=lambda s: (bool(re.search(r"\d", s)) + bool(_mid_names(s)), len(s)), reverse=True)
    return cands[0]

def title_and_tags(m, lang, video_title="", used=None):
    if m.get("text"):
        m["text"] = clean_speech(m["text"])
    parts = _clip_parts(m)
    kept = m.get("title") or ""
    title, src = _pick_title(parts, lang, video_title)
    if not title:
        title, src = kept, m.get("hook") or kept
    if not title or PROMO.search(title):
        return "", "", []
    m["hook"] = clean_speech(src or title)
    tags = _hashtags(m.get("text") or src or "", lang, video_title)
    if used is not None:
        tags = _dedupe_tags(tags, used)
    ctx = _context_sentence(parts or [m.get("text") or ""], title)
    cap_bits = [title]
    if ctx and re.sub(r"\W+", "", ctx.lower()) != re.sub(r"\W+", "", title.lower()):
        cap_bits.append(ctx)
    if tags:
        cap_bits.append(" ".join(tags))
    return title, "\n".join(cap_bits), tags

# ---------------------------------------------------------------- optional LLM rerank
def llm_available():
    for k in ["OPENAI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"]:
        if os.environ.get(k): return k
    try:
        urllib.request.urlopen("http://127.0.0.1:11434/api/tags", timeout=1); return "OLLAMA"
    except Exception: return None

def llm_titles(moments, lang):
    """Jeśli dostępny jest darmowy lokalny Ollama (lub klucz w env), poprawia tytuły/opisy. Inaczej no-op."""
    kind = llm_available()
    if not kind: return False
    prompt = ("For each numbered short-video clip transcript, write a punchy title (<=8 words) and a social caption with 4 hashtags, "
              f"in language '{lang}'. Return JSON list of objects {{i,title,caption}}.\n\n" +
              "\n".join(f"{i}: {m['text'][:1200]}" for i, m in enumerate(moments)))
    try:
        if kind == "OLLAMA":
            model = os.environ.get("CLIP_OLLAMA_MODEL", "qwen2.5:7b")
            req = urllib.request.Request("http://127.0.0.1:11434/api/generate", json.dumps({"model": model, "prompt": prompt, "stream": False, "format": "json"}).encode(), {"Content-Type": "application/json"})
            txt = json.loads(urllib.request.urlopen(req, timeout=600).read())["response"]
        else:
            base = {"OPENAI_API_KEY": "https://api.openai.com/v1", "GROQ_API_KEY": "https://api.groq.com/openai/v1", "OPENROUTER_API_KEY": "https://openrouter.ai/api/v1"}[kind]
            model = os.environ.get("CLIP_LLM_MODEL", {"OPENAI_API_KEY": "gpt-4o-mini", "GROQ_API_KEY": "llama-3.3-70b-versatile", "OPENROUTER_API_KEY": "meta-llama/llama-3.3-70b-instruct:free"}[kind])
            req = urllib.request.Request(base + "/chat/completions", json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}]}).encode(),
                                         {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ[kind]})
            txt = json.loads(urllib.request.urlopen(req, timeout=300).read())["choices"][0]["message"]["content"]
        data = json.loads(re.search(r"[\[{].*[\]}]", txt, re.S).group(0))
        if isinstance(data, dict): data = next(v for v in data.values() if isinstance(v, list))
        for o in data:
            m = moments[int(o["i"])]; m["title"] = o["title"]; m["caption"] = o["caption"]
        return True
    except Exception as e:
        log("LLM fail, using heuristics:", e); return False

# ---------------------------------------------------------------- edit
def keep_intervals(words, s, e, max_gap=2.0, pad=0.35):
    """Drop a pause only when it is longer than max_gap, leaving `pad` on each side.
    YouTube autosub words (p<=0.5) have guessed ends, so a gap they touch is kept.
    If the trim would leave under 75% of the window, return the window unchanged."""
    ws = [w for w in words if w["s"] >= s - 0.05 and w["e"] <= e + 0.05]
    if not ws: return [(s, e)]
    iv = [[s, ws[0]["e"]]]
    for a, b in zip(ws, ws[1:]):
        if b["s"] - a["e"] > max_gap + 2 * pad and min(a.get("p", 1), b.get("p", 1)) > 0.5:
            iv[-1][1] = a["e"] + pad; iv.append([b["s"] - pad, b["e"]])
        else: iv[-1][1] = b["e"]
    iv[-1][1] = e
    if sum(b - a for a, b in iv) < 0.75 * (e - s): return [(s, e)]
    return [(round(a, 3), round(b, 3)) for a, b in iv]

def src_to_out(t, iv):
    acc = 0
    for a, b in iv:
        if t < a: return acc
        if t <= b: return acc + t - a
        acc += b - a
    return acc

def ass_time(t):
    t = max(0, t); h = int(t // 3600); m = int(t % 3600 // 60); s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"

def _glue_caption_words(ws):
    """Join '$3' '-' '5' and 'well' '-' 'known' before a lone dash is thrown out."""
    dashes = {"-", "–", "—"}
    def bare(w):
        return (w or "").strip()
    def numish(w):
        return bool(re.search(r"\d", w))
    def wordish(w):
        return bool(re.search(r"[A-Za-zĄĆĘŁŃÓŚŹŻąćęłńóśźż]{2}", w))
    out, i = [], 0
    while i < len(ws):
        if i + 2 < len(ws) and bare(ws[i + 1]["w"]) in dashes:
            a, c = bare(ws[i]["w"]), bare(ws[i + 2]["w"]).lstrip("-–—")
            if (numish(a) and numish(c)) or (wordish(a) and wordish(c) and a[-1:].isalpha() and c[:1].isalpha()):
                j = dict(ws[i]); j["w"] = a + "-" + c; j["e"] = ws[i + 2]["e"]
                out.append(j); i += 3; continue
        tok = bare(ws[i]["w"])
        if out and numish(out[-1]["w"]) and re.match(r"^[-–—]\d", tok):
            prev = dict(out[-1])
            prev["w"] = prev["w"].rstrip("-–—") + "-" + tok.lstrip("-–—")
            prev["e"] = ws[i]["e"]
            out[-1] = prev
            i += 1; continue
        out.append(ws[i]); i += 1
    return out

def make_ass(words, iv, path, font, size=112, hl="&H0000E5FF", words_per=3):
    words = _glue_caption_words(words)
    ws = [w for w in words if not _junk_token(w["w"]) and any(w["s"] < b and w["e"] > a for a, b in iv)]
    ws.sort(key=lambda w: (w["s"], w["e"]))
    out_end = sum(b - a for a, b in iv)
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font},{size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,-1,0,0,0,100,100,2,0,1,7,4,2,70,70,560,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    # group into chunks (break on punctuation / pause)
    chunks, cur = [], []
    for i, w in enumerate(ws):
        cur.append(w)
        nxt = ws[i+1] if i + 1 < len(ws) else None
        if len(cur) >= words_per or (nxt and sum(len(x["w"]) + 1 for x in cur) + len(nxt["w"]) > 24) or re.search(r"[.!?,;:]$", w["w"]) or (nxt and nxt["s"] - w["e"] > 0.5) or not nxt:
            chunks.append(cur); cur = []
    for ch in chunks:
        for k, w in enumerate(ch):
            st = min(src_to_out(w["s"], iv), out_end)
            en = src_to_out(ch[k+1]["s"], iv) if k + 1 < len(ch) else src_to_out(max(w["e"], w["s"]), iv) + 0.15
            en = min(max(en, st), out_end)
            if en - st < 0.05:
                en = min(out_end, st + 0.05)
            if en - st < 0.02:
                continue
            parts = []
            for j, x in enumerate(ch):
                t = re.sub(r"[{}\\]", "", x["w"]).upper()
                t = re.sub(r"[,.;:]$", "", t)
                if t[:1] == "-" and not t[1:2].isdigit():
                    t = t[1:]
                parts.append(f"{{\\c{hl}\\fscx108\\fscy108}}{t}{{\\c&H00FFFFFF&\\fscx100\\fscy100}}" if j == k else t)
            pop = "{\\fad(0,0)}"
            lines.append([st, en, f"{pop}{' '.join(parts)}"])
    for k in range(len(lines) - 1):
        lines[k][1] = min(lines[k][1], lines[k+1][0])
    lines = [f"Dialogue: 0,{ass_time(st)},{ass_time(en)},Cap,,0,0,0,,{tx}" for st, en, tx in lines if en - st > 0.01]
    Path(path).write_text(head + "\n".join(lines) + "\n", encoding="utf-8")

def probe(path):
    j = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,r_frame_rate", "-of", "json", str(path)]))
    st = j["streams"][0]; num, den = map(int, st["r_frame_rate"].split("/"))
    return st["width"], st["height"], num / den

def read_frames(src, s, D, W, H):
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-ss", f"{s:.3f}", "-i", str(src), "-t", f"{D:.3f}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, bufsize=W*H*3*4)
    n = W * H * 3
    while True:
        b = p.stdout.read(n)
        if len(b) < n: break
        yield np.frombuffer(b, np.uint8).reshape(H, W, 3)
    p.wait()

def face_track(src, s, D, W, H, fps, step_s=0.2):
    """Every sample's faces as (time, [(center_x, area), ...]) in source pixels, plus hit ratio.

    960px and a lower score keep the smaller faces in a 16:9 two-shot. The old 640px
    pass at 0.6 missed them, and the crop then sat on the empty centre.
    """
    import cv2
    dw = min(960, W); dw -= dw % 2
    sc = dw / float(W); dh = int(H * sc) // 2 * 2
    det = cv2.FaceDetectorYN.create(str(YUNET), "", (dw, dh), 0.45, 0.3, 5000)
    samples, hits, total = [], 0, 0
    p = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-ss", f"{s:.3f}", "-i", str(src), "-t", f"{D:.3f}", "-an",
                          "-vf", f"fps={1/step_s:g},scale={dw}:{dh}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    n = dw * dh * 3; i = -1
    while True:
        b = p.stdout.read(n)
        if len(b) < n: break
        i += 1; total += 1; f = np.frombuffer(b, np.uint8).reshape(dh, dw, 3)
        _, faces = det.detect(f)
        found = []
        if faces is not None and len(faces):
            for r in faces:
                if float(r[-1]) < 0.4: continue
                found.append(((float(r[0]) + float(r[2]) / 2) / sc, float(r[2]) * float(r[3])))
        if found: hits += 1
        samples.append((i * step_s, found))
    p.stdout.close(); p.wait()
    return samples, hits / max(total, 1)

def choose_face_series(samples, W, switch_s=1.3):
    """One center-x per sample, or None when that person is missing.

    Faces are tracks by horizontal position. The track that is present and large
    (and, when both are, the one that moves) is the person we follow. A second
    face does not pull the crop to the gap between them. We switch only after
    the other person is the only face for switch_s.
    """
    tracks, gate = [], max(80.0, 0.16 * W)
    for i, (_t, faces) in enumerate(samples):
        taken = set()
        for cx, size in sorted(faces, key=lambda f: -f[1]):
            best, dist = None, gate
            for k, tr in enumerate(tracks):
                if k in taken: continue
                d = abs(cx - tr["x"])
                if d < dist: best, dist = k, d
            if best is None:
                tracks.append({"x": cx, "pts": {}}); best = len(tracks) - 1
            tracks[best]["pts"][i] = (cx, size); tracks[best]["x"] = cx; taken.add(best)
    if not tracks:
        return [None] * len(samples)
    def rank(tr):
        pts = list(tr["pts"].values()); xs = [p[0] for p in pts]
        motion = (max(xs) - min(xs)) / float(W) if len(xs) > 1 else 0.0
        return len(pts) * (sum(p[1] for p in pts) / len(pts)) * (1.0 + min(motion, 0.35))
    order = sorted(range(len(tracks)), key=lambda k: rank(tracks[k]), reverse=True)
    active, chosen = order[0], [None] * len(samples)
    run_k = run_t = None
    for i, (t, _faces) in enumerate(samples):
        present = [k for k in order if i in tracks[k]["pts"]]
        if active in present:
            chosen[i] = tracks[active]["pts"][i][0]; run_k = None; continue
        if not present:
            run_k = None; continue
        k = max(present, key=lambda k: tracks[k]["pts"][i][1])
        if run_k != k: run_k, run_t = k, t
        if t - run_t >= switch_s:
            active = k; chosen[i] = tracks[k]["pts"][i][0]
    return chosen

def build_crop_path(samples, nframes, fps, W, cw, hold_s=2.5):
    """Crop-left path and a mask. A short miss holds the last face instead of jumping to centre."""
    series = choose_face_series(samples, W)
    times = [t for t, _ in samples]
    ft, fx, real_t, real_x = [], [], None, None
    for t, cx in zip(times, series):
        if cx is None:
            if real_x is None or t - real_t > hold_s: continue
            cx = real_x
        else:
            real_t, real_x = t, cx
        ft.append(t); fx.append(cx)
    if not ft:
        return np.full(nframes, (W - cw) / 2.0), np.zeros(nframes, dtype=bool)
    path = smooth_path(np.asarray(ft, float), np.asarray(fx, float), nframes, fps, W, cw)
    tf = np.arange(nframes) / float(fps or 25)
    present = np.zeros(nframes, dtype=bool); j = 0
    for i, t in enumerate(tf):
        while j + 1 < len(ft) and ft[j + 1] < t: j += 1
        near = abs(ft[j] - t) <= hold_s
        bridged = j + 1 < len(ft) and ft[j] <= t <= ft[j + 1] and ft[j + 1] - ft[j] <= hold_s
        present[i] = bool(near or bridged)
    return path, present

def smooth_path(ts, xs, nframes, fps, W, cw):
    t_all = np.arange(nframes) / fps
    if len(xs) == 0: return np.full(nframes, (W - cw) / 2)
    # median filter to kill outliers, then interpolate, deadzone + EMA
    k = 5; xm = np.array([np.median(xs[max(0, i-k//2): i+k//2+1]) for i in range(len(xs))])
    x = np.interp(t_all, ts, xm)
    out = np.empty_like(x); cur = x[0]; dead = cw * 0.08; alpha = 1 - math.exp(-1 / (fps * 0.35))
    target = cur
    for i, v in enumerate(x):
        if abs(v - target) > dead: target = v
        cur += (target - cur) * alpha; out[i] = cur
    return np.clip(out - cw / 2, 0, W - cw)

def render_clip(src, words, m, outp, font, tmp, cap_words=None):
    import cv2
    W, H, fps = probe(src)
    s, e = m["start"], m["end"]; iv = keep_intervals(words, s, e)
    D = e - s
    samples, ratio = face_track(src, s, D, W, H, fps)
    mode = "face" if ratio >= 0.12 else "blur"
    if W / H < 0.7: mode = "native"
    cw = int(H * 9 / 16) // 2 * 2
    nframes = int(D * fps) + 2
    # Hold the speaker through a short miss. Centre blur is for a real gap, not one dropped frame.
    if mode == "face":
        path, has = build_crop_path(samples, nframes, fps, W, cw)
    else:
        path, has = None, None
    ass = tmp / (outp.stem + ".ass"); make_ass(cap_words if cap_words is not None else words, iv, ass, font)
    # audio filter: select keep intervals
    sel = "+".join(f"between(t,{a-s:.3f},{b-s:.3f})" for a, b in iv)
    font_rel = Path(os.path.relpath(FONTS, tmp)).as_posix()  # e.g. ../../../app/fonts
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1080x1920", "-r", f"{fps:.5f}", "-i", "-",
        "-ss", f"{s:.3f}", "-t", f"{D:.3f}", "-i", str(Path(src).resolve()),
        "-filter_complex", f"[0:v]ass='{ass.name}':fontsdir='{font_rel}'[v];[1:a]aselect='{sel}',asetpts=N/SR/TB,loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[a]",
        "-map", "[v]", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", "-shortest", str(Path(outp).resolve())], stdin=subprocess.PIPE, cwd=str(tmp))
    for i, f in enumerate(read_frames(src, s, D, W, H)):
        t = s + i / fps
        if not any(a <= t <= b for a, b in iv): continue
        if mode == "face" and has[min(i, nframes-1)]:
            x0 = int(path[min(i, len(path)-1)]); fr = cv2.resize(f[:, x0:x0+cw], (1080, 1920), interpolation=cv2.INTER_LANCZOS4 if H < 1000 else cv2.INTER_LINEAR)
        elif mode == "native":
            fr = cv2.resize(f, (1080, 1920))
        else:  # blur-fit
            bg = cv2.resize(f[:, (W-cw)//2:(W-cw)//2+cw], (108, 192)); bg = cv2.resize(cv2.GaussianBlur(bg, (0, 0), 3), (1080, 1920)) * 0.6
            fh = int(1080 * H / W); fg = cv2.resize(f, (1080, fh)); fr = bg.astype(np.uint8)
            y0 = (1920 - fh) // 2 - 150; fr[y0:y0+fh] = fg
        enc.stdin.write(np.ascontiguousarray(fr).tobytes())
    enc.stdin.close(); enc.wait()
    if enc.returncode: raise RuntimeError("ffmpeg encode failed")
    return mode, ratio, iv

def duration(p):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(p)]))

# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(prog="clip", description="Darmowy auto-clipper YouTube -> pionowe shorty")
    ap.add_argument("url", nargs="?"); ap.add_argument("--rerender", help="video_id"); ap.add_argument("--clip", type=int); ap.add_argument("--n", type=int, default=5); ap.add_argument("--lang", default="auto")
    ap.add_argument("--model", default=os.environ.get("CLIP_WHISPER", "auto"), help="auto/tiny/base/small/medium/large-v3/turbo")
    ap.add_argument("--preset", default=os.environ.get("CLIP_PRESET", "zbalansowany"), choices=["szybki", "zbalansowany", "dokladny"])
    ap.add_argument("--font", default=os.environ.get("CLIP_FONT", "Poppins Black"))
    ap.add_argument("--min", type=float, default=25); ap.add_argument("--max", type=float, default=60)
    a = ap.parse_args(); T0 = time.time(); timings = {}
    if a.rerender: return rerender(a.rerender, a.clip, a.font)
    if not a.url: ap.error("podaj URL")
    WORK.mkdir(exist_ok=True)
    vid, d, info = download(a.url, WORK, a.lang); timings["download"] = time.time() - T0
    meta = json.loads((d / "info.json").read_text(encoding="utf-8")) if (d / "info.json").exists() else info
    t = time.time(); prompt = ((meta.get("title") or "") + ". " + (meta.get("description") or "")[:600]).strip(". ")
    if a.lang == "pl" or (a.lang == "auto" and re.search(r"[ąćęłńóśźż]", prompt, re.I)): prompt = "Rozmowa po polsku. " + prompt
    sys.path.insert(0, str(Path(__file__).resolve().parent)); import hw
    cfg = hw.pick(a.preset, a.model, os.environ.get("CLIP_DEVICE", "auto")); model = cfg["model"]; beam = cfg["beam"]
    log(f"preset={a.preset} tier={cfg['tier']} model={model} beam={beam} hw={cfg['hw']}")
    heat = meta.get("heatmap"); regions = None
    order = ["tiny", "base", "small", "medium", "large-v3"]
    for bm in reversed(order[order.index(model) if model in order else 0:]):  # reuse a cached full transcript of the same or better model
        if (d / f"transcript_{bm}.json").exists() and not json.loads((d / f"transcript_{bm}.json").read_text(encoding="utf-8")).get("regions"):
            if bm != model: log(f"reusing cached transcript {bm}")
            model = bm; break
    sub = d / "autosubs.json"
    if a.preset != "dokladny" and sub.exists() and os.environ.get("CLIP_HYBRID", "1") == "1":
        cw = json.loads(sub.read_text(encoding="utf-8")); L0 = cw["language"] if a.lang == "auto" else a.lang
        regions = candidate_regions(d, cw["words"], L0, heat, a.n, a.min, a.max)
        if sum(b - x for x, b in regions) > 0.7 * (meta.get("duration") or 1e9): regions = None  # short video: just do it all
        else: log(f"fast path: YouTube subtitles + Whisper only on {len(regions)} candidate regions")
    tr = transcribe(d, a.lang, model, prompt, beam, regions); timings["transcribe"] = time.time() - t
    a.model = model; regions = tr.get("regions")
    lang = tr["language"]; words = tr["words"]; log(f"lang={lang} words={len(words)}")
    loud, hop = loudness_curve(d)
    log("heatmap:", "yes" if heat else "no")
    moments = find_moments(words, lang, loud, hop, heat, a.n, a.min, a.max, regions)
    if lang == "pl":  # Polish spellcheck of caption words inside the chosen clips (auto-fix only confident cases)
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent)); import spell
            t = time.time(); st = {"flagged": 0, "fixed": 0}
            for m in moments:
                r = spell.check_words([w for w in words if m["start"] - 0.5 <= w["s"] <= m["end"] + 0.5 and "sug" not in w])
                for k in st: st[k] += r.get(k, 0)
            fx = {w["asr"]: w["w"] for w in words if "asr" in w}
            for m in moments:
                for k in ("text", "hook"):
                    m[k] = " ".join(fx.get(t, t) for t in m[k].split())
                if m.get("sents"):
                    m["sents"] = [" ".join(fx.get(t, t) for t in s.split()) for s in m["sents"]]
            log(f"spellcheck flagged={st['flagged']} fixed={st['fixed']} in {time.time()-t:.1f}s")
            tjp = d / f"transcript_{a.model}.json"; tr["words"] = words
            tjp.write_text(json.dumps(tr, ensure_ascii=False), encoding="utf-8")
        except Exception as e:
            log("spellcheck skipped:", e)
    kept, used_tags = [], []
    for m in moments:
        m["title"], m["caption"], m["tags"] = title_and_tags(m, lang, meta.get("title") or "", used_tags)
        if m["title"]: kept.append(m)
        else: log("skip clip without a title", round(m["start"], 1))
    moments = kept
    used_llm = llm_titles(moments, lang)
    od = OUT / vid; od.mkdir(parents=True, exist_ok=True); tmp = d / "tmp"; tmp.mkdir(exist_ok=True)
    clear_clip_outputs(od)  # fewer clips than last time must not leave clip_04.mp4 behind
    t = time.time()
    from concurrent.futures import ThreadPoolExecutor
    def _r(im):
        i, m = im; outp = od / f"clip_{i:02d}.mp4"; log(f"render {i}/{len(moments)} {m['start']}-{m['end']} score={m['score']}")
        mode, ratio, iv = render_clip(d / "video.mp4", words, m, outp, a.font, tmp)
        m.update({"file": str(outp), "crop_mode": mode, "face_ratio": round(ratio, 2), "duration": round(duration(outp), 2),
                  "removed_silence_s": round((m["end"] - m["start"]) - sum(b - x for x, b in iv), 2)})
    par = 1 if (os.cpu_count() or 2) < 6 else 2
    with ThreadPoolExecutor(par) as ex: list(ex.map(_r, enumerate(moments, 1)))
    timings["render"] = time.time() - t; timings["total"] = time.time() - T0
    summ = {"video_id": vid, "title": meta.get("title"), "url": a.url, "language": lang, "whisper_model": a.model, "preset": a.preset, "hybrid": bool(regions),
            "heatmap_used": bool(heat), "llm_used": used_llm, "timings_s": {k: round(v, 1) for k, v in timings.items()}, "clips": moments}
    write_summary(od, summ)
    print(od)

def clear_clip_outputs(folder):
    """Delete clip_01.mp4 / clip_04.ass / clip_05.jpg and any other clip_NN.* from an earlier run."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    gone = []
    for p in list(folder.iterdir()):
        if p.is_file() and _CLIP_FILE.match(p.name):
            p.unlink()
            gone.append(p.name)
    return gone

def write_summary(od, summ):
    for m in summ.get("clips") or []:
        if m.get("text"):
            m["text"] = clean_speech(m["text"])
        if m.get("hook"):
            m["hook"] = clean_speech(m["hook"])
    (od / "summary.json").write_text(encoding="utf-8", data=json.dumps(summ, ensure_ascii=False, indent=2))
    moments = summ["clips"]
    md = [f"# {summ.get('title')}\n", f"Źródło: {summ.get('url')} · język: {summ.get('language')}\n"]
    for i, m in enumerate(moments, 1):
        sc, raw = m.get("score"), m.get("score_raw")
        rating = int(sc) if isinstance(sc, (int, float)) and not isinstance(sc, bool) and float(sc).is_integer() and 1 <= sc <= 10 else None
        if rating is None:
            base = raw if raw is not None else sc
            rating, raw = clip_rating(base), round(float(base), 2)
        bit = f"ocena {rating}/10" + (f", raw {raw}" if raw is not None else "")
        md.append(f"## {i}. {m['title']}  ({bit})\n- plik: `{Path(m['file']).name}` · {ass_time(m['start'])}–{ass_time(m['end'])} · {m['duration']}s · crop: {m['crop_mode']}\n- opis: {m['caption']}\n- hook: „{m['hook']}”\n")
    (od / "summary.md").write_text(encoding="utf-8", data="\n".join(md))

def rerender(vid, n, font):
    od = OUT / vid; d = WORK / vid
    summ = json.loads((od / "summary.json").read_text(encoding="utf-8")); m = summ["clips"][n - 1]
    words = json.loads((d / f"transcript_{summ['whisper_model']}.json").read_text(encoding="utf-8"))["words"]
    m["start"], m["end"] = snap_bounds(words, float(m["start"]), float(m["end"]))
    cap = apply_edits(words, m.get("edits", {}).get("words"))
    final = od / f"clip_{n:02d}.mp4"; tmpout = od / f".clip_{n:02d}.new.mp4"
    tmp = d / "tmp"; tmp.mkdir(exist_ok=True)
    log(f"render 1/1 {m['start']}-{m['end']} (rerender clip {n})")
    mode, ratio, iv = render_clip(d / "video.mp4", words, m, tmpout, font, tmp, cap)
    os.replace(tmpout, final)
    m.update({"file": str(final), "crop_mode": mode, "duration": round(duration(final), 2), "ver": int(time.time()),
              "removed_silence_s": round((m["end"] - m["start"]) - sum(b - x for x, b in iv), 2)})
    write_summary(od, summ)
    print(od)

if __name__ == "__main__":
    main()
