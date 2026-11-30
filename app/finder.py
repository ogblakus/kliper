"""Znajdź film: wyszukiwanie filmów YouTube z potencjałem na viralowe klipy (yt-dlp, bez API)."""
import base64, json, math, os, re, subprocess, sys, time, threading, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(os.environ.get("CLIPPER_HOME", Path(__file__).resolve().parent.parent))
CACHE_F = ROOT / "data" / "finder_cache.json"
PY = sys.executable
TTL = 6 * 3600
_lock = threading.Lock()

# clip: suggested clip length (s); rights: True -> RIGHTS_MSG, or a warning string shown in the UI
PRESETS = {
    "podcasty": {"label": "Podcasty", "pl": ["podcast wywiad", "rozmowa podcast gość"], "en": ["podcast interview", "podcast episode guest", "podcast interview full episode", "long form conversation podcast", "podcast clips viral guest story"]},
    "tworcy": {"label": "Twórcy (YouTuberzy, influencerzy)", "pl": ["youtuber wywiad", "twórca internetowy rozmowa", "influencer podcast szczerze"], "en": ["youtuber interview", "content creator podcast", "creator economy interview"]},
    "motywacja": {"label": "Motywacja", "pl": ["motywacja rozwój osobisty podcast", "mindset wywiad"], "en": ["motivation podcast", "mindset discipline interview"]},
    "biznes": {"label": "Biznes / pieniądze", "pl": ["biznes przedsiębiorca wywiad", "pieniądze inwestowanie podcast"], "en": ["business entrepreneur podcast", "money investing interview"]},
    "truecrime": {"label": "True crime", "pl": ["true crime po polsku", "kryminalna historia sprawa"], "en": ["true crime case", "true crime podcast"]},
    "detektyw": {"label": "Detektywistyczne / zagadki", "clip": [35, 75], "pl": ["zagadka kryminalna nierozwiązana sprawa", "śledztwo dokument po polsku", "detektyw historia sprawy"], "en": ["unsolved mystery documentary", "detective investigation case explained", "cold case solved"]},
    "urbex": {"label": "Urbex / opuszczone miejsca", "clip": [25, 55], "pl": ["urbex opuszczone miejsca", "urbex polska opuszczony", "eksploracja opuszczonego budynku"], "en": ["urbex abandoned", "exploring abandoned places", "abandoned mansion exploring"]},
    "podroze": {"label": "Podróże", "clip": [25, 50], "pl": ["podróże vlog", "podróż dookoła świata vlog", "wyjazd relacja z podróży"], "en": ["travel vlog", "travel documentary country", "backpacking adventure vlog"]},
    "skroty_filmy": {"label": "Skróty filmów / seriali", "rights": True, "clip": [40, 75], "pl": ["streszczenie filmu", "film w skrócie", "serial streszczenie odcinka"], "en": ["movie recap", "movie explained story recap", "series recap season"]},
    "bajki": {"label": "Bajki dla dzieci", "rights": True, "clip": [20, 45], "pl": ["bajki dla dzieci po polsku", "bajka dla dzieci cały odcinek", "kreskówki dla dzieci po polsku"], "en": ["cartoons for kids full episode", "kids cartoon episode", "animated story for children"]},
    "edu_dzieci": {"label": "Edukacyjne dla dzieci (skróty)", "rights": True, "clip": [20, 45], "pl": ["film edukacyjny dla dzieci", "nauka dla dzieci po polsku", "ciekawostki dla dzieci"], "en": ["educational videos for kids", "science for kids", "learning video for children"]},
    "humor": {"label": "Humor", "pl": ["stand-up podcast śmieszne", "kabaret rozmowa komik"], "en": ["comedy podcast", "comedian interview funny"]},
    "sport": {"label": "Sport", "pl": ["sport wywiad podcast", "piłka nożna rozmowa"], "en": ["sports podcast interview", "athlete interview"]},
    "tech": {"label": "Tech / AI", "pl": ["sztuczna inteligencja AI rozmowa", "technologia podcast"], "en": ["AI podcast interview", "tech podcast artificial intelligence"]},
    "gta6": {"label": "GTA 6", "rights": "⚖️ Zwiastuny i materiały Rockstar (GTA 6) są chronione prawem autorskim. Lepiej klipować komentarze i reakcje niż sam trailer.", "clip": [20, 50], "pl": ["GTA 6", "GTA 6 trailer reakcja", "GTA 6 przecieki", "GTA 6 data premiery", "GTA VI analiza zwiastuna"], "en": ["GTA 6", "GTA 6 trailer breakdown", "GTA 6 leaks", "GTA 6 release date", "GTA 6 reaction", "GTA VI news"]},
}
RIGHTS_MSG = "⚖️ Materiały z filmów, seriali i bajek są zwykle chronione prawem autorskim. Odpowiadasz za posiadanie praw/zgody na ich użycie."
# Old niche keys that settings or a saved form may still send.
PRESET_ALIAS = {"podcast_en": "podcasty"}
# Typed topics that are the same word in Polish and English. Values are real search phrases.
TOPIC_QUERIES = {
    "humor": {
        "pl": ["humor", "śmieszne", "kabaret", "stand-up po polsku"],
        "en": ["humor", "funny", "comedy", "stand-up comedy"],
    },
}

def preset_cfg(key):
    return PRESETS.get(PRESET_ALIAS.get(key, key), {})

def rights_text(preset, topic=""):
    r = preset_cfg(preset).get("rights")
    if not r or str(topic or "").strip(): return ""
    return r if isinstance(r, str) else RIGHTS_MSG

def build_queries(topic="", preset="", lang="pl"):
    """Search phrases in the requested language. A typed topic is not sent through as-is."""
    lang = "en" if lang == "en" else "pl"
    topic = (topic or "").strip()
    if not topic:
        return list((preset_cfg(preset) or PRESETS["podcasty"])[lang])
    mapped = TOPIC_QUERIES.get(topic.casefold())
    if mapped:
        return list(mapped[lang])
    key = topic.casefold()
    for k, v in PRESETS.items():
        if key == k or key == str(v.get("label") or "").casefold():
            qs = list(v[lang])
            return qs if topic in qs else [topic, *qs][:6]
    if lang == "pl":
        return [topic] if "po polsku" in key else [topic, f"{topic} po polsku"]
    if text_lang(topic) == "pl":
        return [topic, f"{topic} english"]
    return [topic]

LONGFORM = re.compile(r"podcast|wywiad|rozmow|interview|odc\.|ep\.|episode|#\d+|gość|guest|q&a|live", re.I)

def _sp(age, dur, cc, by_views=True):
    # protobuf filters: upload date (3=week,4=month), type video, duration (2=>20min,3=4-20min), creative commons
    f = bytes([8, 3 if age == 7 else (4 if age == 30 else 5), 0x10, 1, 0x18, dur]) + (bytes([0x30, 1]) if cc else b"")
    # sort=view count (08 03): relevance order surfaces mostly tiny videos
    return base64.b64encode((bytes([0x08, 0x03]) if by_views else b"") + bytes([0x12, len(f)]) + f).decode()

def _env(): return dict(os.environ)
def _ck():
    c = os.environ.get("CLIP_COOKIES_FILE", "").strip()
    if c and Path(c).exists(): return ["--cookies", c]
    b = os.environ.get("CLIP_COOKIES_BROWSER", "").strip()
    return ["--cookies-from-browser", b] if b else []
BOT_MSG = ("YouTube prosi o zalogowanie (bot-check) przy pobieraniu szczegółów filmu. Wyniki pokazano na podstawie samego wyszukiwania. "
           "Aby to naprawić: Ustawienia → „Plik cookies.txt” (instrukcja obok) albo spróbuj później.")
COOKIE_MSG = ("Nie udało się odczytać ciasteczek z przeglądarki (Chrome/Brave/Edge blokują je, gdy są otwarte). "
              "Użyj pliku cookies.txt (Ustawienia) albo wyłącz ciasteczka z przeglądarki.")
def explain(err):
    e = err or ""
    if "cookie" in e.lower() and ("could not" in e.lower() or "decrypt" in e.lower() or "database" in e.lower() or "copy" in e.lower()): return COOKIE_MSG
    if "Sign in to confirm" in e or "not a bot" in e: return BOT_MSG
    return e[-300:]
BOT = {"hit": False}
NOWIN = {"creationflags": 0x08000000} if os.name == "nt" else {}  # CREATE_NO_WINDOW

LOG_F = ROOT / "data" / "finder.log"
HL = {"v": "pl"}  # search locale only; watch pages keep the video's own title so language detection stays honest
ERRORS = []  # errors of the current search, shown in UI

def flog(*a):
    msg = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
    try:
        LOG_F.parent.mkdir(exist_ok=True)
        with open(LOG_F, "a", encoding="utf-8") as f: f.write(msg + "\n")
    except Exception: pass

def ytdlp(args, timeout):
    """Run yt-dlp from this Python (venv) with minimal, default settings. Returns (rc, stdout, stderr_tail)."""
    cmd = [PY, "-m", "yt_dlp", "--no-warnings", "--ignore-config", *_ck(), *args]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env=_env(), timeout=timeout, **NOWIN)
        tail = (r.stderr or "").strip()[-600:]
        if r.returncode: flog("FAIL rc", r.returncode, " ".join(args[-3:]), "|", tail)
        return r.returncode, r.stdout, tail
    except subprocess.TimeoutExpired:
        flog("TIMEOUT", " ".join(args[-3:])); return -1, "", f"przekroczony czas ({timeout} s)"
    except Exception as e:
        flog("EXC", repr(e)); return -2, "", repr(e)

def _entries(out):
    try: return json.loads(out).get("entries") or []
    except Exception as e: flog("bad json", repr(e), out[:200]); return []

def _locale(lang):
    """hl/gl for Polish or English. yt-dlp applies hl as youtube:lang (innertube client)."""
    return ("pl", "PL") if lang == "pl" else ("en", "US")

def _results_url(q, age, dur, cc, lang):
    hl, gl = _locale(lang)
    return "https://www.youtube.com/results?" + urllib.parse.urlencode(
        {"search_query": q, "sp": _sp(age, dur, cc, lang == "en"), "hl": hl, "gl": gl})

def _flat_cmd(q, age, dur, cc, n, lang):
    """yt-dlp args for one search page.

    Do not pass youtube:lang=pl. That locale makes yt-dlp read a Polish grouped view count
    ("40 756", "1 177 855") as the first number only (40, 1), and the 20k filter then drops everyone.
    hl/gl stay on the URL. The watch page (no youtube:lang) keeps the original title for the language check.
    """
    return ["--flat-playlist", "-J", "--playlist-end", str(n), _results_url(q, age, dur, cc, lang)]

def _flat(q, age, dur, cc, n):
    # 1) YouTube search page with filters (date, duration, CC) via sp=
    cmd = _flat_cmd(q, age, dur, cc, n, HL["v"])
    rc, out, err = ytdlp(cmd, 90)
    E = _entries(out) if rc == 0 else []
    if not E:  # 2) plain ytsearch (no filters; age is checked later on deep metadata)
        rc, out, err2 = ytdlp(["--flat-playlist", "-J", f"ytsearch{n}:{q}"], 90)
        E = _entries(out) if rc == 0 else []
        if not E and (err or err2): ERRORS.append(f"Wyszukiwanie „{q}”: {explain(err2 or err)}")
    for i, e in enumerate(E): e["_rank"] = i
    flog(f"flat q={q!r} dur={dur} hl={HL['v']} -> {len(E)}")
    return E

def _deep(vid):
    last = ""
    if BOT["hit"]: return None  # whole IP is bot-checked: don't waste time, use search data
    for cl in ["default", "tv", "web_safari", "android_vr"]:
        # No youtube:lang here: that asks yt-dlp for translated titles, which hides the real language.
        ea = [] if cl == "default" else ["--extractor-args", f"youtube:player_client={cl}"]
        rc, out, err = ytdlp([*ea, "-J", "--no-playlist", "--skip-download", "--ignore-no-formats-error",
                              f"https://www.youtube.com/watch?v={vid}"], 60)
        if rc == 0:
            try:
                d = json.loads(out)
                return {k: d.get(k) for k in ["id", "title", "channel", "description", "duration", "view_count", "like_count", "comment_count",
                                              "channel_follower_count", "upload_date", "timestamp", "license", "heatmap", "thumbnail", "language"]}
            except Exception as e: err = repr(e)
        last = err
        if "cookie" in (err or "").lower() and "could not" in (err or "").lower(): break
    if "Sign in to confirm" in last or "not a bot" in last: BOT["hit"] = True
    ERRORS.append(explain(last) if (BOT["hit"] or "cookies" in last.lower()) else f"Szczegóły {vid}: {explain(last)}")
    return None

def _flat_days(e):
    """Days since upload from flat search data, or None when that entry has no date."""
    ts = e.get("timestamp")
    try: ts = float(ts)
    except (TypeError, ValueError): ts = 0
    if ts > 0: return max((time.time() - ts) / 86400, 0.3)
    ud = str(e.get("upload_date") or "")
    if len(ud) == 8 and ud.isdigit():
        try: return max((time.time() - time.mktime(time.strptime(ud, "%Y%m%d"))) / 86400, 0.3)
        except (OverflowError, ValueError): return None
    return None

def _pre(e, age=7):
    v = e.get("view_count"); d = e.get("duration") or 0
    s = math.log10(v + 10) if v is not None else 6 - 0.1 * e.get("_rank", 30)
    if 600 <= d <= 7200: s += 1.5
    elif d > 7200: s += 0.3
    if LONGFORM.search(e.get("title") or ""): s += 0.8
    code = meta_lang(e)
    if code and code != HL["v"]: s -= 3  # a confident other language stays under the search language
    days = _flat_days(e)
    if days is not None:  # same curve as _score; weight stays under the PL-title penalty so fresh videos can enter the top 15
        s += _lin(-days, -float(age), -0.3) * 3
    return s

def _fmt(n):
    n = n or 0
    return f"{n/1e6:.1f} mln".replace(".0 ", " ") if n >= 1e6 else (f"{n/1e3:.0f} tys." if n >= 1e3 else str(n))

def _lin(x, lo, hi): return max(0.0, min((x - lo) / (hi - lo), 1.0))
def _t(sec): sec = int(sec); return f"{sec//3600}:{sec%3600//60:02d}:{sec%60:02d}" if sec >= 3600 else f"{sec//60}:{sec%60:02d}"

def _score(d, age):
    """0–100. What's growing now: fresher, faster-growing videos rank above big older hits. Tiny videos are penalised."""
    now = time.time(); ts = d.get("timestamp") or (time.mktime(time.strptime(d["upload_date"], "%Y%m%d")) if d.get("upload_date") else now - 86400 * age)
    days = max((now - ts) / 86400, 0.3); v = d.get("view_count") or 0; dur = d.get("duration") or 0
    subs = d.get("channel_follower_count") or 0; likes = d.get("like_count") or 0; com = d.get("comment_count") or 0
    if subs and subs < 2000 and v > 100 * subs: subs = 0  # yt-dlp sometimes returns a bogus tiny follower count
    vpd = v / days; lr = likes / v if v else 0; cr = com / v if v else 0; out = v / subs if subs else 0
    s_reach = _lin(math.log10(v + 1), 3.5, 6.5) * 10          # 3k -> 0, 3 mln -> max
    s_vel = _lin(math.log10(vpd + 1), 2.5, 5.3) * 30          # 300/day -> 0, 200k/day -> max
    s_fresh = _lin(-days, -float(age), -0.3) * 15            # newer inside the selected age window -> more
    s_out = _lin(out, 0.05, 1.5) * 15 if subs else 5           # views vs channel size
    s_eng = _lin(lr, 0.008, 0.05) * 10 + (_lin(cr, 0.0005, 0.005) * 5 if v >= 1000 else 0)
    if 1200 <= dur <= 7200: s_len = 12
    elif 600 <= dur < 1200: s_len = 9
    elif dur > 7200: s_len = 6
    else: s_len = 3
    lf = bool(LONGFORM.search(d.get("title") or ""))
    if lf: s_len = min(s_len + 3, 15)
    hm = d.get("heatmap") or []; s_hm = 0; peaks = []; ratio = 0
    if hm:
        vals = [h["value"] for h in hm]; mean = sum(vals) / len(vals); ratio = max(vals) / mean if mean else 0
        s_hm = _lin(ratio, 1.3, 3.5) * 10
        top = sorted(hm, key=lambda h: -h["value"])
        for h in top:  # 3 distinct peaks at least 60 s apart, skip the intro
            t = int(h["start_time"])
            if t > 20 and all(abs(t - p) > 60 for p in peaks): peaks.append(t)
            if len(peaks) == 3: break
        peaks.sort()
    score = s_reach + s_vel + s_fresh + s_out + s_eng + s_len + s_hm
    if v < 10000: score *= 0.6  # tiny videos rarely produce viral clips
    cc = (d.get("license") or "").lower().startswith("creative commons")
    nclips = max(1, min(10, int(dur / 420) + (len(peaks) if ratio > 1.8 else 0)))
    pot = "wysoki" if score >= 65 else ("średni" if score >= 45 else "niski")
    # short reasons (max 3) + compact stat rows for the hover/tap popup
    why = []
    if vpd >= 5000: why.append(f"szybko rośnie: {_fmt(vpd)} wyświetleń dziennie")
    if s_fresh >= 7.5: why.append(f"świeży: opublikowany {days:.1f} dni temu")
    if subs and out >= 0.8 and v >= 10000: why.append(f"{out:.1f}× więcej wyświetleń niż subskrypcji – temat chwycił")
    if ratio > 1.8 and peaks: why.append("widzowie wracają do: " + ", ".join(_t(p) for p in peaks))
    if lr >= 0.04: why.append(f"bardzo dobre polubienia ({100*lr:.1f}%)")
    if lf and len(why) < 3: why.append("długa rozmowa – dużo materiału na klipy")
    if cc: why.append("licencja CC – można klipować z podaniem autora")
    st = [("Wyświetlenia", _fmt(v), v >= 100000), ("Dziennie", _fmt(vpd), vpd >= 5000),
          ("Polubienia", f"{100*lr:.1f}%" if v else "–", lr >= 0.03), ("Komentarze", _fmt(com) + (f" ({100*cr:.2f}%)" if v and com else ""), cr >= 0.002),
          ("Długość", _t(dur) if dur else "–", 600 <= dur <= 7200), ("Kanał", (_fmt(subs) + " subskr.") if subs else "brak danych", None)]
    if subs: st.append(("Wyśw./subskr.", f"{out:.1f}×", out >= 0.8))
    st.append(("Najczęściej odtwarzane", ", ".join(_t(p) for p in peaks) if peaks else "brak danych", bool(peaks) and ratio > 1.8))
    st.append(("Potencjał", f"{pot} · ok. {nclips} klip{'y' if 2 <= nclips <= 4 else ('' if nclips == 1 else 'ów')}", score >= 55))
    return {"id": d["id"], "url": f"https://www.youtube.com/watch?v={d['id']}", "title": d.get("title"), "channel": d.get("channel"),
            "thumb": f"https://i.ytimg.com/vi/{d['id']}/hqdefault.jpg", "views": v, "views_h": _fmt(v), "days": round(days, 1),
            "duration": dur, "subs": subs, "likes": likes, "comments": com, "vpd": round(vpd), "cc": cc, "peaks": peaks,
            "score": round(score), "why": why[:3] or ["solidne wyniki w swojej niszy"], "lang": d.get("language"),
            "stats": [{"k": k, "v": x, "ok": ok} for k, x, ok in st], "clips_est": nclips}

# One-letter words and "to"/"do"/"on" are shared with English, so they are not signals.
_PL_DIA = frozenset("ąćęłńóśźż")
_PL_STOP = frozenset("nie się że jest jak ale czy dla już tylko tego tej oraz przez bardzo może być gdy który która które którego której jego jej tym też sobie mnie więc jednak kiedy gdzie tutaj tam wszystko kto dlaczego jestem jesteś są została został jeszcze żeby jeśli albo niż przy przed pod nad bez zawsze nigdy teraz dzisiaj dziś coś ktoś naprawdę była było były był można trzeba wiem wiesz mają miał miała dlatego ponieważ czyli bądź tych nasz nasza nasze naszym naszej będzie będą proszę dziękuję na od za ze co".split())
_EN_STOP = frozenset("the and you your with this that from they them what when where have has was were are for not but can will just about into than then been would could there here how why who which their our my because really very its of is it we he she his her if so be these those over after before also more most other such only too him had having being through during without between against dont doesnt didnt cant wont isnt arent wasnt werent youre theyre thats whats heres theres ive youve theyve im".split())
_WORD = re.compile(r"[a-ząćęłńóśźż]+(?:-[a-ząćęłńóśźż]+)*", re.I)
_POLSK = re.compile(r"\bpolsk\w*", re.I)
_LANG_SKIP = {"", "und", "zxx", "mul", "none", "null", "unknown", "xx"}

def _stats(text):
    low = (text or "").lower().replace("’", "").replace("'", "").replace("`", "")
    letters = [c for c in low if c.isalpha()]
    dia = sum(c in _PL_DIA for c in letters)
    words = _WORD.findall(low)
    pl = sum(w in _PL_STOP for w in words) + (2 if _POLSK.search(low) else 0)
    en = sum(w in _EN_STOP for w in words)
    return pl, en, dia, len(letters), len(words)

def _decide(pl, en, dia, nlet, nwords):
    """'pl', 'en', or None. None means not confident."""
    if nlet < 2: return None
    ratio = dia / nlet
    if dia >= 1 and en == 0 and (ratio >= 0.02 or pl >= 1 or dia >= 2): return "pl"
    if ratio >= 0.03 and pl >= en: return "pl"
    if pl >= 2 and pl > en: return "pl"
    if pl >= 1 and dia >= 1 and pl >= en: return "pl"
    if en >= 2 and en > pl and ratio < 0.02: return "en"
    if en >= 1 and pl == 0 and dia == 0 and nwords >= 2: return "en"
    if pl >= 1 and en == 0 and nwords >= 3: return "pl"
    return None

def text_lang(title, description="", channel=""):
    """Cheap pl/en detector: Polish diacritic ratio and stopwords, title weighted over the description."""
    raw = [_stats(title), _stats(channel), _stats(description)]
    hit = _decide(*raw[0])
    if hit: return hit
    pl = en = dia = nlet = nwords = 0
    for w, (p, e, d, nl, nw) in zip((3, 2, 1), raw):
        pl += w * min(p, 4); en += w * min(e, 4); dia += d; nlet += nl; nwords += nw
    return _decide(pl, en, dia, nlet, nwords)

def meta_lang(d):
    """yt-dlp 'language' when it is a real code, else title + description + channel."""
    raw = d.get("language")
    if raw is None: raw = d.get("lang")
    code = str(raw or "").replace("_", "-").split("-")[0].lower().strip()
    if code not in _LANG_SKIP: return code
    return text_lang(d.get("title"), d.get("description"), d.get("channel") or d.get("uploader") or "")

def select_by_lang(rows, lang, limit=15):
    """Drop a confident other language. Unknowns fill the list only after matches, and only up to limit."""
    lang = "en" if lang == "en" else "pl"
    yes, unk = [], []
    for r in rows:
        code = meta_lang(r)
        if code == lang: yes.append(r)
        elif not code: unk.append(r)
    yes.sort(key=lambda r: -r.get("score", 0))
    unk.sort(key=lambda r: -r.get("score", 0))
    limit = max(0, int(limit))
    yes = yes[:limit]
    return yes + unk[:limit - len(yes)]

PL_TARGET = 8  # healthy Polish list; below this we widen age, then lower the view floor

def _attempts(lang, age, mv):
    """(age, min_views, note) tried in order. English stays on the user's filters."""
    age = 7 if int(age) <= 7 else (30 if int(age) <= 30 else 365)
    mv = max(0, int(mv or 0))
    if lang != "pl":
        return [(age, mv, "")]
    steps = [(age, mv, "")]
    def add(a, v, note):
        if (a, v) not in [(s[0], s[1]) for s in steps]:
            steps.append((a, v, note))
    if age < 30:
        add(30, mv, "Mało polskich filmów z ostatnich 7 dni — pokazuję też z ostatnich 30 dni.")
    if age < 365:
        add(365, mv, "Mało polskich filmów z ostatniego miesiąca — pokazuję też z ostatniego roku.")
    if mv > 5000:
        add(steps[-1][0], 5000, "Za mało polskich filmów — obniżam minimum wyświetleń do 5 tys.")
    if steps[-1][1] > 0:
        add(steps[-1][0], 0, "Za mało polskich filmów — pokazuję też filmy poniżej progu wyświetleń.")
    return steps

def _candidates(entries, lang, limit):
    """Entries already sorted by _pre. For Polish, open Polish and unknown titles first and skip confident English ones."""
    if lang != "pl":
        return entries[:limit]
    pl, unk = [], []
    for e in entries:
        code = meta_lang(e)
        if code == "pl": pl.append(e)
        elif not code: unk.append(e)
    return (pl + unk)[:limit]

def _load():
    try: return json.loads(CACHE_F.read_text(encoding="utf-8"))
    except Exception: return {}

def _pass(queries, lang, age, cc, mv, deep_n, skip):
    """One search at this age and view floor. Watch-page titles decide the language, not the search snippet."""
    HL["v"] = lang
    flog("search", queries, lang, age, cc, mv)
    jobs = [(q, 2, 30) for q in queries] + [(q, 3, 12) for q in queries]  # >20 min and 4-20 min
    with ThreadPoolExecutor(4) as ex: lists = list(ex.map(lambda a: _flat(a[0], age, a[1], cc, a[2]), jobs))
    seen = {}
    for L in lists:
        for e in L:
            if e.get("id") and e["id"] not in seen and (e.get("duration") or 0) >= 300 \
               and (e.get("view_count") is None or e["view_count"] >= mv * 0.7): seen[e["id"]] = e
    ordered = [e for e in sorted(seen.values(), key=lambda e: _pre(e, age), reverse=True) if e["id"] not in skip]
    cands = _candidates(ordered, lang, deep_n)
    for e in cands: skip.add(e["id"])
    with ThreadPoolExecutor(6 if (os.cpu_count() or 4) >= 8 else 3) as ex: dl = list(ex.map(lambda e: _deep(e["id"]), cands))
    for e, d in zip(cands, dl):  # primary title from the watch page; search title only if that one is missing
        if d and e.get("title") and not d.get("title"): d["title"] = e["title"]
    deep = [d for d in dl if d]
    allv = deep + [{"id": e["id"], "title": e.get("title"), "channel": e.get("channel") or e.get("uploader"),
                    "description": e.get("description"), "language": e.get("language"), "duration": e.get("duration"),
                    "view_count": e.get("view_count"), "_flat": True} for e, d in zip(cands, dl) if not d]
    res = [_score(d, age) for d in allv]
    for r, d in zip(res, allv):
        if d.get("_flat"): r["why"].append("(brak szczegółów – ocena tylko z wyników wyszukiwania)")
        if d.get("description"): r["description"] = d["description"]
    res = [r for r in res if r["views"] >= mv]
    pool = [r for r in res if r["days"] <= age + 1.5 and (r["cc"] or not cc)]
    if not pool and lang != "pl": pool = [r for r in res if r["cc"] or not cc]  # English may ignore age; Polish widens in _attempts
    res = select_by_lang(pool, lang, deep_n)
    for r in res: r.pop("description", None)
    return res, set(seen), len(deep)

def search(topic="", preset="", lang="pl", age=7, cc=False, top=15, min_views=20000):
    lang = "en" if lang == "en" else "pl"
    queries = build_queries(topic, preset, lang)
    steps = _attempts(lang, age, min_views)
    key = json.dumps([queries, lang, steps[0][0], bool(cc), steps[0][1]], ensure_ascii=False)
    with _lock: c = _load()
    if key in c and time.time() - c[key]["t"] < TTL and c[key]["r"].get("results"): return {**c[key]["r"], "cached": True}
    t0 = time.time(); ERRORS.clear(); BOT["hit"] = False; HL["v"] = lang; flog("search", queries, lang, steps[0][0], cc)
    merged, seen_ids, skip, note, deep_n = {}, set(), set(), "", 0
    for i, (age_i, mv_i, step_note) in enumerate(steps):
        if BOT["hit"]: break
        limit = top if lang != "pl" else (24 if i == 0 else 12)
        res, ids, n_deep = _pass(queries, lang, age_i, cc, mv_i, limit, skip)
        seen_ids |= ids; deep_n += n_deep
        before = len(merged)
        for r in res: merged.setdefault(r["id"], r)
        if step_note and len(merged) > before: note = step_note
        polish = sum(1 for r in merged.values() if meta_lang(r) == "pl")
        if lang != "pl" or polish >= PL_TARGET: break
    res = select_by_lang(list(merged.values()), lang, top)
    out = {"results": res, "found": len(seen_ids), "deep": deep_n, "secs": round(time.time() - t0, 1), "queries": queries,
           "note": note, "t": time.time(), "errors": list(dict.fromkeys(ERRORS))[:5]}
    flog(f"done found={len(seen_ids)} deep={deep_n} results={len(res)} note={bool(note)} errors={len(ERRORS)} in {out['secs']}s")
    if not res: return {**out, "cached": False}  # never cache empty results
    with _lock:
        c = {k: v for k, v in _load().items() if time.time() - v["t"] < TTL}; c[key] = {"t": time.time(), "r": out}
        CACHE_F.parent.mkdir(exist_ok=True); CACHE_F.write_text(json.dumps(c, ensure_ascii=False), encoding="utf-8")
    return {**out, "cached": False}

if __name__ == "__main__":
    r = search(*(sys.argv[1:2] or [""]), preset="podcasty", lang=(sys.argv[2] if len(sys.argv) > 2 else "pl"))
    print(r["secs"], r["found"], r["deep"])
    for x in r["results"][:8]: print(x["score"], x["views_h"], x["days"], x["title"][:70], "|", "; ".join(x["why"]))


def diagnose():
    """Small self-test for the Ustawienia → Diagnostyka button. Returns list of (name, ok, details)."""
    out = []
    rc, o, e = ytdlp(["--version"], 30); out.append(("yt-dlp", rc == 0, (o.strip() or e)[:300]))
    import shutil
    for exe in ("ffmpeg", "deno"):
        p = shutil.which(exe)
        if not p: out.append((exe, False, f"nie znaleziono {exe} w PATH")); continue
        try:
            r = subprocess.run([p, "-version" if exe == "ffmpeg" else "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=20, **NOWIN)
            out.append((exe, r.returncode == 0, (r.stdout or r.stderr).splitlines()[0][:200] if (r.stdout or r.stderr) else p))
        except Exception as ex: out.append((exe, False, repr(ex)))
    ERRORS.clear(); BOT["hit"] = False
    rc, o, e = ytdlp(["--extractor-args", "youtube:lang=en", "--flat-playlist", "-J", "ytsearch3:podcast wywiad"], 60); e = explain(e)
    E = _entries(o) if rc == 0 else []
    out.append(("Wyszukiwanie YouTube", bool(E), f"{len(E)} wyników: " + "; ".join((x.get('title') or '')[:40] for x in E) if E else e))
    t = time.time(); d = _deep(E[0]["id"]) if E else None
    out.append(("Szczegóły filmu / pobieranie", bool(d), f"{d['title'][:50]} · {d.get('view_count')} wyśw. · {round(time.time()-t,1)} s" if d else (ERRORS[-1] if ERRORS else "brak filmu do sprawdzenia")))
    BOT["hit"] = False
    ck = _ck(); out.append(("Ciasteczka", True, "plik cookies.txt" if ck[:1] == ["--cookies"] else (f"z przeglądarki: {ck[1]}" if ck else "wyłączone")))
    out.append(("Python", True, sys.version.split()[0] + " · " + sys.executable))
    flog("diagnose", out)
    return [{"name": n, "ok": ok, "info": i} for n, ok, i in out]
