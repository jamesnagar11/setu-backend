"""Bounded campus vocabulary. Only expands search terms, never supplies facts."""

import re
from functools import lru_cache

# Ambiguous terms retain their literal alternative. Multiword alternatives
# narrow the academic sense without hardcoding questions, sources or answers.
GROUPS = (
    ("lab", "laboratory", "laboratories", "प्रयोगशाला", "लैब"),
    ("equipment", "equipments", "उपकरण", "उपकरणों"),
    ("model", "मॉडल"),
    ("course", "courses", "विषय", "विषयों", "कोर्स"),
    ("ordinance", "ordinances", "अध्यादेश"),
    ("section", "clause", "धारा", "खंड"),
    ("additional", "extra", "अतिरिक्त"),
    ("rule", "rules", "नियम", "नियमों"),
    ("system", "systems", "सिस्टम"),
    ("software", "सॉफ्टवेयर", "सॉफ़्टवेयर"),
    ("year", "वर्ष", "साल"),
    ("room", "rooms", "कमरे", "कमरा", "कमरों"),
    ("student", "students", "छात्र", "छात्रों", "विद्यार्थी"),
    ("networking", "नेटवर्किंग"),
    ("training", "ट्रेनिंग", "प्रशिक्षण"),
    (
        "undergraduate programmes",
        "undergraduate programs",
        "branches",
        "branch",
        "specializations",
        "ब्रांच",
        "शाखाएं",
    ),
    (
        "undergraduate programmes",
        "undergraduate programs",
        "programmes",
        "programs",
        "programme",
        "program",
    ),
    ("b tech", "btech", "b. tech", "बीटेक", "bachelor of technology"),
    (
        "placements",
        "placement",
        "recruiters",
        "recruit",
        "recruits",
        "recruiting",
        "प्लेसमेंट",
    ),
    ("companies", "company", "employers", "कंपनियां", "कंपनी", "कंपनियों"),
    ("fees", "fee", "फीस", "शुल्क"),
    ("hostel", "hostels", "छात्रावास", "हॉस्टल"),
    ("admission", "admissions", "प्रवेश"),
    ("scholarship", "scholarships", "छात्रवृत्ति"),
    ("forms", "form", "फॉर्म"),
    ("email", "mail", "e mail", "ईमेल", "मेल"),
    ("contact", "contacts", "reach", "संपर्क", "sampark"),
    ("phone", "telephone", "mobile", "फोन", "मोबाइल"),
    ("director", "निदेशक", "डायरेक्टर"),
    ("chairman", "chairperson", "chairs", "अध्यक्ष"),
    ("board", "मंडल", "बोर्ड"),
    ("governors", "governing", "शासी"),
    ("committee", "समिति"),
    ("office", "कार्यालय"),
    ("address", "पता"),
    ("department", "विभाग", "डिपार्टमेंट"),
    ("postgraduate", "pg", "p g", "स्नातकोत्तर"),
    ("undergraduate", "ug", "स्नातक"),
    ("vision", "दृष्टि", "विजन", "लक्ष्य", "aim", "aims"),
    ("computer", "computing", "कंप्यूटर", "कम्प्यूटर"),
    ("science", "विज्ञान"),
    ("engineer", "engineers", "engineering", "इंजीनियर", "इंजीनियरिंग"),
    ("start", "started", "established", "founded", "शुरू", "स्थापना", "shuru"),
    ("mission", "मिशन"),
    ("priority", "priorities", "प्राथमिकता", "प्राथमिकताएं"),
    ("electronics", "इलेक्ट्रॉनिक्स"),
    ("communication", "संचार"),
    ("period", "term", "duration", "tenure", "कार्यकाल", "अवधि"),
    ("accommodation", "accomodation", "booking", "lodging", "आवास"),
    ("application", "apply", "आवेदन"),
    ("deadline", "last date", "अंतिम"),
    ("procedure", "process", "प्रक्रिया"),
    ("document", "documents", "दस्तावेज", "दस्तावेज़"),
    ("certificate", "प्रमाणपत्र"),
    ("lost", "missing", "खो", "खोया", "gum", "khoya"),
    ("replacement", "duplicate", "reissue", "प्रतिलिपि"),
    ("identity", "id", "पहचान"),
    ("card", "कार्ड"),
    ("mess", "मेस"),
)
ALIASES = {word: group for group in GROUPS for word in group}
FILLERS = {
    "kaisi",
    "kaisa",
    "kaise",
    "hote",
    "hoti",
    "milta",
    "karo",
    "karen",
    "hoga",
    "karein",
    "बनाना",
    "करते",
    "होते",
    "होती",
    "बताइये",
    "हमें",
    "इन",
    "हम",
    "लिये",
    "होगी",
    "होना",
    "किया",
    "kaunsi",
    "kaunse",
    "kisse",
    "kisko",
    "kis",
    "kisne",
    "karu",
    "karna",
    "karni",
    "karta",
    "kare",
    "kre",
    "kar",
    "baat",
    "sir",
    "pe",
    "cheez",
    "yahan",
    "kab",
    "kitne",
    "wala",
    "wali",
    "wale",
    "naam",
    "bata",
    "bataiye",
    "milega",
    "mera",
    "meri",
    "uska",
    "unka",
    "unki",
    "unke",
    "uski",
    "please",
    "send",
    "give",
    "name",
    "किसे",
    "किसने",
    "बताइए",
    "बताएं",
    "करें",
    "कितना",
    "कि",
    "नाम",
    "उनका",
    "उनकी",
    "उसका",
    "उसकी",
    "कब",
    "जानकारी",
    "भेजें",
    "सकते",
    "मैं",
    "करना",
    "कर",
    "रहा",
    "गया",
    "हूं",
    "hi",
    "hello",
    "hey",
    "uh",
    "um",
    "इस",
    "कॉलेज",
    "tell",
    "know",
    "available",
    "college",
    "university",
    "institute",
    "iiit",
    "bhagalpur",
    "mujhe",
    "kya",
    "hai",
    "hain",
    "ka",
    "ki",
    "ke",
    "ko",
    "mein",
    "me",
    "aur",
    "se",
    "liye",
    "konsi",
    "kaun",
    "kitna",
    "kitni",
    "batao",
    "हैं",
    "है",
    "क्या",
    "सा",
    "को",
    "से",
    "पर",
    "का",
    "किस",
    "लिए",
    "होता",
    "हुआ",
    "इसमें",
    "वो",
    "होगा",
    "और",
    "भी",
    "तो",
    "एक",
    "कैसे",
    "चाहिए",
    "कितनी",
    "कितने",
    "मुझे",
    "बताओ",
    "की",
    "के",
    "में",
    "कौन",
    "सी",
}
WORD = re.compile(r"[\w\u0900-\u097f]+")


@lru_cache(maxsize=1)
def stopwords():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    return ENGLISH_STOP_WORDS | FILLERS


LETTER_NAMES = dict(
    zip(
        [
            "ए",
            "बी",
            "सी",
            "डी",
            "ई",
            "एफ",
            "जी",
            "एच",
            "आई",
            "जे",
            "के",
            "एल",
            "एम",
            "एन",
            "ओ",
            "पी",
            "क्यू",
            "आर",
            "एस",
            "टी",
            "यू",
            "वी",
            "डब्ल्यू",
            "एक्स",
            "वाई",
            "ज़ेड",
        ],
        "abcdefghijklmnopqrstuvwxyz",
        strict=True,
    )
)
LETTER_NAMES.update({"जेड": "z", "एफ़": "f", "ऐ": "a"})
LETTER_PATTERN = re.compile("|".join(sorted(LETTER_NAMES, key=len, reverse=True)))


def initialism(word):
    parts = LETTER_PATTERN.findall(word)
    if 2 <= len(parts) <= 8 and "".join(parts) == word:
        return "".join(LETTER_NAMES[p] for p in parts)
    return word


def abbreviations(body):
    # Index initials of adjacent capitalized terms without changing cited text.
    tokens = re.findall(r"(?:\b[A-Z][a-z]{2,}[ -]){2,5}[A-Z][a-z]{2,}\b", body[:4096])
    return " ".join(dict.fromkeys("".join(re.findall("[A-Z]", t)) for t in tokens))


# Consonant keys for borrowed technical words. Look up actual corpus spellings
# instead of inventing translations. Never use these keys as evidence.
_CONSONANTS = str.maketrans(
    {
        c: v
        for chars, v in (
            ("कखक़ख़", "k"),
            ("गघ", "g"),
            ("चछशषस", "s"),
            ("जझज़", "j"),
            ("टठतथ", "t"),
            ("डढदधड़", "d"),
            ("णनं", "n"),
            ("प", "p"),
            ("बभ", "b"),
            ("फफ़", "f"),
            ("म", "m"),
            ("य", "y"),
            ("र", "r"),
            ("ल", "l"),
            ("व", "v"),
            ("ह", "h"),
        )
        for c in chars
    }
)


@lru_cache(maxsize=32768)
def sound(token):
    x = token.casefold().translate(_CONSONANTS)
    x = re.sub("g(?=[iye])", "j", x).replace("y", "")
    x = (
        re.sub("tion|sion", "sn", x)
        .replace("ph", "f")
        .replace("sh", "s")
        .replace("ch", "s")
    )
    x = (
        re.sub("c(?=[iye])", "s", x)
        .replace("c", "k")
        .replace("w", "v")
        .replace("x", "ks")
    )
    x = re.sub("[^b-df-hj-np-tv-z]", "", x)
    return re.sub(r"(.)\1+", r"\1", x)


def possible_keys(token):
    key = sound(token)
    # Borrowed words have several conventional spellings. Restrict
    # substitutions to longer keys and require a corpus match.
    keys = [key]
    if len(key) >= 5 and "j" in key:
        keys.append(key.replace("j", "s"))
    return keys


def phonetic_index(db):
    db.execute(
        "CREATE TABLE phonetic(key TEXT,token TEXT,frequency INTEGER,PRIMARY KEY(key,token)) WITHOUT ROWID"
    )
    from collections import Counter

    counts = Counter()
    for body, label in db.execute("SELECT body,heading FROM docs"):
        counts.update(set(re.findall(r"\b[a-z]{4,30}\b", (body + " " + label).lower())))

    def records():
        for term, freq in counts.most_common(80000):
            for key in {sound(term), sound(term.replace("ch", "k"))}:
                if len(key) >= 3:
                    yield key, term, freq

    db.executemany("INSERT INTO phonetic VALUES(?,?,?)", records())


def phonetic_terms(db, query, *, with_ambiguous=False):
    if (
        not re.search("[ऀ-ॿ]", query)
        or not db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='phonetic'"
        ).fetchone()
    ):
        return ({}, {}) if with_ambiguous else {}
    out = {}
    ambiguous = {}
    for group in groups(query):
        token = group[0]
        if len(group) > 1 or not re.search("[ऀ-ॿ]", token):
            continue
        key = sound(token)
        if len(key) < 3:
            continue
        matches = []
        for candidate in possible_keys(token):
            matches = db.execute(
                "SELECT token FROM phonetic WHERE key=? ORDER BY frequency DESC, token LIMIT 4",
                (candidate,),
            ).fetchall()
            if matches:
                break
        if 0 < len(matches) <= 3:
            out[token] = tuple(t for (t,) in matches)
        elif matches:
            ambiguous[token] = tuple(t for (t,) in matches[:3])
    # Only use ambiguous keys as a conjunction. A common consonant skeleton
    # cannot by itself give any candidate an exact lexical match.
    if len(out) + len(ambiguous) < 2:
        ambiguous.clear()
    return (out, ambiguous) if with_ambiguous else out


def groups(query):
    # Preserve acronyms in code-switched speech. Expand adjacent initials only.
    query = re.sub(
        r"(?<!\w)(?:[A-Za-z]\.\s*){2,}",
        lambda m: "".join(re.findall("[A-Za-z]", m[0])) + " ",
        query,
    )
    words = WORD.findall(re.sub(r"(?i)\bb\s*\.?\s*tech\b", "btech", query.casefold()))
    result = []
    for word in words:
        if word in stopwords():
            continue
        short = initialism(word)
        group = ALIASES.get(word, (short, word) if short != word else (word,))
        if group not in result:
            result.append(group)
        if len(result) == 24:
            break
    return result


def variants(query):
    terms = groups(query)
    return [t for t in terms if len(t) > 1]


def expanded(query):
    extra = [t[0] for t in variants(query) if t[0] not in query.casefold()][:3]
    return query + " (" + ", ".join(extra) + ")" if extra else query


# Cache only the small shared vocabulary, never entire conversation strings.
@lru_cache(maxsize=2048)
def literal(text):
    return words(text)


def words(text):
    return " " + " ".join(WORD.findall(text.casefold())) + " "


def coverage(terms, text):
    value = words(text)
    return sum(
        any(
            (literal(word) if word in ALIASES else words(word)) in value
            for word in group
        )
        for group in terms
    )


def focus(terms, text):
    value = words(text)
    # Prefer a window containing multiple query concepts together. Distinct
    # matches break ties before raw frequency so repeated labels cannot win.
    matched = [
        [w for w in group if (literal(w) if w in ALIASES else words(w)) in value]
        for group in terms
    ]
    return (
        sum(bool(m) for m in matched),
        sum(len(m) for m in matched),
        sum(len(w.split()) for m in matched for w in m),
    )
