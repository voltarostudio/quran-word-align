"""mp3quran.net's recordings: which there are, and the riwayah of each.

Two lists: the recordings with mp3quran's own ayah timings (api/v3/ayat_timing/reads), and every
recording (api/v3/reciters, one "moshaf" for each). The ayahs are found from the audio, so a recording
without ayah timings is aligned as well.
"""

from __future__ import annotations

import json
import re
import urllib.request

API = "https://www.mp3quran.net/api/v3"
USER_AGENT = "quran-word-align (github.com/voltarostudio/quran-word-align)"

# mp3quran's names of the riwayat this tool has the King Fahd Complex's mushaf of, whole. A name that
# only begins like one is another riwayah: al-Duri of al-Kisa'i, al-Bazzi and Qunbul together, Warsh by
# way of al-Asbahani. "المصحف المجود" is Hafs, recited mujawwad (slow, with repeats, which the aligner
# follows). Qalun by way of Abu Nashit and Warsh by way of al-Azraq are the ways the Complex prints.
RIWAYAT_NAMES = {
    "حفص عن عاصم": "hafs", "المصحف المجود": "hafs",
    "ورش عن نافع": "warsh", "ورش عن نافع من طريق الأزرق": "warsh",
    "قالون عن نافع": "qalun", "قالون عن نافع من طريق أبي نشيط": "qalun",
    "شعبة عن عاصم": "shubah",
    "البزي عن ابن كثير": "bazzi",
    "السوسي عن أبي عمرو": "susi",
    "الدوري عن أبي عمرو": "duri",
}


def get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def riwayah_of(rewaya: str) -> str | None:
    """The riwayah of mp3quran's name for it, or None. A note in dashes (-التوسط-, a choice of madd
    length the mushaf's letters do not show) and a leading "برواية" are left out. A recitation "بالجمع",
    every way of reading a word said in turn, is not the mushaf's words once each: None."""
    if "بالجمع" in rewaya:
        return None
    name = re.sub(r"\s+", " ", rewaya).strip()
    name = re.sub(r"^برواية ", "", name)
    name = re.sub(r" ?-[^-]*-$", "", name).strip()
    return RIWAYAT_NAMES.get(name)


def reads() -> dict[int, dict]:
    """read id → {"id", "name", "rewaya", "folder_url", "surahs", "timed"}: every recording on
    mp3quran.net, in Arabic, `timed` when mp3quran gives its ayah timings."""
    timed = {r["id"]: r for r in json.loads(get(f"{API}/ayat_timing/reads"))}
    out = {}
    for reciter in json.loads(get(f"{API}/reciters?language=ar"))["reciters"]:
        for m in reciter["moshaf"]:
            rewaya = m["name"].rsplit(" - ", 1)[0]
            out[m["id"]] = {"id": m["id"], "name": reciter["name"], "rewaya": rewaya, "folder_url": m["server"],
                            "surahs": [int(s) for s in m["surah_list"].split(",") if s], "timed": False}
    for read_id, r in timed.items():
        out[read_id] = {**out.get(read_id, {"surahs": list(range(1, 115))}), "id": read_id, "name": r["name"],
                        "rewaya": r["rewaya"], "folder_url": r["folder_url"], "timed": True}
    return out
