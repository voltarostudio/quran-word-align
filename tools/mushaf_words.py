"""Make quran_word_align/data/<riwayah>-words.json from the King Fahd Complex's developer package.

  python tools/mushaf_words.py hafs  kfgqpc_hafs_v30.zip
  python tools/mushaf_words.py warsh kfgqpc_warsh_v30.zip
  python tools/mushaf_words.py qalun kfgqpc_qalun_v30.zip
  python tools/mushaf_words.py shubah kfgqpc_shubah_v30.zip
  python tools/mushaf_words.py bazzi kfgqpc_bazzi_v30.zip
  python tools/mushaf_words.py susi kfgqpc_susi_v30.zip
  python tools/mushaf_words.py duri UthmanicDouri_v2-0.zip

The packages are the Complex's own (https://qurancomplex.gov.sa/quran-dev/, version 3.0; al-Duri's is
version 2.0, the latest the Complex gives), checked
against their SHA-256 below. Each ayah's text is split into words at its spaces, unchanged: the ayah
number is left out, and a ۞ that stands before a word is kept with it, as the mushaf prints them.
Words are numbered from 1 in each ayah, and ayahs are numbered as that riwayah's mushaf numbers them.
No word is typed by hand: every one is the package's.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import zipfile

# riwayah: (the JSON in the package, its SHA-256, where the Complex gives it, the field with each ayah's text)
PACKAGES = {
    "hafs": ("kfgqpc_hafs_v30-data/kfgqpc_hafs_v30.json",
             "227e6b1564d980f2bd09c2c35ebfb0330ac268c79a7c247cd1ab665bc635f245",
             "https://download.qurancomplex.gov.sa/resources_dev/kfgqpc_hafs_v30.zip", "aya_text_unicode"),
    "warsh": ("kfgqpc_warsh_v30-data/kfgqpc_warsh_v30.json",
              "d79b0e9d71696e6967a8f9051e62da87e3ad797e76c6b9d931d66fcf7739bbda",
              "https://download.qurancomplex.gov.sa/resources_dev/kfgqpc_warsh_v30.zip", "aya_text_unicode"),
    "qalun": ("kfgqpc_qalun_v30-data/kfgqpc_qalun_v30.json",
              "32552185fda5520eb4cae741cc01162dc866fe3a224d921f4c182de4a7b965d9",
              "https://download.qurancomplex.gov.sa/resources_dev/kfgqpc_qalun_v30.zip", "aya_text_unicode"),
    "shubah": ("kfgqpc_shubah_v30-data/kfgqpc_shubah_v30.json",
               "e2ec0e48dd0126716095cbe05627221863afce295c2894e151ea9cc8dbd36288",
               "https://download.qurancomplex.gov.sa/resources_dev/kfgqpc_shubah_v30.zip", "aya_text_unicode"),
    "bazzi": ("kfgqpc_bazzi_v30-data/kfgqpc_bazzi_v30.json",
              "5470010041ba2822385571feb5616a344827b7f8a43a0849b70346247680172b",
              "https://download.qurancomplex.gov.sa/resources_dev/kfgqpc_bazzi_v30.zip", "aya_text_unicode"),
    "susi": ("kfgqpc_susi_v30-data/kfgqpc_susi_v30.json",
             "c202fee4c08426b042240e5a530cd2b459fcf072f77aef4da09f6f823701714e",
             "https://download.qurancomplex.gov.sa/resources_dev/kfgqpc_susi_v30.zip", "aya_text_unicode"),
    # Version 2.0: the text is in the field aya_text, and each ayah's number is one glyph of the
    # font's own (a code point from U+FB50 on) instead of ۝ and digits.
    "duri": ("UthmanicDouri_v2-0 data/DouriData_v2-0.json",
             "84e5569790f96b05896b8f44ebe8d82d98377a929ac0e87dd8af4dbec52cb0c1",
             "https://download.qurancomplex.gov.sa/resources_dev/UthmanicDouri_v2-0.zip", "aya_text"),
}
OUT = Path(__file__).parent.parent / "quran_word_align" / "data"


def split(text: str) -> list[str]:
    words: list[str] = []
    for w in text.replace("\xa0", " ").split(" "):
        if not w or w.startswith("۝") or ord(w[0]) >= 0xFB50:      # the ayah number
            continue
        if words and words[-1] == "۞":
            words[-1] += " " + w
        else:
            words.append(w)
    return words


def make(riwayah: str, package: Path) -> Path:
    member, digest, url, field = PACKAGES[riwayah]
    if hashlib.sha256(package.read_bytes()).hexdigest() != digest:
        raise SystemExit(f"{package} is not the Complex's package ({url})")
    with zipfile.ZipFile(package) as z:
        ayahs = json.loads(z.read(member).decode("utf-8-sig"))
    words = {f"{a['sura_no']}:{a['aya_no']}": [[i + 1, w] for i, w in enumerate(split(a[field]))]
             for a in ayahs}
    out = OUT / f"{riwayah}-words.json"
    out.write_text(json.dumps(words, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(make(sys.argv[1], Path(sys.argv[2])))
