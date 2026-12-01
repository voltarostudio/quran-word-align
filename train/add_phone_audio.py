"""Put job 4's phone audio into a code tree (PC-JOB.md step 2): copies ear_audio.py into quran_asr/ and
makes data.py call ear_audio.augment in place of audio.augment. Safe to run twice; keeps the file's line
endings (the PC's tree has Windows ones).

    python add_phone_audio.py /mnt/c/muallim-work/job2/quran-asr-tiny/code
"""
import shutil
import sys
from pathlib import Path

tree = Path(sys.argv[1])
pkg = tree / "quran_asr"
if "def _recorded_noise" not in (pkg / "audio.py").read_text(encoding="utf-8"):
    sys.exit("quran_asr/audio.py is upstream's, not job 2's (no recorded noise): use job 2's tree")
shutil.copy(Path(__file__).with_name("ear_audio.py"), pkg / "ear_audio.py")
data = pkg / "data.py"
src = data.read_bytes().decode("utf-8")
changes = [("from . import audio, features, text", "from . import audio, ear_audio, features, text"),
           ("wave = audio.augment(wave, self.augment_cfg, rng)", "wave = ear_audio.augment(wave, self.augment_cfg, rng)")]
for old, new in changes:
    if new in src:
        continue
    if src.count(old) != 1:
        sys.exit(f"data.py is not as expected: {old!r} found {src.count(old)} times")
    src = src.replace(old, new)
data.write_bytes(src.encode("utf-8"))
print("phone audio added to", tree)
