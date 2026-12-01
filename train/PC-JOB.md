# Job 4 on Basel's PC: train our own listening model

For a Claude session on the PC (RTX 4070 Ti Super, Windows with WSL). Read `DECISIONS.md` first: it says what
the model learns from, what is kept apart, and when it is good enough. Do not add any data source it does
not list.

## What is on the Mac, shared at `\\192.168.1.11\Public` (Basel's Public folder)

- `ear-job.zip`: this folder (`train/` of quran-word-align): `manifest.csv` (855,433 ayahs; the `split`
  column says train, test, measured or unused), `prepare_clips.py`, `check_clips.py`, `ear.yaml`, `upstream/`
  (Abdou's MIT training code, untouched).
- `ear-audio/`: the recordings, `mp3quran-<read id>/<surah>.mp3`, 15,687 files, 223 GB.

## Steps

1. **Copy** `ear-audio/` to the PC's own disk (for example `/data/ear-audio` in WSL). It is large: over
   wired network about an hour, over Wi-Fi several. Use a copy that can resume (robocopy /Z or rsync).
2. **Code:** use job 2's code tree (`/mnt/c/muallim-work/job2/quran-asr-tiny/code`): upstream, plus job 2's
   `audio.py` that mixes in the recorded noise. The `init_from` lines job 2 added to `train.py` are not
   used: `ear.yaml` has none, so the model starts from random weights. Check this in the first lines of the
   training log: it must not say "fine-tuning from".
   Add to `audio.py`, while training only: pad each clip with 0 to 1.5 s of quiet or room noise at random,
   before and after (`DECISIONS.md` section 5: a model trained on tight clips hears sounds in silence).
3. **Cut the clips** (`/opt/asr` environment):
   `python prepare_clips.py manifest.csv /data/ear-audio /data/ear --workers 12`
   The output is about 1,900 h of training and 280 h of test and measured clips, as 16 kHz FLAC, about 120 GB.
4. **Check the clips:** `pip install quran-word-align` (PyPI, 0.4.0), then
   `python check_clips.py /data/ear --workers 16`. It drops the ~1% of clips whose audio does not say their
   label. It runs on the CPU; on the Mac, 4,000 clips took 8 minutes with 8 workers.
5. **Train:** `python train.py --config ear.yaml` from the code tree. 14 epochs, about two days. It can be
   paused and resumed (see upstream/README.md).
6. **Measure** on `manifests/ear/test.jsonl` and `measured.jsonl`, per riwayah and per reciter, against
   quran-asr-tiny on the same clips. Also measure in noise, as `check_noisy.py` did in job 2.
7. **Export** int8 ONNX (`export.py`). Bring back `model.int8.onnx`, `tokens.txt` and a short
   `RESULTS.md` to the Mac, into `~/quran-word-align-v3/from-pc/job4-ear/`.

## Do not

- Start from `model.pt` or any other trained weights.
- Use Iqra'Eval, Quran Lab or QUA data, or Basel's recordings, for training.
- Publish the model. Basel decides its name and when to publish.
