// node run-tilawa.mjs lite|full  → tilawa-<tier>.jsonl: every checker event per utterance, in a declared one-ayah passage.
import { createTilawa } from "@tilawa/core/node";
import { readFileSync, writeFileSync, appendFileSync } from "node:fs";

const tier = process.argv[2] ?? "lite";
const items_f = process.argv[3] ?? "items.jsonl"; const out = (process.argv[4] ?? "") + `tilawa-v5pron-${tier}.jsonl`;
writeFileSync(out, "");
const tilawa = await createTilawa({ tier, threads: 4, cacheDir: "./cache", telemetry: false });
const items = readFileSync(items_f, "utf8").trim().split("\n").map((l) => JSON.parse(l));
let n = 0;
const t0 = Date.now();
for (const it of items) {
  const buf = readFileSync("../tilawa-v3-eval/" + it.clip);
  const pcm = new Float32Array(buf.buffer, buf.byteOffset, buf.byteLength / 4);
  const s = tilawa.startMemorization({ surah: it.surah, fromAyah: it.ayah, toAyah: it.ayah }, { pronunciation: true });
  const events = [];
  s.subscribe((e) => { if (e.type === "checker") events.push({ id: e.id, state: e.state, cls: e.errorClass, w: e.location, conf: e.confidence }); });
  await s.pushAudio(pcm, 16000);
  await s.pushAudio(new Float32Array(16000), 16000); // a second of quiet after, as a reciter stops
  await s.end();
  const final = s.mistakes().map((e) => ({ id: e.id, state: e.state, cls: e.errorClass, w: e.location }));
  s.dispose();
  appendFileSync(out, JSON.stringify({ set: it.set, id: it.id, events, final }) + "\n");
  if (++n % 200 === 0) console.log(n, `${((Date.now() - t0) / 1000).toFixed(0)} s`);
}
await tilawa.dispose();
console.log("done", n);
