// node run-basel.mjs lite|full jobs.json out.jsonl [pron=1]: Basel's planted-mistake takes, memorization mode, Pronunciation Mode on.
import { createTilawa, readWav } from "@tilawa/core/node";
import fs from "node:fs"; import path from "node:path";
const [tier, jobsFile, outFile, pron = "1"] = process.argv.slice(2);
const base = path.dirname(path.resolve(jobsFile));
const jobs = JSON.parse(fs.readFileSync(jobsFile, "utf8"));
const tilawa = await createTilawa({ tier, cacheDir: "./cache", telemetry: false });
console.log("verifier:", JSON.stringify(tilawa.wordVerifier ?? null));
const out = fs.createWriteStream(outFile);
for (const j of jobs) {
  const s = tilawa.startMemorization({ surah: j.surah, fromAyah: j.fromAyah, toAyah: j.toAyah }, pron === "1" ? { pronunciation: true } : {});
  let caps = null; const checks = new Map();
  s.subscribe((e) => {
    if (e.type === "capabilities") caps = { model: e.modelVersion, tier: e.tier };
    if (e.type === "checker") checks.set(e.id, { state: e.state, cls: e.errorClass, loc: e.location, madd: e.madd });
  });
  const { samples, sampleRate } = await readWav(path.join(base, j.wav));
  for (let i = 0; i < samples.length; i += 4800) s.pushAudio(samples.subarray(i, i + 4800), sampleRate);
  await s.end();
  out.write(JSON.stringify({ ...j, caps, mistakes: s.mistakes().map(m => ({ cls: m.errorClass, loc: m.location })), checks: [...checks.values()] }) + "\n");
  s.dispose();
}
out.end(); await tilawa.dispose(); console.log("done", jobs.length);
