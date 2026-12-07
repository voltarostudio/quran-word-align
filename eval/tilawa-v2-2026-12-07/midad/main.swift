// Midad's RecitationTracker (its file, unchanged) fed the transcripts RecitationFollower would give it.
// stdin: items.jsonl; stdout: one JSON line per utterance with the mistakes Midad would show.
import Foundation

struct Item: Decodable { let set: String; let id: String; let ayah: Int; let from: Int; let text: String; let transcripts: [String] }
struct Out: Encodable { let set: String; let id: String; let mistakes: [[String: String]] }

let enc = JSONEncoder()
while let line = readLine() {
    let it = try JSONDecoder().decode(Item.self, from: Data(line.utf8))
    var t = RecitationTracker(ayahs: [(id: it.ayah, text: it.text)], position: it.from - 1)
    var mistakes: [RecitationTracker.Mistake] = []
    for tr in it.transcripts {
        t.update(transcript: tr)
        mistakes += t.settle(before: t.position - 6)
    }
    mistakes += t.settleAll()
    let o = Out(set: it.set, id: it.id, mistakes: mistakes.map { ["word": String($0.number), "heard": $0.heard ?? ""] })
    print(String(data: try enc.encode(o), encoding: .utf8)!)
}
