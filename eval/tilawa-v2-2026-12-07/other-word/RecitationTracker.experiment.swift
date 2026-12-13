import Foundation

/// The model's letters: harakat, Quranic marks, small letters, tatweel and digits removed, letter
/// variants folded (alif forms → ا, ى/ئ → ي, ؤ → و, ة → ه). From the model's `text.py`.
public enum ASRText {
    private static let fold: [Character: Character] = [
        "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ٲ": "ا", "ٳ": "ا",
        "ى": "ي", "ئ": "ي", "ے": "ي", "ی": "ي", "ؤ": "و", "ة": "ه", "ک": "ك",
    ]
    private static let letters = Set("ءابتثجحخدذرزسشصضطظعغفقكلمنهوي")

    public static func normalizeWord(_ word: Substring) -> String {
        var out = ""
        for scalar in word.unicodeScalars {
            let v = scalar.value
            if (0x064B...0x065F).contains(v) || v == 0x0670 || (0x06D6...0x06ED).contains(v) || v == 0x0640 || v == 0x200F
                || (0x0660...0x0669).contains(v) || (0x30...0x39).contains(v) { continue }
            var c = Character(scalar)
            c = fold[c] ?? c
            if letters.contains(c) { out.append(c) }
        }
        return out
    }

    /// Words of letters. A lone alif or ya is rejoined to the word before it (the Uthmani text puts
    /// a space after an open tanween in some ayahs).
    public static func words(_ text: String) -> [String] { wordsWithDisplay(text).map(\.letters) }

    /// The same words, each with its text as written (harakat and all), to show it back.
    public static func wordsWithDisplay(_ text: String) -> [(letters: String, display: String)] {
        var out: [(letters: String, display: String)] = []
        for raw in text.split(whereSeparator: \.isWhitespace) {
            let w = normalizeWord(raw)
            if (w == "ا" || w == "ي"), !out.isEmpty {
                out[out.count - 1].letters += w
                out[out.count - 1].display += " " + raw
            } else if !w.isEmpty {
                out.append((w, String(raw)))
            }
        }
        return out
    }

    /// Without alif and hamza: what the tracker compares, as spelling conventions differ there
    /// (the model's own advice).
    public static func skeleton(_ word: String) -> String {
        let w = word.filter { $0 != "ا" && $0 != "ء" }
        guard ProcessInfo.processInfo.environment["FOLD"] == "1" else { return w }
        return String(w.map { sound[$0] ?? $0 })
    }
    /// Letters a learner (or the model) easily says one for another: one sound class each.
    static let sound: [Character: Character] = ["ض": "د", "ظ": "د", "ذ": "د", "ز": "د", "ص": "س", "ث": "س", "ط": "ت",
                                                "ق": "ك", "ح": "ه", "ع": "ه", "غ": "خ"]
}

/// Follows a recitation through the text: each new transcript of the last seconds is aligned
/// (local alignment, word by word, on letter skeletons) to the words around where the reciter
/// was, and the position moves to just after its best-matching end.
public struct RecitationTracker: Sendable {
    public struct Word: Sendable, Hashable {
        public let ayah: Int
        public let skeleton: String
        /// As written, to show it back.
        public let display: String
        /// Its place in the ayah, from 1.
        public let number: Int
        /// The basmala written at a surah's start: a reciter may leave it out.
        public let optional: Bool
    }

    /// A word the reciter left out or said otherwise.
    public struct Mistake: Sendable, Hashable, Identifiable {
        public var id: String { "\(ayah).\(number)" }
        public let ayah: Int
        public let number: Int
        /// The word as written.
        public let expected: String
        /// The letters heard in its place, when something close was heard; nil when it was left out.
        public let heard: String?
    }

    public private(set) var words: [Word] = []
    /// The index of the next word expected.
    public private(set) var position: Int
    /// Words heard exactly at least once (a few seconds are heard several times over, so one good
    /// hearing is enough: the model's own slips are not taken for the reciter's).
    private var confirmed = Set<Int>()
    /// For words heard only roughly, what was heard.
    private var near: [Int: String] = [:]
    /// Words the shipped rule would count as said, and how often each was heard as another word.
    private var closeEnough = Set<Int>()
    private var otherHits: [Int: Int] = [:]
    /// The first word heard: what comes before it was not recited at all, not misread.
    private var firstHeard: Int?
    private var settledThrough = -1
    /// Whether the last transcript matched the text here (moving or not).
    public private(set) var lastMatched = false

    /// How far behind and ahead of the position a transcript may match.
    static let back = 8
    static let ahead = 40
    /// Every word skeleton in the Quran (3 letters or more), for the other-word rule (OTHER_VOCAB file of ayah texts).
    nonisolated(unsafe) static var vocabulary: Set<String> = {
        guard let p = ProcessInfo.processInfo.environment["OTHER_VOCAB"], let t = try? String(contentsOfFile: p, encoding: .utf8) else { return [] }
        return Set(t.split(separator: "\n").flatMap { ASRText.words(String($0)).map(ASRText.skeleton) }.filter { $0.count >= 3 })
    }()
    nonisolated(unsafe) static var confirmAt: Double = Double(ProcessInfo.processInfo.environment["CONFIRM_AT"] ?? "1") ?? 1

    public init(ayahs: [(id: Int, text: String)], position: Int = 0) {
        self.position = position
        append(ayahs: ayahs)
    }

    public mutating func append(ayahs: [(id: Int, text: String)]) {
        let basmala = ["بسم", "لله", "لرحمن", "لرحيم"]
        for ayah in ayahs {
            let list = ASRText.wordsWithDisplay(ayah.text)
            let skeletons = list.map { ASRText.skeleton($0.letters) }
            // The text puts the basmala at the head of a surah's first ayah (al-Fatiha's is its ayah 1).
            let opensWithBasmala = skeletons.count > 4 && Array(skeletons.prefix(4)) == basmala
            words += list.enumerated().map { i, word in
                Word(ayah: ayah.id, skeleton: skeletons[i], display: word.display, number: i + 1,
                     optional: opensWithBasmala && i < 4)
            }
        }
    }

    /// The ayah last recited, or the first one before anything is.
    public var currentAyah: Int? {
        words.isEmpty ? nil : words[max(0, min(position, words.count) - 1)].ayah
    }

    /// The last ayah of the text so far.
    public var lastAyah: Int? { words.last?.ayah }

    /// Moves to where `transcript` (the letters of the last few seconds) ends; returns whether it moved.
    @discardableResult
    public mutating func update(transcript: String) -> Bool {
        lastMatched = false
        let heardLetters = Array(ASRText.words(transcript).suffix(14))
        let heard = heardLetters.map(ASRText.skeleton)
        guard heard.count >= 2, !words.isEmpty else { return false }
        let from = max(0, position - Self.back)
        let to = min(words.count, position + Self.ahead)
        guard from < to else { return false }
        let expected = words[from..<to].map(\.skeleton)
        // Smith–Waterman over words: a close word scores, a far one or a gap costs. Each cell keeps
        // where its alignment starts in the text, so a match that skips ahead can be made to earn it.
        let rows = heard.count + 1, cols = expected.count + 1
        let here = position - from
        var score = [Int](repeating: 0, count: rows * cols)
        var origin = [Int](repeating: 0, count: rows * cols)
        var step = [UInt8](repeating: 0, count: rows * cols)  // 1 diagonal, 2 up, 3 left
        var best = (value: 0, i: 0, j: 0)
        for i in 1..<rows {
            for j in 1..<cols {
                let s = Self.similarity(heard[i - 1], expected[j - 1])
                let match = s >= 0.8 ? 2 : s >= 0.6 ? 1 : -1
                let diagonal = score[(i - 1) * cols + j - 1] + match
                let up = score[(i - 1) * cols + j] - 1
                let left = score[i * cols + j - 1] - 1
                let value = max(0, diagonal, up, left)
                let cell = i * cols + j
                score[cell] = value
                step[cell] = value == 0 ? 0 : value == diagonal ? 1 : value == up ? 2 : 3
                origin[cell] = value == 0 ? j : value == diagonal ? (score[(i - 1) * cols + j - 1] == 0 ? j - 1 : origin[(i - 1) * cols + j - 1])
                    : value == up ? origin[(i - 1) * cols + j] : origin[i * cols + j - 1]
                // Only alignments that reach the last words heard say where the reciter is now; one
                // that starts past the expected word loses a point for every two words it skips
                // (a phrase that recurs a little further on, as «الرحمن الرحيم» after the basmala).
                guard i >= rows - 2 else { continue }
                let earned = value - max(0, origin[cell] - here) / 2
                if earned > best.value || (earned == best.value && j > best.j) { best = (earned, i, j) }
            }
        }
        guard best.value >= 3 else { return false }
        let next = from + best.j
        // Back a little (a repeated phrase) is allowed; further back is more likely a phrase that recurs.
        guard next >= position - 4 else { return false }
        if next < position, best.value < 5 { return false }  // going back needs more than a phrase that recurs
        lastMatched = true
        // What this alignment says about each word it covers.
        var i = best.i, j = best.j
        while i > 0, j > 0, score[i * cols + j] > 0 {
            switch step[i * cols + j] {
            case 1:
                let index = from + j - 1
                let s = Self.similarity(heard[i - 1], expected[j - 1])
                // Confirmed only when heard exactly once: a word is heard several times over, so a
                // slip of the model passes, while a word said otherwise each time stays unconfirmed.
                // Heard as another word of the Quran (not merely bent letters): never counts as said.
                let other = s < 1 && expected[j - 1].count >= 3 && Self.vocabulary.contains(heard[i - 1])
                    && !Self.softDifference(heard[i - 1], expected[j - 1])
                // A word cut by the window's edge: its piece says nothing either way.
                let cutPiece = (i == heard.count && expected[j - 1].hasPrefix(heard[i - 1])) || (i == 1 && expected[j - 1].hasSuffix(heard[i - 1]))
                if other && cutPiece && ProcessInfo.processInfo.environment["OTHER_CUT"] == "1" { firstHeard = min(firstHeard ?? index, index); i -= 1; j -= 1; continue }
                if s >= RecitationTracker.confirmAt { closeEnough.insert(index) }
                if other, s >= RecitationTracker.confirmAt { otherHits[index, default: 0] += 1 }
                if s >= RecitationTracker.confirmAt, !other { confirmed.insert(index) } else if s >= 0.5, !confirmed.contains(index) { near[index] = heardLetters[i - 1] }
                firstHeard = min(firstHeard ?? index, index)
                i -= 1; j -= 1
            case 2: i -= 1
            default: j -= 1
            }
        }
        guard next != position else { return false }
        position = next
        return true
    }

    /// The mistakes among the words before `index` not yet judged: once the reciter is well past a
    /// word, a word never heard well is one they left out or said otherwise.
    public mutating func settle(before index: Int) -> [Mistake] {
        guard let firstHeard else { return [] }
        let start = max(settledThrough + 1, firstHeard)
        let end = min(index, words.count)
        guard start < end else { return [] }
        settledThrough = end - 1
        return (start..<end).compactMap { k in
            let word = words[k]
            guard !confirmed.contains(k), !word.optional else { return nil }
            let k2 = Int(ProcessInfo.processInfo.environment["OTHER_K"] ?? "1") ?? 1
            if closeEnough.contains(k), otherHits[k, default: 0] < k2 { return nil }
            return Mistake(ayah: word.ayah, number: word.number, expected: word.display, heard: near[k])
        }
    }

    /// Everything recited so far, judged (when the reciter stops).
    public mutating func settleAll() -> [Mistake] { settle(before: position) }

    /// Differences learners make in recitation without saying another word: the ending (a letter dropped,
    /// added or changed at the end, as at a stop), and with OTHER_LEAD=1 an opening و or ف.
    static func softDifference(_ a: String, _ b: String) -> Bool {
        let env = ProcessInfo.processInfo.environment
        var x = Array(a), y = Array(b)
        if env["OTHER_LEAD"] == "1" {
            if let f = x.first, "وف".contains(f), y.first != f { x.removeFirst() }
            if let f = y.first, "وف".contains(f), x.first != f { y.removeFirst() }
        }
        if env["OTHER_END"] == "1" {
            let n = min(x.count, y.count)
            if abs(x.count - y.count) <= 1, x.prefix(n - (x.count == y.count ? 1 : 0)) == y.prefix(n - (x.count == y.count ? 1 : 0)) { return true }
        }
        return x == y
    }

    static func similarity(_ a: String, _ b: String) -> Double {
        if a == b { return 1 }
        let x = Array(a), y = Array(b)
        guard !x.isEmpty, !y.isEmpty else { return 0 }
        var previous = Array(0...y.count)
        for i in 1...x.count {
            var current = [i] + [Int](repeating: 0, count: y.count)
            for j in 1...y.count {
                current[j] = min(current[j - 1] + 1, previous[j] + 1, previous[j - 1] + (x[i - 1] == y[j - 1] ? 0 : 1))
            }
            previous = current
        }
        return 1 - Double(previous[y.count]) / Double(max(x.count, y.count))
    }
}
