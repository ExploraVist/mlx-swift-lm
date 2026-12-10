//
//  prefix-cache-check: greedy parity and timing of the prefix cache on real weights.
//
//    prefix-cache-check <model-dir> <image>[,<image>...] [--question q]... [--system s]
//                       [--before text] [--tokens 20]
//
//  For every image and question: one pass (prepare + generate), then stage A
//  (PrefixCache.prepare) and stage B (PrefixCache.continuation + generate), both greedy.
//  Prints whether the first N tokens match, the first differing token, and the times:
//  one pass = request -> first token, stage A, stage B = question -> first token.
//

import Foundation
import MLX
import MLXHuggingFace
import MLXLMCommon
import MLXVLM
import Tokenizers

@main
struct Check {
    static func main() async {
        do { try await run() } catch {
            print("CHECK ERROR: \(error)")
            exit(1)
        }
    }

    static func run() async throws {
        let args = CommandLine.arguments
        guard args.count >= 3 else {
            print("usage: prefix-cache-check <model-dir> <image>[,<image>...] [--question q]...")
            exit(2)
        }
        func values(_ name: String) -> [String] {
            args.indices.filter { args[$0] == name && $0 + 1 < args.count }.map { args[$0 + 1] }
        }
        let modelDir = URL(fileURLWithPath: args[1])
        let images = args[2].split(separator: ",").map { URL(fileURLWithPath: String($0)) }
        let given = values("--question")
        let questions = given.isEmpty ? ["What colour is the box?", "What is the dose?"] : given
        let system = values("--system").first
        let before = values("--before").first ?? ""
        let count = values("--tokens").first.flatMap(Int.init) ?? 20

        let container = try await VLMModelFactory.shared.loadContainer(
            from: modelDir, using: #huggingFaceTokenizerLoader())
        let parameters = GenerateParameters(maxTokens: count, temperature: 0)

        try await container.perform { (context: ModelContext) in
            func greedy(_ input: LMInput, cache: [KVCache]?) throws -> ([Int], Date?) {
                var tokens: [Int] = []
                var first: Date?
                var iterator = try TokenIterator(
                    input: input, model: context.model, cache: cache, parameters: parameters)
                while let token = iterator.next() {
                    if first == nil { first = Date() }
                    tokens.append(token)
                }
                return (tokens, first)
            }

            /// Last-row float32 logits of the prompt and of each step fed `tokens`, as
            /// TokenIterator runs them (prepare state dropped, step states kept).
            func forced(_ input: LMInput, cache: [KVCache]?, tokens: [Int]) throws -> [MLXArray] {
                let cache = cache ?? context.model.newCache(parameters: parameters)
                guard
                    case .logits(let prompt) = try context.model.prepare(
                        input, cache: cache, windowSize: nil)
                else { return [] }
                var logits = [prompt.logits[0, -1].asType(.float32)]
                var state: LMOutput.State? = nil
                for token in tokens.dropLast() {
                    let out = context.model(
                        LMInput.Text(tokens: MLXArray([Int32(token)]))[text: .newAxis],
                        cache: cache, state: state)
                    state = out.state
                    logits.append(out.logits[0, -1].asType(.float32))
                    eval(logits.last!)
                }
                return logits
            }

            // Warm-up: kernels and the first image path.
            let warm = PrefixCache.Prompt(
                system: system, image: .url(images[0]), textBeforeQuestion: before,
                additionalContext: ["enable_thinking": false])
            _ = try greedy(
                try await context.processor.prepare(input: warm.userInput(question: "Hi")),
                cache: nil)

            print(
                "image\tquestion\tprefix/prompt\tmatch\tfirst_diff\tone_pass_s\tstage_a_s\tstage_b_s"
            )
            for url in images {
                let prompt = PrefixCache.Prompt(
                    system: system, image: .url(url), textBeforeQuestion: before,
                    additionalContext: ["enable_thinking": false])
                for question in questions {
                    let t0 = Date()
                    let input = try await context.processor.prepare(
                        input: prompt.userInput(question: question))
                    let (oneTokens, oneFirst) = try greedy(input, cache: nil)
                    let onePass = (oneFirst ?? Date()).timeIntervalSince(t0)
                    Memory.clearCache()

                    let tA = Date()
                    guard let prefix = try await PrefixCache.prepare(prompt, context: context)
                    else {
                        print("\(url.lastPathComponent)\t\(question)\tNO PREFIX")
                        continue
                    }
                    let stageA = Date().timeIntervalSince(tA)
                    let tB = Date()
                    guard
                        let next = try PrefixCache.continuation(
                            of: prefix, question: question, context: context)
                    else {
                        print("\(url.lastPathComponent)\t\(question)\tNO CONTINUATION")
                        continue
                    }
                    let (splitTokens, splitFirst) = try greedy(next.input, cache: next.cache)
                    let stageB = (splitFirst ?? Date()).timeIntervalSince(tB)
                    Memory.clearCache()

                    let diff = zip(oneTokens, splitTokens).enumerated().first { $0.1.0 != $0.1.1 }?
                        .offset
                    let match = oneTokens == splitTokens
                    print(
                        String(
                            format: "%@\t%@\t%d/%d\t%@\t%@\t%.3f\t%.3f\t%.3f",
                            url.lastPathComponent, question, prefix.tokens.count,
                            next.promptTokenCount, match ? "yes" : "NO",
                            diff.map(String.init) ?? "-", onePass, stageA, stageB))
                    print(
                        "  one pass: \(context.tokenizer.decode(tokenIds: oneTokens).debugDescription)"
                    )
                    if !match {
                        print(
                            "  split:    \(context.tokenizer.decode(tokenIds: splitTokens).debugDescription)"
                        )
                        print("  one ids:   \(oneTokens)")
                        print("  split ids: \(splitTokens)")
                        // Both paths again, fed the one-pass tokens: logits gap per step and
                        // the one-pass top-2 margin where the tokens first differ.
                        let one = try forced(input, cache: nil, tokens: oneTokens)
                        guard let again = try await PrefixCache.prepare(prompt, context: context),
                            let rest = try PrefixCache.continuation(
                                of: again, question: question, context: context)
                        else { continue }
                        let split = try forced(rest.input, cache: rest.cache, tokens: oneTokens)
                        let gaps = zip(one, split).map { abs($0 - $1).max().item(Float.self) }
                        // Control: the same one-pass prompt without its padding mask (Qwen3.5
                        // then computes last-row logits only, as stage B does). No split.
                        let unmasked = try forced(
                            LMInput(text: .init(tokens: input.text.tokens), image: input.image),
                            cache: nil, tokens: oneTokens)
                        let controlGaps = zip(one, unmasked).map {
                            abs($0 - $1).max().item(Float.self)
                        }
                        print(
                            String(
                                format:
                                    "  control (one pass, no mask): max |logit gap| step 0 %.3f, all %.3f",
                                controlGaps.first ?? 0, controlGaps.max() ?? 0))
                        let at = diff ?? 0
                        let top = sorted(one[at])[(-2)...].asArray(Float.self)
                        print(
                            String(
                                format: "  max |logit gap| step 0 %.3f, step %d %.3f, all %.3f; "
                                    + "one-pass top-2 margin at step %d %.3f",
                                gaps[0], at, gaps[at], gaps.max() ?? 0, at, top[1] - top[0]))
                        Memory.clearCache()
                    }
                }
            }
        }
    }
}
