//
//  minicpm-harness — parity / smoke check for the Swift MiniCPM-V 4.6 and 4.7 ports.
//
//  Usage:
//    swift run minicpm-harness <model-dir|--remote|--remote-v47> <image-path>[,<image-path>...] [prompt...]
//
//  Loads the already-downloaded HF snapshot from <model-dir> (4.6 or 4.7, picked by
//  config.json `model_type`), runs greedy (temperature 0) generation on each image +
//  prompt, and prints the result plus per-image latency and peak MLX memory, for
//  comparison against Python mlx_vlm ground truth. MINICPM_HARNESS_SHOW_PROMPT=1 also
//  prints the decoded prompt.
//
//  Manifest mode (benchmarks):
//    swift run -c release minicpm-harness <model-dir> --manifest in.jsonl --out out.jsonl
//        [--tag <name>] [--limit <n>]
//
//  Each line of in.jsonl is one item: {"id", "image" (path relative to the manifest),
//  "prompt", "samples", "temperature", "max_tokens"}. The prompt is used as given, as the
//  app's MiniCPMModel does (UserInput(prompt: .text(prompt), images: [image])). Each item is
//  answered `samples` times and one line is appended to out.jsonl:
//  {"id", "model", "responses": [...], "n_prompt", "secs": [...], "gen_tokens": [...],
//   "peak_mb"}. Items whose id is already in out.jsonl are skipped, so a run resumes.
//

import Foundation
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLMCommon
import MLXVLM
import Tokenizers

final class ProgressBox: @unchecked Sendable {
    private let lock = NSLock()
    private var last = -1
    func changed(_ pct: Int) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if pct == last { return false }
        last = pct
        return true
    }
}

/// One manifest item's answers. Sendable, so it can leave the model actor.
struct ItemResult: Sendable {
    var responses: [String] = []
    var secs: [Double] = []
    var genTokens: [Int] = []
    var promptTokens = 0
}

@main
struct Harness {
    static func main() async {
        do {
            try await run()
        } catch {
            print("HARNESS ERROR: \(error)")
            exit(1)
        }
    }

    static func run() async throws {
        let args = CommandLine.arguments
        guard args.count >= 3 else {
            print(
                "usage: minicpm-harness <model-dir|--remote|--remote-v47> "
                    + "<image-path>[,<image-path>...] [prompt...]")
            exit(2)
        }
        if let m = args.firstIndex(of: "--manifest") {
            guard m + 1 < args.count, let o = args.firstIndex(of: "--out"), o + 1 < args.count else {
                print("usage: minicpm-harness <model-dir> --manifest in.jsonl --out out.jsonl [--tag name] [--limit n]")
                exit(2)
            }
            func option(_ name: String) -> String? {
                guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
                return args[i + 1]
            }
            let modelDir = URL(fileURLWithPath: args[1])
            try await runManifest(
                modelDir: modelDir,
                manifest: URL(fileURLWithPath: args[m + 1]),
                out: URL(fileURLWithPath: args[o + 1]),
                tag: option("--tag") ?? modelDir.lastPathComponent,
                limit: option("--limit").flatMap(Int.init))
            return
        }
        let imagePaths = args[2].split(separator: ",").map { URL(fileURLWithPath: String($0)) }
        let showPrompt = ProcessInfo.processInfo.environment["MINICPM_HARNESS_SHOW_PROMPT"] == "1"
        let prompt = args.count > 3 ? args[3...].joined(separator: " ") : "Describe this image."

        MLX.GPU.set(cacheLimit: 1024 * 1024 * 1024)

        let loadStart = Date()
        let container: ModelContainer
        if args[1] == "--remote" || args[1] == "--remote-v47" {
            // Exercise the exact remote path the iOS app uses.
            print("Remote download via #hubDownloader() …")
            let box = ProgressBox()
            container = try await VLMModelFactory.shared.loadContainer(
                from: #hubDownloader(),
                using: #huggingFaceTokenizerLoader(),
                configuration: args[1] == "--remote-v47"
                    ? VLMRegistry.minicpmV47_1B_4bit : VLMRegistry.minicpmV46_4bit
            ) { progress in
                let pct = Int(progress.fractionCompleted * 100)
                if box.changed(pct) {
                    print(
                        "progress: \(pct)% (\(progress.completedUnitCount)/\(progress.totalUnitCount))"
                    )
                }
            }
        } else {
            let modelDir = URL(fileURLWithPath: args[1])
            print("Loading model from \(modelDir.path) …")
            container = try await VLMModelFactory.shared.loadContainer(
                from: modelDir,
                using: #huggingFaceTokenizerLoader()
            )
        }
        print(
            String(
                format: "Model loaded in %.1f s (active %.0f MB).",
                Date().timeIntervalSince(loadStart),
                Double(Memory.activeMemory) / 1e6))

        for imagePath in imagePaths {
            Memory.peakMemory = 0  // reset
            let start = Date()
            let result = try await container.perform { (context: ModelContext) -> String in
                var userInput = UserInput(
                    prompt: .text(prompt),
                    images: [.url(imagePath)]
                )
                // No pre-resize: the MiniCPM processor does its own slicing math,
                // and parity with Python requires the original resolution.
                userInput.processing = .init()

                let lmInput = try await context.processor.prepare(input: userInput)
                print("\n### \(imagePath.lastPathComponent)")
                print("Prompt tokens: \(lmInput.text.tokens.size)")
                if showPrompt {
                    let ids = lmInput.text.tokens.reshaped(-1).asArray(Int32.self).map(Int.init)
                    print("Prompt: \(context.tokenizer.decode(tokenIds: ids).debugDescription)")
                }

                let parameters = GenerateParameters(maxTokens: 120, temperature: 0.0)

                var output = ""
                let stream = try MLXLMCommon.generate(
                    input: lmInput, parameters: parameters, context: context)
                for await item in stream {
                    switch item {
                    case .chunk(let chunk):
                        output += chunk
                        print(chunk, terminator: "")
                        fflush(stdout)
                    case .info(let info):
                        print(
                            "\n---\n\(info.promptTokenCount) prompt tokens, "
                                + "\(info.generationTokenCount) generated, "
                                + String(
                                    format: "prefill %.2f s, %.1f tok/s, stop: %@",
                                    info.promptTime, info.tokensPerSecond,
                                    "\(info.stopReason)"))
                    default:
                        break
                    }
                }
                return output
            }
            print(
                String(
                    format: "=== %@: %.2f s total, peak MLX memory %.0f MB ===",
                    imagePath.lastPathComponent, Date().timeIntervalSince(start),
                    Double(Memory.peakMemory) / 1e6))
            print(result)
        }
        print("\n=== DONE ===")
    }

    /// Benchmark mode: answer every item of a manifest `samples` times and append one JSON
    /// line per item. Resumes by skipping ids already written.
    static func runManifest(modelDir: URL, manifest: URL, out: URL, tag: String, limit: Int?) async throws {
        let base = manifest.deletingLastPathComponent()
        var items: [[String: Any]] = []
        for line in try String(contentsOf: manifest, encoding: .utf8).split(separator: "\n") {
            guard let data = line.data(using: .utf8),
                let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any]
            else { continue }
            items.append(obj)
        }
        var done = Set<String>()
        if let text = try? String(contentsOf: out, encoding: .utf8) {
            for line in text.split(separator: "\n") {
                if let data = line.data(using: .utf8),
                    let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                    let id = obj["id"] as? String
                {
                    done.insert(id)
                }
            }
        } else {
            FileManager.default.createFile(atPath: out.path, contents: nil)
        }
        var todo = items.filter { !done.contains($0["id"] as? String ?? "") }
        if let limit { todo = Array(todo.prefix(limit)) }
        print("\(tag): \(todo.count) items to run, \(done.count) already done")
        guard !todo.isEmpty else { return }

        MLX.GPU.set(cacheLimit: 1024 * 1024 * 1024)
        let container = try await VLMModelFactory.shared.loadContainer(
            from: modelDir, using: #huggingFaceTokenizerLoader())
        let handle = try FileHandle(forWritingTo: out)
        defer { try? handle.close() }
        try handle.seekToEnd()

        let runStart = Date()
        for (index, item) in todo.enumerated() {
            guard let id = item["id"] as? String, let image = item["image"] as? String,
                let prompt = item["prompt"] as? String
            else { continue }
            let samples = (item["samples"] as? NSNumber)?.intValue ?? 1
            let temperature = (item["temperature"] as? NSNumber)?.floatValue ?? 0.7
            let maxTokens = (item["max_tokens"] as? NSNumber)?.intValue ?? 240
            let imageURL = base.appendingPathComponent(image)
            Memory.peakMemory = 0

            let result = try await container.perform { (context: ModelContext) -> ItemResult in
                var result = ItemResult()
                for _ in 0 ..< samples {
                    let start = Date()
                    var userInput = UserInput(prompt: .text(prompt), images: [.url(imageURL)])
                    userInput.processing = .init()
                    let lmInput = try await context.processor.prepare(input: userInput)
                    result.promptTokens = lmInput.text.tokens.size
                    let parameters = GenerateParameters(maxTokens: maxTokens, temperature: temperature)
                    var output = ""
                    var generated = 0
                    let stream = try MLXLMCommon.generate(
                        input: lmInput, parameters: parameters, context: context)
                    for await event in stream {
                        switch event {
                        case .chunk(let chunk): output += chunk
                        case .info(let info): generated = info.generationTokenCount
                        default: break
                        }
                    }
                    result.responses.append(output.trimmingCharacters(in: .whitespacesAndNewlines))
                    result.secs.append((Date().timeIntervalSince(start) * 1000).rounded() / 1000)
                    result.genTokens.append(generated)
                }
                return result
            }
            let line: [String: Any] = [
                "id": id, "model": tag, "responses": result.responses, "n_prompt": result.promptTokens,
                "secs": result.secs, "gen_tokens": result.genTokens,
                "peak_mb": (Double(Memory.peakMemory) / 1e6).rounded(),
            ]
            var data = try JSONSerialization.data(withJSONObject: line, options: [.sortedKeys])
            data.append(0x0A)
            try handle.write(contentsOf: data)

            if index < 5 || index % 100 == 0 {
                let rate = Date().timeIntervalSince(runStart) / Double(index + 1)
                let first = result.responses.first ?? ""
                print(
                    String(
                        format: "[%d/%d] %.2f s/item, about %.0f min left | %@ -> %@",
                        index + 1, todo.count, rate, rate * Double(todo.count - index - 1) / 60, id,
                        String(first.prefix(90))))
                fflush(stdout)
            }
        }
        print(String(format: "done: %d items in %.1f min", todo.count, Date().timeIntervalSince(runStart) / 60))
    }
}
