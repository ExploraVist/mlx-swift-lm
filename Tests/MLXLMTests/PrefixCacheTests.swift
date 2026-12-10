import CoreImage
import Foundation
import MLX
import MLXLMCommon
import XCTest

@testable import MLXVLM

/// Prefix cache (two-stage prefill): stage A + stage B must feed the model the same token
/// ids at the same positions as one prepare of the whole prompt, for MiniCPM-V 4.7 (canvas
/// M-RoPE) and Qwen3.5 (M-RoPE state). Models are tiny random-weight float32 builds.
final class PrefixCacheTests: XCTestCase {

    private let pad = 248_056
    private let imageStart = 248_078
    private let imageEnd = 248_079
    private let sliceStart = 248_088
    private let sliceEnd = 248_089
    private let newline = 198

    // MARK: - Split index

    func testSplitIndexEdgeCases() {
        // Common prefix, then a difference.
        XCTAssertEqual(PrefixCache.splitIndex(full: [1, 2, 3, 4], withoutQuestion: [1, 2, 9]), 2)
        // Differ at the first token: nothing to prefill.
        XCTAssertEqual(PrefixCache.splitIndex(full: [1, 2], withoutQuestion: [7, 2]), 0)
        // Identical: one token is still left for stage B.
        XCTAssertEqual(PrefixCache.splitIndex(full: [1, 2, 3], withoutQuestion: [1, 2, 3]), 2)
        // The other rendering is a prefix of the full one.
        XCTAssertEqual(PrefixCache.splitIndex(full: [1, 2, 3, 4], withoutQuestion: [1, 2]), 2)
        // The full rendering is a prefix of the other one: still one token left.
        XCTAssertEqual(PrefixCache.splitIndex(full: [1, 2], withoutQuestion: [1, 2, 3]), 1)
        // Degenerate inputs.
        XCTAssertEqual(PrefixCache.splitIndex(full: [1], withoutQuestion: [1]), 0)
        XCTAssertEqual(PrefixCache.splitIndex(full: [], withoutQuestion: [1]), 0)
        XCTAssertEqual(PrefixCache.splitIndex(full: [1, 2], withoutQuestion: []), 0)
    }

    // MARK: - Exact split (positions only)

    /// MiniCPM-V 4.7 lays a `\n` right after the image on the image's canvas. A split
    /// before that `\n` (what the image-only prompt without the question shares with the
    /// full prompt) would shift every later position by one, so it is refused; a split after
    /// it gives the one-prepare positions and rope delta.
    func testCanvasSplitMustIncludeTheNewlineAfterTheImage() throws {
        let model = try makeMiniCPM()
        var ids = [1001, 1002, imageStart] + Array(repeating: pad, count: 4) + [imageEnd]
        let row = [sliceStart] + Array(repeating: pad, count: 1) + [sliceEnd]
        ids += row + row + [newline] + row + row
        let afterImage = ids.count
        ids += [newline, 1065, 1066, 1067]  // "\nABC"
        let frames = [THW(1, 8, 8)] + Array(repeating: THW(1, 4, 4), count: 4)

        XCTAssertFalse(
            try PrefixCache.isExactSplit(
                model: model, tokens: ids, split: afterImage, frames: frames))
        let early = try PrefixCache.stitchedPositions(
            model: model, tokens: ids, split: afterImage, frames: frames)
        let full = try model.promptPositions(tokens: ids, frames: frames)
        XCTAssertNotEqual(early, full)

        XCTAssertTrue(
            try PrefixCache.isExactSplit(
                model: model, tokens: ids, split: afterImage + 1, frames: frames))
        let split = try PrefixCache.stitchedPositions(
            model: model, tokens: ids, split: afterImage + 1, frames: frames)
        XCTAssertEqual(split, full)
        XCTAssertEqual(split.ropeDelta, full.ropeDelta)
    }

    func testSplitInsideOrBeforeTheImageIsRefused() throws {
        let model = try makeMiniCPM()
        let ids =
            [1001, imageStart] + Array(repeating: pad, count: 4) + [imageEnd, newline, 1065, 1066]
        let frames = [THW(1, 8, 8)]
        for k in [0, 1, 3, ids.count] {
            XCTAssertFalse(
                try PrefixCache.isExactSplit(model: model, tokens: ids, split: k, frames: frames),
                "split \(k)")
        }
        XCTAssertTrue(
            try PrefixCache.isExactSplit(model: model, tokens: ids, split: 8, frames: frames))
    }

    func testQwenSplitAfterTheImageKeepsPositions() throws {
        let model = try makeQwen35()
        let start = model.config.visionStartTokenId
        let end = 248_054
        let ids = [1001, 1002, start] + Array(repeating: pad, count: 6) + [end, 1065, 1066, 1067]
        let frames = [THW(1, 4, 6)]
        let full = try model.promptPositions(tokens: ids, frames: frames)
        for k in 10 ..< ids.count {
            XCTAssertTrue(
                try PrefixCache.isExactSplit(model: model, tokens: ids, split: k, frames: frames))
            XCTAssertEqual(
                try PrefixCache.stitchedPositions(
                    model: model, tokens: ids, split: k, frames: frames),
                full)
        }
        // The image must be wholly in the prefix.
        XCTAssertFalse(
            try PrefixCache.isExactSplit(model: model, tokens: ids, split: 5, frames: frames))
    }

    // MARK: - Stage A + stage B against one prepare

    func testMiniCPMV47StagesMatchOnePrepare() async throws {
        let model = try makeMiniCPM()
        let tokenizer = CharTokenizer()
        let processor = try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: Data(MiniCPMVFixtures.mlxV47Preprocessor.utf8),
            processorType: "MiniCPMV4_7Processor", tokenizer: tokenizer)
        let context = ModelContext(
            configuration: ModelConfiguration(id: "test/minicpm"), model: model,
            processor: processor, tokenizer: tokenizer)

        for before in ["", "Look: "] {
            let prompt = PrefixCache.Prompt(
                system: "Be brief.", image: .ciImage(image(width: 1000, height: 700)),
                textBeforeQuestion: before)
            let prepared = try await PrefixCache.prepare(prompt, context: context)
            let prefix = try XCTUnwrap(prepared)
            if before.isEmpty {
                // Image-only lead-in: the prefix ends with the "\n" of the image's canvas.
                XCTAssertEqual(prefix.tokens.suffix(2), [sliceEnd, newline])
            }

            // Another image in between has its own rope delta; it must not touch this one.
            let other = try await processor.prepare(
                input: UserInput(prompt: "Hi", images: [.ciImage(image(width: 500, height: 300))]))
            let full = try await processor.prepare(input: prompt.userInput(question: "What is it?"))
            let fullTokens = full.text.tokens.reshaped(-1).asArray(Int32.self).map(Int.init)
            let frames = try XCTUnwrap(full.image?.frames)

            let oneCache = model.newCache(parameters: nil)
            let oneShot = try decode(model: model, input: full, cache: oneCache)
            let oneShotDelta = model.ropeDelta(for: oneCache)
            let otherCache = model.newCache(parameters: nil)
            _ = try model.prepare(other, cache: otherCache, windowSize: nil)
            XCTAssertNotEqual(model.ropeDelta(for: otherCache), oneShotDelta)

            let next = try XCTUnwrap(
                try PrefixCache.continuation(of: prefix, question: "What is it?", context: context))
            let rest = next.input.text.tokens.reshaped(-1).asArray(Int32.self).map(Int.init)
            XCTAssertEqual(prefix.tokens + rest, fullTokens)
            XCTAssertEqual(next.promptTokenCount, fullTokens.count)
            XCTAssertEqual(
                try PrefixCache.stitchedPositions(
                    model: model, tokens: fullTokens, split: prefix.tokens.count, frames: frames),
                try model.promptPositions(tokens: fullTokens, frames: frames))

            let split = try decode(
                model: model, input: next.input, cache: next.cache, tokens: oneShot.tokens)
            XCTAssertEqual(model.ropeDelta(for: next.cache), oneShotDelta)
            assertClose(split.logits, oneShot.logits)

            XCTAssertThrowsError(
                try PrefixCache.continuation(of: prefix, question: "Again?", context: context))
        }
    }

    func testQwen35StagesMatchOnePrepare() async throws {
        let model = try makeQwen35()
        let tokenizer = QwenTokenizer()
        let processor = try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: Data(qwenPreprocessor.utf8), processorType: "Qwen3VLProcessor",
            tokenizer: tokenizer)
        let context = ModelContext(
            configuration: ModelConfiguration(id: "test/qwen35"), model: model,
            processor: processor, tokenizer: tokenizer)

        for before in ["", "Look: "] {
            let prompt = PrefixCache.Prompt(
                system: "Be brief.", image: .ciImage(image(width: 320, height: 256)),
                textBeforeQuestion: before)
            let prepared = try await PrefixCache.prepare(prompt, context: context)
            let prefix = try XCTUnwrap(prepared)

            let full = try await processor.prepare(input: prompt.userInput(question: "What is it?"))
            let fullTokens = full.text.tokens.reshaped(-1).asArray(Int32.self).map(Int.init)
            let frames = try XCTUnwrap(full.image?.frames)
            let oneShot = try decode(
                model: model, input: full, cache: model.newCache(parameters: nil))

            let next = try XCTUnwrap(
                try PrefixCache.continuation(of: prefix, question: "What is it?", context: context))
            let rest = next.input.text.tokens.reshaped(-1).asArray(Int32.self).map(Int.init)
            XCTAssertEqual(prefix.tokens + rest, fullTokens)
            let stitched = try PrefixCache.stitchedPositions(
                model: model, tokens: fullTokens, split: prefix.tokens.count, frames: frames)
            let one = try model.promptPositions(tokens: fullTokens, frames: frames)
            XCTAssertEqual(stitched, one)
            XCTAssertEqual(stitched.ropeDelta, one.ropeDelta)
            XCTAssertNotEqual(one.ropeDelta, 0, "the image must move the text positions")

            let split = try decode(
                model: model, input: next.input, cache: next.cache, tokens: oneShot.tokens)
            assertClose(split.logits, oneShot.logits)
        }
    }

    /// A prefix does not keep its model alive, and a later model (even one reloaded at the
    /// same address) is not taken for the one that made it.
    func testPrefixHoldsItsModelWeakly() async throws {
        let processor = try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: Data(qwenPreprocessor.utf8), processorType: "Qwen3VLProcessor",
            tokenizer: QwenTokenizer())
        let prompt = PrefixCache.Prompt(image: .ciImage(image(width: 320, height: 256)))
        var prefix: PreparedPrefix?
        do {
            let model = try makeQwen35()
            let context = ModelContext(
                configuration: ModelConfiguration(id: "test/qwen35"), model: model,
                processor: processor, tokenizer: QwenTokenizer())
            prefix = try await PrefixCache.prepare(prompt, context: context)
            XCTAssertTrue(prefix?.model === model)
        }
        let unloaded = try XCTUnwrap(prefix)
        XCTAssertNil(unloaded.model)
        let reloaded = ModelContext(
            configuration: ModelConfiguration(id: "test/qwen35"), model: try makeQwen35(),
            processor: processor, tokenizer: QwenTokenizer())
        XCTAssertThrowsError(
            try PrefixCache.continuation(of: unloaded, question: "Why?", context: reloaded))
    }

    /// A stage A (or any prepare) for another photo while an answer is still decoding must
    /// not move that answer's positions: the generation task decodes outside `perform`.
    func testDecodingSurvivesStageAForAnotherPhoto() async throws {
        for (model, processor, context, size) in try await bothModels() {
            let prompt = PrefixCache.Prompt(image: .ciImage(image(width: size.0, height: size.1)))
            let other = PrefixCache.Prompt(
                image: .ciImage(image(width: size.0 / 2 + 48, height: size.1 + 64)))
            let full = try await processor.prepare(input: prompt.userInput(question: "Why?"))
            let plain = try decode(
                model: model, input: full, cache: model.newCache(parameters: nil))

            // Decode again, with a stage A for the other photo after the first step.
            var pending: PreparedPrefix?
            let interrupted = try await decodeInterrupted(
                model: model, input: full, tokens: plain.tokens
            ) {
                pending = try await PrefixCache.prepare(other, context: context)
            }
            XCTAssertNotNil(pending)
            assertClose(interrupted, plain.logits)
        }
    }

    /// Several prefixes can wait for stage B at once, and several stage B inputs can be made
    /// before any is generated.
    func testTwoPendingContinuations() async throws {
        for (model, processor, context, size) in try await bothModels() {
            let prompts = [
                PrefixCache.Prompt(image: .ciImage(image(width: size.0, height: size.1))),
                PrefixCache.Prompt(
                    image: .ciImage(image(width: size.0 / 2 + 48, height: size.1 + 64))),
            ]
            var oneShots: [(logits: [MLXArray], tokens: [Int])] = []
            for prompt in prompts {
                let full = try await processor.prepare(input: prompt.userInput(question: "Why?"))
                oneShots.append(
                    try decode(model: model, input: full, cache: model.newCache(parameters: nil)))
            }
            var prefixes: [PreparedPrefix] = []
            for prompt in prompts {
                let prepared = try await PrefixCache.prepare(prompt, context: context)
                prefixes.append(try XCTUnwrap(prepared))
            }
            let nexts = try prefixes.map {
                try XCTUnwrap(
                    try PrefixCache.continuation(of: $0, question: "Why?", context: context))
            }
            // Generate in the other order than the stage B inputs were made.
            for i in [1, 0] {
                let split = try decode(
                    model: model, input: nexts[i].input, cache: nexts[i].cache,
                    tokens: oneShots[i].tokens)
                assertClose(split.logits, oneShots[i].logits)
            }
        }
    }

    /// A question that does not continue the prefix (here an empty one, which renders the
    /// image-only turn) gives nil, and the one-pass input still works.
    func testNoContinuationFallsBack() async throws {
        let model = try makeMiniCPM()
        let tokenizer = CharTokenizer()
        let processor = try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: Data(MiniCPMVFixtures.mlxV47Preprocessor.utf8),
            processorType: "MiniCPMV4_7Processor", tokenizer: tokenizer)
        let context = ModelContext(
            configuration: ModelConfiguration(id: "test/minicpm"), model: model,
            processor: processor, tokenizer: tokenizer)
        let prompt = PrefixCache.Prompt(image: .ciImage(image(width: 600, height: 400)))
        let prepared = try await PrefixCache.prepare(prompt, context: context)
        let prefix = try XCTUnwrap(prepared)

        XCTAssertNil(try PrefixCache.continuation(of: prefix, question: "  ", context: context))
        XCTAssertFalse(prefix.isUsed)
        let fallback = try await processor.prepare(input: prompt.userInput(question: "  "))
        XCTAssertGreaterThan(fallback.text.tokens.size, 0)

        // A prefix belongs to the model that made it.
        let otherModel = try makeMiniCPM()
        let otherContext = ModelContext(
            configuration: context.configuration, model: otherModel, processor: processor,
            tokenizer: tokenizer)
        XCTAssertThrowsError(
            try PrefixCache.continuation(of: prefix, question: "Q", context: otherContext))
    }

    /// A prefix dropped before or after stage B (without generating) leaves later requests
    /// as they were.
    func testDroppedPrefixChangesNothing() async throws {
        let model = try makeQwen35()
        let tokenizer = QwenTokenizer()
        let processor = try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: Data(qwenPreprocessor.utf8), processorType: "Qwen3VLProcessor",
            tokenizer: tokenizer)
        let context = ModelContext(
            configuration: ModelConfiguration(id: "test/qwen35"), model: model,
            processor: processor, tokenizer: tokenizer)
        let prompt = PrefixCache.Prompt(image: .ciImage(image(width: 320, height: 256)))
        let input = try await processor.prepare(input: prompt.userInput(question: "Why?"))
        let before = try decode(model: model, input: input, cache: model.newCache(parameters: nil))

        do {
            _ = try await PrefixCache.prepare(prompt, context: context)
            let prepared = try await PrefixCache.prepare(prompt, context: context)
            let prefix = try XCTUnwrap(prepared)
            _ = try XCTUnwrap(
                try PrefixCache.continuation(of: prefix, question: "Why?", context: context))
        }
        let after = try decode(
            model: model, input: input, cache: model.newCache(parameters: nil),
            tokens: before.tokens)
        assertClose(after.logits, before.logits)
    }

    /// The pixel-free token rendering equals the processor's tokens.
    func testPromptTokensMatchPrepare() async throws {
        let minicpm = try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: Data(MiniCPMVFixtures.mlxV47Preprocessor.utf8),
            processorType: "MiniCPMV4_7Processor", tokenizer: CharTokenizer())
        let qwen = try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: Data(qwenPreprocessor.utf8), processorType: "Qwen3VLProcessor",
            tokenizer: QwenTokenizer())
        for processor in [minicpm, qwen] {
            for (w, h) in [(1000, 700), (640, 483), (300, 300), (2000, 600)] {
                for prompt in ["", "What is it?"] {
                    let input = UserInput(
                        chat: [
                            .system("S"),
                            .user(prompt, images: [.ciImage(image(width: w, height: h))]),
                        ])
                    let prepared = try await processor.prepare(input: input)
                    let rendered = try XCTUnwrap(processor as? any PromptTokenRendering)
                        .promptTokens(input: input)
                    XCTAssertEqual(
                        rendered,
                        prepared.text.tokens.reshaped(-1).asArray(Int32.self).map(Int.init),
                        "\(type(of: processor)) \(w)x\(h) \(prompt.debugDescription)")
                }
            }
        }
    }

    // MARK: - Helpers

    /// Prefill `input`, then three decode steps as `TokenIterator` runs them (the prepare's
    /// state is dropped, each step's state feeds the next). Decodes `tokens` if given, else
    /// the greedy ones. Returns the last-row logits of every step.
    private func decode(
        model: any LanguageModel, input: LMInput, cache: [KVCache], tokens: [Int]? = nil
    ) throws -> (logits: [MLXArray], tokens: [Int]) {
        guard case .logits(let prompt) = try model.prepare(input, cache: cache, windowSize: nil)
        else { throw XCTSkip("prepare returned tokens") }
        var logits = [prompt.logits[0, -1].asType(.float32)]
        var chosen: [Int] = []
        var state: LMOutput.State? = nil
        for step in 0 ..< 3 {
            let token = tokens?[step] ?? argMax(logits[step], axis: -1).item(Int.self)
            chosen.append(token)
            let out = model(
                LMInput.Text(tokens: MLXArray([Int32(token)]))[text: .newAxis], cache: cache,
                state: state)
            state = out.state
            logits.append(out.logits[0, -1].asType(.float32))
        }
        eval(logits)
        return (logits, chosen)
    }

    /// `decode`, with `between` run after the first step.
    private func decodeInterrupted(
        model: any LanguageModel, input: LMInput, tokens: [Int],
        between: () async throws -> Void
    ) async throws -> [MLXArray] {
        let cache = model.newCache(parameters: nil)
        guard case .logits(let prompt) = try model.prepare(input, cache: cache, windowSize: nil)
        else { throw XCTSkip("prepare returned tokens") }
        var logits = [prompt.logits[0, -1].asType(.float32)]
        var state: LMOutput.State? = nil
        for step in 0 ..< 3 {
            if step == 1 { try await between() }
            let out = model(
                LMInput.Text(tokens: MLXArray([Int32(tokens[step])]))[text: .newAxis],
                cache: cache, state: state)
            state = out.state
            logits.append(out.logits[0, -1].asType(.float32))
        }
        eval(logits)
        return logits
    }

    /// A tiny MiniCPM-V 4.7 and a tiny Qwen3.5 with their processors, and an image size.
    private func bothModels() async throws -> [(
        any LanguageModel, any UserInputProcessor, ModelContext, (Int, Int)
    )] {
        let minicpm = try makeMiniCPM()
        let minicpmProcessor = try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: Data(MiniCPMVFixtures.mlxV47Preprocessor.utf8),
            processorType: "MiniCPMV4_7Processor", tokenizer: CharTokenizer())
        let qwen = try makeQwen35()
        let qwenProcessor = try await VLMProcessorTypeRegistry.shared.createModel(
            configuration: Data(qwenPreprocessor.utf8), processorType: "Qwen3VLProcessor",
            tokenizer: QwenTokenizer())
        return [
            (
                minicpm, minicpmProcessor,
                ModelContext(
                    configuration: ModelConfiguration(id: "test/minicpm"), model: minicpm,
                    processor: minicpmProcessor, tokenizer: CharTokenizer()),
                (1000, 700)
            ),
            (
                qwen, qwenProcessor,
                ModelContext(
                    configuration: ModelConfiguration(id: "test/qwen35"), model: qwen,
                    processor: qwenProcessor, tokenizer: QwenTokenizer()),
                (320, 256)
            ),
        ]
    }

    private func assertClose(
        _ a: [MLXArray], _ b: [MLXArray], file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(a.count, b.count, file: file, line: line)
        for (i, (x, y)) in zip(a, b).enumerated() {
            let diff = abs(x - y).max().item(Float.self)
            let scale = abs(y).max().item(Float.self)
            XCTAssertLessThan(diff, 1e-3 * max(scale, 1), "step \(i)", file: file, line: line)
        }
    }

    private func image(width: Int, height: Int) -> CIImage {
        // A gradient, so the vision features differ across the image.
        CIFilter(
            name: "CILinearGradient",
            parameters: [
                "inputPoint0": CIVector(x: 0, y: 0),
                "inputPoint1": CIVector(x: CGFloat(width), y: CGFloat(height)),
                "inputColor0": CIColor(red: 0.9, green: 0.2, blue: 0.1),
                "inputColor1": CIColor(red: 0.1, green: 0.4, blue: 0.9),
            ])!.outputImage!.cropped(to: CGRect(x: 0, y: 0, width: width, height: height))
    }

    /// MiniCPM-V 4.7 with the real token ids and a tiny random-weight body.
    private func makeMiniCPM() throws -> MiniCPMV46 {
        var config = try XCTUnwrap(
            JSONSerialization.jsonObject(with: Data(MiniCPMVFixtures.mlxV47Config.utf8))
                as? [String: Any])
        config["quantization"] = nil
        config["quantization_config"] = nil
        config["insert_layer_id"] = 0
        var text = try XCTUnwrap(config["text_config"] as? [String: Any])
        text["hidden_size"] = 64
        text["intermediate_size"] = 128
        text["num_hidden_layers"] = 4
        text["layer_types"] = [
            "linear_attention", "linear_attention", "linear_attention", "full_attention",
        ]
        text["num_attention_heads"] = 2
        text["num_key_value_heads"] = 1
        text["head_dim"] = 64
        text["linear_num_key_heads"] = 2
        text["linear_num_value_heads"] = 2
        text["linear_key_head_dim"] = 32
        text["linear_value_head_dim"] = 32
        text["rope_parameters"] = [
            "mrope_interleaved": true, "mrope_section": [3, 3, 2], "partial_rotary_factor": 0.25,
            "rope_theta": 10_000_000, "rope_type": "default",
        ]
        config["text_config"] = text
        var vision = try XCTUnwrap(config["vision_config"] as? [String: Any])
        vision["hidden_size"] = 32
        vision["intermediate_size"] = 64
        vision["num_attention_heads"] = 2
        vision["num_hidden_layers"] = 2
        config["vision_config"] = vision
        let data = try JSONSerialization.data(withJSONObject: config)
        let model = try JSONDecoder.json5().decode(MiniCPMV46Configuration.self, from: data)
        return MiniCPMV46(model)
    }

    private func makeQwen35() throws -> Qwen35 {
        let json = """
            {
                "model_type": "qwen3_5",
                "image_token_id": 248056,
                "video_token_id": 248057,
                "vision_start_token_id": 248053,
                "vision_end_token_id": 248054,
                "tie_word_embeddings": true,
                "text_config": {
                    "model_type": "qwen3_5_text",
                    "hidden_size": 32,
                    "num_hidden_layers": 4,
                    "intermediate_size": 64,
                    "num_attention_heads": 2,
                    "num_key_value_heads": 1,
                    "head_dim": 64,
                    "linear_num_value_heads": 2,
                    "linear_num_key_heads": 2,
                    "linear_key_head_dim": 32,
                    "linear_value_head_dim": 32,
                    "linear_conv_kernel_dim": 4,
                    "vocab_size": 248320,
                    "full_attention_interval": 4,
                    "tie_word_embeddings": true,
                    "rms_norm_eps": 1e-06,
                    "rope_parameters": {
                        "mrope_interleaved": true,
                        "mrope_section": [3, 3, 2],
                        "rope_type": "default",
                        "rope_theta": 10000000,
                        "partial_rotary_factor": 0.25
                    }
                },
                "vision_config": {
                    "model_type": "qwen3_5",
                    "depth": 1,
                    "hidden_size": 32,
                    "intermediate_size": 64,
                    "out_hidden_size": 32,
                    "num_heads": 2,
                    "patch_size": 16,
                    "spatial_merge_size": 2,
                    "temporal_patch_size": 2,
                    "num_position_embeddings": 2304,
                    "deepstack_visual_indexes": []
                }
            }
            """
        return Qwen35(try JSONDecoder().decode(Qwen35Configuration.self, from: Data(json.utf8)))
    }

    private let qwenPreprocessor = """
        {
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "merge_size": 2,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "image_processor_type": "Qwen2VLImageProcessorFast"
        }
        """
}

/// Character-level tokenizer: `\n` is 198 (as in the Qwen vocabulary), every other
/// character maps to `1000 + unicode scalar`.
private struct CharTokenizer: MLXLMCommon.Tokenizer {
    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        text.map { $0 == "\n" ? 198 : 1000 + Int($0.unicodeScalars.first!.value) }
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { nil }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] { [] }
}

/// Character-level tokenizer with the Qwen special tokens and a ChatML template in the
/// shape of Qwen3.5's (`<|vision_start|><|image_pad|><|vision_end|>` per image, before the
/// text).
private struct QwenTokenizer: MLXLMCommon.Tokenizer {
    static let special = [
        "<|im_start|>": 248_045, "<|im_end|>": 248_046, "<|vision_start|>": 248_053,
        "<|vision_end|>": 248_054, "<|image_pad|>": 248_056,
    ]

    func encode(text: String, addSpecialTokens: Bool) -> [Int] {
        var ids: [Int] = []
        var rest = Substring(text)
        outer: while let c = rest.first {
            for (token, id) in Self.special where rest.hasPrefix(token) {
                ids.append(id)
                rest = rest.dropFirst(token.count)
                continue outer
            }
            ids.append(c == "\n" ? 198 : 1000 + Int(c.unicodeScalars.first!.value))
            rest = rest.dropFirst()
        }
        return ids
    }

    func decode(tokenIds: [Int], skipSpecialTokens: Bool) -> String { "" }
    func convertTokenToId(_ token: String) -> Int? { Self.special[token] }
    func convertIdToToken(_ id: Int) -> String? { nil }
    var bosToken: String? { nil }
    var eosToken: String? { nil }
    var unknownToken: String? { nil }

    func applyChatTemplate(
        messages: [[String: any Sendable]], tools: [[String: any Sendable]]?,
        additionalContext: [String: any Sendable]?
    ) throws -> [Int] {
        var text = ""
        for message in messages {
            text += "<|im_start|>\(message["role"] as? String ?? "")\n"
            if let content = message["content"] as? String {
                text += content
            } else if let parts = message["content"] as? [[String: any Sendable]] {
                for part in parts {
                    if part["type"] as? String == "image" {
                        text += "<|vision_start|><|image_pad|><|vision_end|>"
                    } else if let t = part["text"] as? String {
                        text += t
                    }
                }
            }
            text += "<|im_end|>\n"
        }
        text += "<|im_start|>assistant\n"
        return encode(text: text, addSpecialTokens: false)
    }
}
