//
//  PrefixCache.swift
//  mlx-swift-lm
//
//  Two-stage prefill for an image question ("prefix cache"). Stage A runs while the user is
//  still speaking: image preprocessing, the vision encoder and the prefill of every prompt
//  token before the question. Stage B runs when the question arrives and prefills only the
//  question and the rest of the turn on top of the stage A cache.
//
//  Ported from the ML-RND safety bench patch (R21 part B, `--prefix-cache on`). Supported
//  models: MiniCPM-V 4.6/4.7 (`MiniCPMV46`) and Qwen3.5 (`Qwen35`).
//

import Foundation
import MLX
import MLXLMCommon

/// A processor that can give the token ids of a prompt without making the image pixels.
/// The ids must equal `prepare(input:).text.tokens` for the same input.
public protocol PromptTokenRendering {
    func promptTokens(input: UserInput) throws -> [Int]
}

/// Two-stage prefill. Use both stages inside one `ModelContainer.perform` each, on the same
/// container:
///
/// ```swift
/// // While the user speaks (stage A):
/// let prompt = PrefixCache.Prompt(system: system, image: .ciImage(photo), textBeforeQuestion: "")
/// let prefix = try await container.perform { context in
///     try await PrefixCache.prepare(prompt, context: context)
/// }
/// // When the question arrives (stage B):
/// try await container.perform { context in
///     if let prefix, let next = try PrefixCache.continuation(of: prefix, question: q, context: context) {
///         let stream = try generateTokens(input: next.input, cache: next.cache, parameters: p, context: context)
///         ...
///     } else {
///         // No usable prefix: answer in one pass from prompt.userInput(question: q).
///     }
/// }
/// ```
public enum PrefixCache {

    public enum Failure: Error, LocalizedError {
        /// The input cannot be split (no image, a video, or a text-only prompt).
        case unsupportedInput(String)
        /// The model left part of the prefix unprocessed (`PrepareResult.tokens`).
        case incompletePrefill(Int)
        /// Stage B was already run on this prefix; its cache now holds an answer.
        case alreadyUsed
        /// Stage B was given a different model than stage A.
        case differentModel

        public var errorDescription: String? {
            switch self {
            case .unsupportedInput(let reason): return "prefix cache: unsupported input, \(reason)"
            case .incompletePrefill(let count):
                return "prefix cache: \(count) prefix tokens were left unprocessed"
            case .alreadyUsed: return "prefix cache: this prefix was already used"
            case .differentModel: return "prefix cache: the prefix belongs to another model"
            }
        }
    }

    /// Everything about the prompt except the question.
    public struct Prompt: @unchecked Sendable {
        public var system: String?
        public var image: UserInput.Image
        /// User text that comes before the question, joined to it as is (put any separator,
        /// such as a trailing space or newline, at its end). May be empty.
        public var textBeforeQuestion: String
        public var processing: UserInput.Processing
        public var additionalContext: [String: any Sendable]?

        public init(
            system: String? = nil, image: UserInput.Image, textBeforeQuestion: String = "",
            processing: UserInput.Processing = .init(),
            additionalContext: [String: any Sendable]? = nil
        ) {
            self.system = system
            self.image = image
            self.textBeforeQuestion = textBeforeQuestion
            self.processing = processing
            self.additionalContext = additionalContext
        }

        /// The one-pass input for `question`: the same prompt stage A + stage B prefill.
        public func userInput(question: String) -> UserInput {
            var chat: [Chat.Message] = []
            if let system { chat.append(.system(system)) }
            chat.append(.user(textBeforeQuestion + question, images: [image]))
            return UserInput(
                chat: chat, processing: processing, additionalContext: additionalContext)
        }
    }

    /// What stage B gives: pass `input` and `cache` to `generateTokens` / `generate` /
    /// `TokenIterator` in the same `perform` block, right away.
    public struct Continuation {
        /// The question tokens and the rest of the turn (no image).
        public let input: LMInput
        /// The prefix's cache. Generation extends it in place.
        public let cache: [KVCache]
        /// Token count of the whole prompt (prefix + `input`).
        public let promptTokenCount: Int
    }

    /// Number of leading tokens of `full` that stage A may prefill: the longest common prefix
    /// with `withoutQuestion` (another rendering of the same prompt without, or with a
    /// different, question), capped so at least one token of `full` is left for stage B.
    public static func splitIndex(full: [Int], withoutQuestion: [Int]) -> Int {
        var k = 0
        while k < full.count, k < withoutQuestion.count, full[k] == withoutQuestion[k] { k += 1 }
        return max(min(k, full.count - 1), 0)
    }

    /// Stand-in questions rendered in stage A. The prefix is the part of the prompt they all
    /// share, so it ends before any token that the question's first character could change
    /// (a letter, a digit or a punctuation mark merging into the token before it). Stage B
    /// checks the real question against the prefix and declines when they differ.
    static let probeQuestions = ["A", "1", "?"]

    /// Stage A: preprocess the image, run the vision encoder and prefill every token before
    /// the question into a new cache. Everything is evaluated before it returns.
    ///
    /// Returns nil when this model or processor has no prefix cache, or when the prompt has
    /// no prefix that can be split off exactly (answer in one pass then).
    public static func prepare(
        _ prompt: Prompt, context: ModelContext, parameters: GenerateParameters? = nil
    ) async throws -> PreparedPrefix? {
        guard let model = context.model as? any PrefixCacheModel,
            let renderer = context.processor as? any PromptTokenRendering
        else { return nil }

        let probeInput = prompt.userInput(question: probeQuestions[0])
        let prepared = try await context.processor.prepare(input: probeInput)
        guard let image = prepared.image, let frames = image.frames, !frames.isEmpty,
            prepared.video == nil
        else { return nil }
        let tokens = prepared.text.tokens.reshaped(-1).asArray(Int32.self).map(Int.init)
        // The pixel-free rendering must agree with the processor, or stage B cannot trust it.
        guard try renderer.promptTokens(input: probeInput) == tokens else { return nil }

        var k = tokens.count - 1
        for question in probeQuestions.dropFirst() {
            let other = try renderer.promptTokens(input: prompt.userInput(question: question))
            k = min(k, splitIndex(full: tokens, withoutQuestion: other))
        }
        guard
            try isExactSplit(
                model: model, tokens: tokens, split: k, frames: frames)
        else { return nil }

        let prefixInput = LMInput(
            text: .init(tokens: MLXArray(tokens[..<k].map { Int32($0) })[.newAxis, 0...]),
            image: image)
        let cache = model.newCache(parameters: parameters)
        let state: PrefixPositionState
        switch try model.prepare(prefixInput, cache: cache, windowSize: nil) {
        case .logits(let output):
            eval(output.logits)
            state = model.prefixPositionState(after: output)
        case .tokens(let rest):
            throw Failure.incompletePrefill(rest.tokens.size)
        }
        for c in cache { eval(c.state) }

        return PreparedPrefix(
            prompt: prompt, tokens: Array(tokens[..<k]), cache: cache, imageFrames: frames,
            positionState: state, model: model)
    }

    /// Stage B: the input and cache that prefill only the question and the rest of the turn.
    ///
    /// Returns nil when the prompt with this question does not continue the prefix exactly
    /// (its tokens or positions differ); answer in one pass from
    /// `prefix.prompt.userInput(question:)` then. A prefix serves one question: a second call
    /// throws `Failure.alreadyUsed`.
    public static func continuation(
        of prefix: PreparedPrefix, question: String, context: ModelContext
    ) throws -> Continuation? {
        guard !prefix.isUsed else { throw Failure.alreadyUsed }
        guard let model = context.model as? any PrefixCacheModel,
            let renderer = context.processor as? any PromptTokenRendering
        else { return nil }
        guard ObjectIdentifier(model) == prefix.modelID else { throw Failure.differentModel }

        let full = try renderer.promptTokens(input: prefix.prompt.userInput(question: question))
        let k = prefix.tokens.count
        guard full.count > k, Array(full[..<k]) == prefix.tokens,
            try isExactSplit(model: model, tokens: full, split: k, frames: prefix.imageFrames)
        else { return nil }

        model.armContinuation(
            PrefixContinuationArm(cache: prefix.cache, offset: k, state: prefix.positionState))
        prefix.isUsed = true
        let rest = MLXArray(full[k...].map { Int32($0) })[.newAxis, 0...]
        return Continuation(
            input: LMInput(text: .init(tokens: rest)), cache: prefix.cache,
            promptTokenCount: full.count)
    }

    // MARK: Positions

    /// Positions of `tokens` when `tokens[..<split]` are prefilled first (with the image) and
    /// the rest continues that cache: the prefix's own positions, then `index + ropeDelta` of
    /// the prefix, which is how both models place text that continues a cache.
    static func stitchedPositions(
        model: any PrefixCacheModel, tokens: [Int], split k: Int, frames: [THW]
    ) throws -> PromptPositions {
        let prefix = try model.promptPositions(tokens: Array(tokens[..<k]), frames: frames)
        let positions = prefix.positions.map { axis in
            axis + (k ..< tokens.count).map { $0 + prefix.ropeDelta }
        }
        return PromptPositions(positions: positions, ropeDelta: prefix.ropeDelta)
    }

    /// True when the split prefill gives every token, and the decode steps after it, the
    /// positions of one prefill of `tokens`. False when the image is not wholly in the
    /// prefix, or when a token after the split changes the layout of the prefix (MiniCPM-V
    /// 4.7 counts a "\n" right after the image as part of the image's canvas).
    static func isExactSplit(
        model: any PrefixCacheModel, tokens: [Int], split k: Int, frames: [THW]
    ) throws -> Bool {
        guard k > 0, k < tokens.count else { return false }
        let image = model.prefixImageTokenId
        let imageTokens = tokens.reduce(0) { $0 + ($1 == image ? 1 : 0) }
        guard imageTokens > 0, !tokens[k...].contains(image) else { return false }
        let full = try model.promptPositions(tokens: tokens, frames: frames)
        let stitched = try stitchedPositions(model: model, tokens: tokens, split: k, frames: frames)
        return full == stitched
    }
}

/// The result of stage A: the KV cache of the prompt up to the question and the position
/// state the model needs to continue it.
///
/// Holds the cache (the image and prefix tokens' keys and values) until it is released, so
/// drop it once the question is answered or abandoned. Dropping it unused is safe: nothing
/// else refers to it. Not thread safe: use it only inside `ModelContainer.perform`.
public final class PreparedPrefix: @unchecked Sendable {
    /// The prompt it was made from; `prompt.userInput(question:)` is the one-pass fallback.
    public let prompt: PrefixCache.Prompt
    /// Token ids in the cache.
    public let tokens: [Int]
    /// The prefix's KV cache.
    public let cache: [KVCache]
    /// Image grid of the prefix (one entry per thumbnail or slice).
    public let imageFrames: [THW]
    /// True once stage B ran: the cache then holds the answer too.
    public internal(set) var isUsed = false

    let positionState: PrefixPositionState
    let modelID: ObjectIdentifier

    init(
        prompt: PrefixCache.Prompt, tokens: [Int], cache: [KVCache], imageFrames: [THW],
        positionState: PrefixPositionState, model: any PrefixCacheModel
    ) {
        self.prompt = prompt
        self.tokens = tokens
        self.cache = cache
        self.imageFrames = imageFrames
        self.positionState = positionState
        self.modelID = ObjectIdentifier(model)
    }
}

// MARK: - Model side

/// [3][L] (temporal, height, width) position ids of a prompt and its rope delta
/// (`max(position) + 1 - L`; decode steps use `cacheOffset + ropeDelta`).
struct PromptPositions: Equatable {
    var positions: [[Int]]
    var ropeDelta: Int
}

/// What a model keeps from the stage A prefill to place the stage B tokens.
enum PrefixPositionState {
    /// MiniCPM-V: the rope delta the model otherwise keeps only until the next prepare.
    case ropeDelta(Int)
    /// Qwen3.5: the M-RoPE state (position ids and deltas) of the prefix, which
    /// `TokenIterator` drops after a prepare.
    case state(LMOutput.State?)
}

/// Stage B's position state, waiting for the prepare that continues `cache`.
/// Holds the cache weakly: an arm whose cache was dropped matches nothing.
struct PrefixContinuationArm {
    private weak var cache: AnyObject?
    let offset: Int
    let state: PrefixPositionState

    init(cache: [KVCache], offset: Int, state: PrefixPositionState) {
        self.cache = cache[0] as AnyObject
        self.offset = offset
        self.state = state
    }

    /// True for the prefill that continues the armed cache from where stage A left it.
    func matches(_ cache: [any KVCache], offset: Int) -> Bool {
        guard let armed = self.cache, let first = cache.first else { return false }
        return (first as AnyObject) === armed && offset == self.offset
    }
}

/// A model with a prefix cache. Its `prepare` must, for a text-only input that continues a
/// cache armed with `armContinuation`, place the tokens at `index + ropeDelta` of the prefix
/// (see `PrefixCache.stitchedPositions`).
protocol PrefixCacheModel: LanguageModel, AnyObject {
    /// Token id of the image placeholders in the prompt.
    var prefixImageTokenId: Int { get }
    /// Positions of `tokens` prefilled in one prepare from an empty cache.
    func promptPositions(tokens: [Int], frames: [THW]) throws -> PromptPositions
    /// The position state after the stage A prepare that returned `output`.
    func prefixPositionState(after output: LMOutput) -> PrefixPositionState
    /// Hand the prefix's position state to the next prepare that continues its cache.
    func armContinuation(_ arm: PrefixContinuationArm)
}
