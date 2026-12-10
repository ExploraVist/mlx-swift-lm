//
//  MiniCPMV46.swift
//  mlx-swift-lm
//
//  Port of https://github.com/Blaizzy/mlx-vlm/tree/main/mlx_vlm/models/minicpmv4_6
//
//  MiniCPM-V 4.6 = SigLIP2-400M vision tower (+ VitMerger at layer 6 and a
//  final 2x2 Merger, 16x token downsample) + Qwen3.5-0.8B hybrid LLM
//  (reused from Qwen35.swift / Qwen35Language.Model).
//
//  MiniCPM-V 4.7 (`minicpmv4_7`) runs on the same classes: identical vision tower,
//  mergers and Qwen3.5 layers, an untied `lm_head`, "canvas" M-RoPE positions
//  (MiniCPMVCanvasRoPE.swift) and the chat-template prompt layout without the
//  `( … )` image wrapping (`MiniCPMVProcessor.PromptLayout.v47`).
//
//  Checkpoints: mlx-community/MiniCPM-V-4.6-4bit, mlx-community/MiniCPM-V-4.7-1B-4bit
//  Weight namespaces (already MLX-sanitized at conversion):
//    language_model.model.*   vision_tower.*   vit_merger.*   merger.mlp.*
//

import CoreImage
import Foundation
import MLX
import MLXLMCommon
import MLXNN

// MARK: - Instrumentation

/// Opt-in timing for callers that need the vision encoder's cost apart from the language
/// model's prefill (both otherwise land in one lazy evaluation at the first token).
///
/// When `visionEncoded` is set, `MiniCPMV46.prepare` evaluates the image features eagerly
/// and reports the wall time of the vision pass (tower, VitMerger and Merger) in
/// milliseconds. Unset, the default, `prepare` behaves exactly as before.
public enum MiniCPMV46Instrumentation {
    private static let storage = HookStorage()

    public static var visionEncoded: (@Sendable (Double) -> Void)? {
        get { storage.get() }
        set { storage.set(newValue) }
    }

    private final class HookStorage: @unchecked Sendable {
        private let lock = NSLock()
        private var hook: (@Sendable (Double) -> Void)?

        func get() -> (@Sendable (Double) -> Void)? {
            lock.lock()
            defer { lock.unlock() }
            return hook
        }

        func set(_ newValue: (@Sendable (Double) -> Void)?) {
            lock.lock()
            hook = newValue
            lock.unlock()
        }
    }
}

// MARK: - Configuration

public struct MiniCPMV46Configuration: Codable, Sendable {

    public struct VisionConfiguration: Codable, Sendable {
        public var hiddenSize: Int = 1152
        public var intermediateSize: Int = 4304
        public var hiddenLayers: Int = 27
        public var attentionHeads: Int = 16
        public var channels: Int = 3
        public var imageSize: Int = 980
        public var patchSize: Int = 14
        public var layerNormEps: Float = 1e-6

        enum CodingKeys: String, CodingKey {
            case hiddenSize = "hidden_size"
            case intermediateSize = "intermediate_size"
            case hiddenLayers = "num_hidden_layers"
            case attentionHeads = "num_attention_heads"
            case channels = "num_channels"
            case imageSize = "image_size"
            case patchSize = "patch_size"
            case layerNormEps = "layer_norm_eps"
        }

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            self.hiddenSize = try c.decodeIfPresent(Int.self, forKey: .hiddenSize) ?? 1152
            self.intermediateSize =
                try c.decodeIfPresent(Int.self, forKey: .intermediateSize) ?? 4304
            self.hiddenLayers = try c.decodeIfPresent(Int.self, forKey: .hiddenLayers) ?? 27
            self.attentionHeads = try c.decodeIfPresent(Int.self, forKey: .attentionHeads) ?? 16
            self.channels = try c.decodeIfPresent(Int.self, forKey: .channels) ?? 3
            self.imageSize = try c.decodeIfPresent(Int.self, forKey: .imageSize) ?? 980
            self.patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 14
            self.layerNormEps = try c.decodeIfPresent(Float.self, forKey: .layerNormEps) ?? 1e-6
        }
    }

    public let textConfiguration: Qwen35Configuration.TextConfiguration
    public let visionConfiguration: VisionConfiguration
    public var modelType: String = "minicpmv4_6"

    private let _imageTokenId: Int?
    public var imageTokenId: Int { _imageTokenId ?? 248_056 }
    private let _videoTokenId: Int?
    public var videoTokenId: Int { _videoTokenId ?? 248_057 }
    private let _insertLayerId: Int?
    public var insertLayerId: Int { _insertLayerId ?? 6 }
    private let _dropVisionLastLayer: Bool?
    public var dropVisionLastLayer: Bool { _dropVisionLastLayer ?? false }

    // MiniCPM-V 4.7 (`minicpmv4_7`) fields. Absent from 4.6 configs.

    /// `"canvas"` on 4.7: thumbnails and slices get 2-D positions on a shared canvas
    /// (see ``MiniCPMVCanvasRoPE``). `nil` on 4.6, which uses plain sequential positions.
    public let mropeMode: String?
    private let _downsampleMode: String?
    /// `"16x"` (default) or `"4x"` visual token downsampling.
    public var downsampleMode: String { _downsampleMode ?? "16x" }
    private let _imageStartId: Int?
    private let _imageEndId: Int?
    private let _sliceStartId: Int?
    private let _sliceEndId: Int?
    private let _newlineId: Int?

    /// 4.7 always uses canvas positions (transformers has no switch for it); `mrope_mode`
    /// is only written by the mlx-vlm conversion.
    public var usesCanvasRoPE: Bool { mropeMode == "canvas" || modelType == "minicpmv4_7" }

    /// Patch-grid to token-grid factor per side used by the canvas layout.
    public var canvasMergeFactor: Int { downsampleMode == "4x" ? 2 : 4 }

    public var canvasMarkers: MiniCPMVCanvasRoPE.Markers {
        let defaults = MiniCPMVCanvasRoPE.Markers.minicpmV47
        return .init(
            imageTokenId: imageTokenId,
            imageStartId: _imageStartId ?? defaults.imageStartId,
            imageEndId: _imageEndId ?? defaults.imageEndId,
            sliceStartId: _sliceStartId ?? defaults.sliceStartId,
            sliceEndId: _sliceEndId ?? defaults.sliceEndId,
            newlineId: _newlineId ?? defaults.newlineId)
    }

    enum CodingKeys: String, CodingKey {
        case textConfiguration = "text_config"
        case visionConfiguration = "vision_config"
        case modelType = "model_type"
        case _imageTokenId = "image_token_id"
        case _videoTokenId = "video_token_id"
        case _insertLayerId = "insert_layer_id"
        case _dropVisionLastLayer = "drop_vision_last_layer"
        case mropeMode = "mrope_mode"
        case _downsampleMode = "downsample_mode"
        case _imageStartId = "image_start_id"
        case _imageEndId = "image_end_id"
        case _sliceStartId = "slice_start_id"
        case _sliceEndId = "slice_end_id"
        case _newlineId = "newline_id"
    }
}

// MARK: - Vision (SigLIP2)

private enum MiniCPMV46Vision {

    final class Attention: Module {
        @ModuleInfo(key: "q_proj") var qProj: Linear
        @ModuleInfo(key: "k_proj") var kProj: Linear
        @ModuleInfo(key: "v_proj") var vProj: Linear
        @ModuleInfo(key: "out_proj") var outProj: Linear

        let numHeads: Int
        let headDim: Int
        let scale: Float

        init(_ config: MiniCPMV46Configuration.VisionConfiguration) {
            let dim = config.hiddenSize
            self.numHeads = config.attentionHeads
            self.headDim = dim / numHeads
            self.scale = pow(Float(headDim), -0.5)
            _qProj.wrappedValue = Linear(dim, dim, bias: true)
            _kProj.wrappedValue = Linear(dim, dim, bias: true)
            _vProj.wrappedValue = Linear(dim, dim, bias: true)
            _outProj.wrappedValue = Linear(dim, dim, bias: true)
            super.init()
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            let (B, L, D) = (x.dim(0), x.dim(1), x.dim(2))
            let q = qProj(x).reshaped(B, L, numHeads, headDim).transposed(0, 2, 1, 3)
            let k = kProj(x).reshaped(B, L, numHeads, headDim).transposed(0, 2, 1, 3)
            let v = vProj(x).reshaped(B, L, numHeads, headDim).transposed(0, 2, 1, 3)
            let out = MLXFast.scaledDotProductAttention(
                queries: q, keys: k, values: v, scale: scale, mask: .none
            )
            .transposed(0, 2, 1, 3)
            .reshaped(B, L, D)
            return outProj(out)
        }
    }

    final class MLP: Module, UnaryLayer {
        @ModuleInfo(key: "fc1") var fc1: Linear
        @ModuleInfo(key: "fc2") var fc2: Linear
        let act = GELU(approximation: .precise)

        init(_ config: MiniCPMV46Configuration.VisionConfiguration) {
            _fc1.wrappedValue = Linear(config.hiddenSize, config.intermediateSize, bias: true)
            _fc2.wrappedValue = Linear(config.intermediateSize, config.hiddenSize, bias: true)
            super.init()
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            fc2(act(fc1(x)))
        }
    }

    final class EncoderLayer: Module {
        @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
        @ModuleInfo(key: "layer_norm2") var layerNorm2: LayerNorm
        @ModuleInfo(key: "self_attn") var selfAttn: Attention
        @ModuleInfo(key: "mlp") var mlp: MLP

        init(_ config: MiniCPMV46Configuration.VisionConfiguration) {
            _layerNorm1.wrappedValue = LayerNorm(
                dimensions: config.hiddenSize, eps: config.layerNormEps)
            _layerNorm2.wrappedValue = LayerNorm(
                dimensions: config.hiddenSize, eps: config.layerNormEps)
            _selfAttn.wrappedValue = Attention(config)
            _mlp.wrappedValue = MLP(config)
            super.init()
        }

        func callAsFunction(_ x: MLXArray) -> MLXArray {
            var h = x + selfAttn(layerNorm1(x))
            h = h + mlp(layerNorm2(h))
            return h
        }
    }

    final class Encoder: Module {
        @ModuleInfo(key: "layers") var layers: [EncoderLayer]

        init(_ config: MiniCPMV46Configuration.VisionConfiguration) {
            _layers.wrappedValue = (0 ..< config.hiddenLayers).map { _ in EncoderLayer(config) }
            super.init()
        }
    }

    final class Embeddings: Module {
        @ModuleInfo(key: "patch_embedding") var patchEmbedding: Conv2d
        @ModuleInfo(key: "position_embedding") var positionEmbedding: Embedding

        let patchSize: Int
        let embedDim: Int

        init(_ config: MiniCPMV46Configuration.VisionConfiguration) {
            self.patchSize = config.patchSize
            self.embedDim = config.hiddenSize
            _patchEmbedding.wrappedValue = Conv2d(
                inputChannels: config.channels,
                outputChannels: config.hiddenSize,
                kernelSize: IntOrPair(config.patchSize),
                stride: IntOrPair(config.patchSize),
                bias: true
            )
            let side = config.imageSize / config.patchSize
            _positionEmbedding.wrappedValue = Embedding(
                embeddingCount: side * side, dimensions: config.hiddenSize)
            super.init()
        }

        private var positionGridSide: Int {
            let count = positionEmbedding.weight.dim(0)
            let side = Int(Double(count).squareRoot().rounded())
            return side * side == count ? side : 0
        }

        /// Position ids for an (h, w) patch grid using MiniCPM's bucketing over
        /// the pretrained (side x side) grid. CPU computation, exact port of
        /// `_build_position_buckets`.
        private func bucketPositionIds(h: Int, w: Int) -> [Int32] {
            let side = positionGridSide
            guard side > 1 else { return Array(repeating: 0, count: h * w) }
            // boundaries = 1/side, 2/side, ..., (side-1)/side
            func buckets(_ n: Int) -> [Int32] {
                let n = max(n, 1)
                return (0 ..< n).map { i -> Int32 in
                    let frac = min(Float(i) / Float(n), 1.0 - 1e-6)
                    // count of boundaries b where frac >= b
                    return Int32(min(Int(frac * Float(side)), side - 1))
                }
            }
            let bh = buckets(h)
            let bw = buckets(w)
            var ids = [Int32]()
            ids.reserveCapacity(h * w)
            for y in 0 ..< h {
                for x in 0 ..< w {
                    ids.append(bh[y] * Int32(side) + bw[x])
                }
            }
            return ids
        }

        /// Packed patch strip -> embeddings. `strip` is [patchSize, n*patchSize, C]
        /// (HWC), `tgt` = (h, w) patch grid with h*w == n.
        func callAsFunction(strip: MLXArray, h: Int, w: Int) -> MLXArray {
            let p = patchSize
            let n = strip.dim(1) / p
            let c = strip.dim(2)
            // [p, n*p, C] -> [p, n, p, C] -> [n, p, p, C] -> [n, p*p*C]
            var patches = strip.reshaped(p, n, p, c).transposed(1, 0, 2, 3).reshaped(n, p * p * c)
            patches = patches.asType(patchEmbedding.weight.dtype)
            // conv weight [O, kh, kw, C] -> [O, kh*kw*C]
            let weight = patchEmbedding.weight.reshaped(embedDim, p * p * c)
            var embeddings = matmul(patches, weight.transposed(1, 0))
            if let bias = patchEmbedding.bias {
                embeddings = embeddings + bias
            }
            let posIds = MLXArray(bucketPositionIds(h: h, w: w))
            embeddings = embeddings + positionEmbedding(posIds)
            return embeddings  // [n, D]
        }
    }

    final class VisionModel: Module {
        @ModuleInfo(key: "embeddings") var embeddings: Embeddings
        @ModuleInfo(key: "encoder") var encoder: Encoder
        @ModuleInfo(key: "post_layernorm") var postLayerNorm: LayerNorm

        init(_ config: MiniCPMV46Configuration.VisionConfiguration) {
            _embeddings.wrappedValue = Embeddings(config)
            _encoder.wrappedValue = Encoder(config)
            _postLayerNorm.wrappedValue = LayerNorm(
                dimensions: config.hiddenSize, eps: config.layerNormEps)
            super.init()
        }
    }
}

// MARK: - Mergers

/// Simple multi-head cross attention with q/k/v/out projections (all biased).
private final class MiniCPMV46CrossAttention: Module {
    @ModuleInfo(key: "q_proj") var qProj: Linear
    @ModuleInfo(key: "k_proj") var kProj: Linear
    @ModuleInfo(key: "v_proj") var vProj: Linear
    @ModuleInfo(key: "out_proj") var outProj: Linear

    let numHeads: Int
    let headDim: Int
    let scale: Float

    init(dim: Int, numHeads: Int) {
        self.numHeads = numHeads
        self.headDim = dim / numHeads
        self.scale = pow(Float(headDim), -0.5)
        _qProj.wrappedValue = Linear(dim, dim, bias: true)
        _kProj.wrappedValue = Linear(dim, dim, bias: true)
        _vProj.wrappedValue = Linear(dim, dim, bias: true)
        _outProj.wrappedValue = Linear(dim, dim, bias: true)
        super.init()
    }

    func callAsFunction(_ queries: MLXArray, _ keys: MLXArray, _ values: MLXArray) -> MLXArray {
        let (B, Lq, D) = (queries.dim(0), queries.dim(1), queries.dim(2))
        let Lk = keys.dim(1)
        let q = qProj(queries).reshaped(B, Lq, numHeads, headDim).transposed(0, 2, 1, 3)
        let k = kProj(keys).reshaped(B, Lk, numHeads, headDim).transposed(0, 2, 1, 3)
        let v = vProj(values).reshaped(B, Lk, numHeads, headDim).transposed(0, 2, 1, 3)
        let out = MLXFast.scaledDotProductAttention(
            queries: q, keys: k, values: v, scale: scale, mask: .none
        )
        .transposed(0, 2, 1, 3)
        .reshaped(B, Lq, D)
        return outProj(out)
    }
}

/// Window merger inserted mid-encoder: 2x2 window self-attention + MLP merge.
/// Halves the grid in each dimension.
private final class MiniCPMV46VitMerger: Module {
    @ModuleInfo(key: "pre_norm") var preNorm: LayerNorm
    @ModuleInfo(key: "self_attn") var selfAttn: MiniCPMV46CrossAttention
    @ModuleInfo(key: "layer_norm1") var layerNorm1: LayerNorm
    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo(key: "linear_2") var linear2: Linear
    let act = GELU(approximation: .precise)

    let groupH: Int
    let groupW: Int

    init(visionHiddenSize: Int, mergedHiddenSize: Int, numHeads: Int, group: (Int, Int) = (2, 2)) {
        self.groupH = group.0
        self.groupW = group.1
        let groupHidden = visionHiddenSize * groupH * groupW
        _preNorm.wrappedValue = LayerNorm(dimensions: groupHidden, eps: 1e-6)
        _selfAttn.wrappedValue = MiniCPMV46CrossAttention(
            dim: visionHiddenSize, numHeads: numHeads)
        _layerNorm1.wrappedValue = LayerNorm(dimensions: visionHiddenSize, eps: 1e-6)
        _linear1.wrappedValue = Linear(groupHidden, mergedHiddenSize, bias: true)
        _linear2.wrappedValue = Linear(mergedHiddenSize, visionHiddenSize, bias: true)
        super.init()
    }

    /// x: [gridH*gridW, D] -> ([gridH/2*gridW/2, D], gridH/2, gridW/2)
    func callAsFunction(_ x: MLXArray, gridH: Int, gridW: Int) -> (MLXArray, Int, Int) {
        let d = x.dim(-1)
        let mh = gridH / groupH
        let mw = gridW / groupW
        let groupTokens = groupH * groupW

        var windows = x.reshaped(gridH, gridW, d)
            .reshaped(mh, groupH, mw, groupW, d)
            .transposed(0, 2, 1, 3, 4)
            .reshaped(mh * mw, groupTokens, d)

        let normed = layerNorm1(windows)
        windows = windows + selfAttn(normed, normed, normed)

        let residual = windows.mean(axis: 1)  // [m, D]
        var merged = windows.reshaped(mh * mw, groupTokens * d)
        merged = preNorm(merged)
        merged = linear1(merged)
        merged = act(merged)
        merged = linear2(merged)
        return (merged + residual, mh, mw)
    }
}

private final class MiniCPMV46MergerBlock: Module, UnaryLayer {
    @ModuleInfo(key: "pre_norm") var preNorm: LayerNorm
    @ModuleInfo(key: "linear_1") var linear1: Linear
    @ModuleInfo(key: "linear_2") var linear2: Linear
    let act = GELU(approximation: .precise)

    init(hiddenSize: Int, outSize: Int) {
        _preNorm.wrappedValue = LayerNorm(dimensions: hiddenSize, eps: 1e-6)
        _linear1.wrappedValue = Linear(hiddenSize, hiddenSize, bias: true)
        _linear2.wrappedValue = Linear(hiddenSize, outSize, bias: true)
        super.init()
    }

    func callAsFunction(_ x: MLXArray) -> MLXArray {
        linear2(act(linear1(preNorm(x))))
    }
}

/// Final 2x2 spatial merge -> LLM hidden size.
private final class MiniCPMV46Merger: Module {
    @ModuleInfo(key: "mlp") var mlp: [MiniCPMV46MergerBlock]

    let kernelH: Int
    let kernelW: Int

    init(hiddenSize: Int, outSize: Int, mergerTimes: Int = 1, kernel: (Int, Int) = (2, 2)) {
        self.kernelH = kernel.0
        self.kernelW = kernel.1
        let mergeTokens = kernel.0 * kernel.1
        _mlp.wrappedValue = (0 ..< mergerTimes).map { i in
            MiniCPMV46MergerBlock(
                hiddenSize: hiddenSize * mergeTokens,
                outSize: i == mergerTimes - 1 ? outSize : hiddenSize
            )
        }
        super.init()
    }

    /// x: [gridH*gridW, D] -> ([gridH/2*gridW/2, outSize], h, w)
    func callAsFunction(_ x: MLXArray, gridH: Int, gridW: Int) -> (MLXArray, Int, Int) {
        var h = gridH
        var w = gridW
        var hidden = x
        for layer in mlp {
            let d = hidden.dim(-1)
            let mh = h / kernelH
            let mw = w / kernelW
            hidden = hidden.reshaped(h, w, d)
                .reshaped(mh, kernelH, mw, kernelW, d)
                .transposed(0, 2, 1, 3, 4)
                .reshaped(mh * mw, d * kernelH * kernelW)
            hidden = layer(hidden)
            h = mh
            w = mw
        }
        return (hidden, h, w)
    }
}

// MARK: - Language wrapper (reuses Qwen3.5 hybrid core)

private final class MiniCPMV46LanguageModel: Module {
    @ModuleInfo var model: Qwen35Language.Model
    @ModuleInfo(key: "lm_head") var lmHead: Linear?

    let textConfig: Qwen35Configuration.TextConfiguration

    init(_ textConfig: Qwen35Configuration.TextConfiguration) {
        self.textConfig = textConfig
        self.model = Qwen35Language.Model(textConfig)
        if !textConfig.tieWordEmbeddings {
            _lmHead.wrappedValue = Linear(
                textConfig.hiddenSize, textConfig.vocabularySize, bias: false)
        }
        super.init()
    }

    var faIdx: Int { model.faIdx }

    /// Offset of the next token in the KV cache (0 without a cache).
    func cacheOffset(_ cache: [KVCache?]?) -> Int {
        if let cache, let fa = cache[model.faIdx] {
            return fa.offset
        }
        return 0
    }

    /// MiniCPM-V injects vision via inputs_embeds. Without explicit `positionIds`,
    /// positions are sequential ids (`cacheOffset + ropeDelta + i`) broadcast to the
    /// 3 MRoPE axes (see language.py); 4.6 always uses `ropeDelta == 0`. 4.7 passes its
    /// canvas positions ([3, B, L]) for the prompt and its delta while decoding.
    func callAsFunction(
        _ inputs: MLXArray,
        inputsEmbeds: MLXArray? = nil,
        cache: [KVCache?]? = nil,
        positionIds: MLXArray? = nil,
        ropeDelta: Int = 0,
        lastPositionOnly: Bool = false
    ) -> MLXArray {
        let inputs2d = inputs.ndim == 1 ? inputs.expandedDimensions(axis: 0) : inputs
        let batch = inputs2d.dim(0)
        let seqLen = inputs2d.dim(1)

        var positions: MLXArray
        if let positionIds {
            positions = positionIds
        } else {
            let start = cacheOffset(cache) + ropeDelta
            positions = MLXArray(start ..< (start + seqLen)).asType(.int32)
            positions = broadcast(positions[.newAxis, .newAxis, 0...], to: [3, batch, seqLen])
        }

        var out = model(
            inputs2d, inputsEmbeds: inputsEmbeds, cache: cache, positionIds: positions)
        // A prompt's logits: the token iterator samples only the last row, so skip the
        // [B, L, vocab] array for the other rows. On an iPhone 18 Pro this cut the footprint
        // by about 0.7 GB with the same greedy answers (ML-RND vlm-bench/safety R24).
        if lastPositionOnly, out.dim(1) > 1 {
            out = out[0..., (out.dim(1) - 1)..., 0...]
        }

        if let lmHead {
            out = lmHead(out)
        } else {
            out = model.embedTokens.asLinear(out)
        }
        return out
    }

    func makeCache() -> [KVCache] {
        let interval = textConfig.fullAttentionInterval
        return (0 ..< textConfig.hiddenLayers).map { i in
            if (i % interval) == interval - 1 {
                return KVCacheSimple()
            }
            return MambaCache()
        }
    }
}

// MARK: - Main model

public class MiniCPMV46: Module, VLMModel {
    @ModuleInfo(key: "vision_tower") private var visionTower: MiniCPMV46Vision.VisionModel
    @ModuleInfo(key: "language_model") private var languageModel: MiniCPMV46LanguageModel
    @ModuleInfo(key: "vit_merger") private var vitMerger: MiniCPMV46VitMerger
    @ModuleInfo(key: "merger") private var merger: MiniCPMV46Merger

    public let config: MiniCPMV46Configuration

    public init(_ config: MiniCPMV46Configuration) {
        self.config = config
        _visionTower.wrappedValue = MiniCPMV46Vision.VisionModel(config.visionConfiguration)
        _languageModel.wrappedValue = MiniCPMV46LanguageModel(config.textConfiguration)
        _vitMerger.wrappedValue = MiniCPMV46VitMerger(
            visionHiddenSize: config.visionConfiguration.hiddenSize,
            mergedHiddenSize: config.visionConfiguration.intermediateSize * 4,
            numHeads: config.visionConfiguration.attentionHeads
        )
        _merger.wrappedValue = MiniCPMV46Merger(
            hiddenSize: config.visionConfiguration.hiddenSize,
            outSize: config.textConfiguration.hiddenSize
        )
        super.init()
    }

    public var vocabularySize: Int { config.textConfiguration.vocabularySize }

    public var loraLayers: [Module] { [] }

    public func newCache(parameters: GenerateParameters?) -> [KVCache] {
        languageModel.makeCache()
    }

    /// Run one packed slice through the vision tower (VitMerger inserted at
    /// `insertLayerId`) and the final Merger. Returns [tokens, llmHidden].
    private func visionFeatures(strip: MLXArray, h: Int, w: Int) -> MLXArray {
        var hidden = visionTower.embeddings(strip: strip, h: h, w: w)
        hidden = hidden.expandedDimensions(axis: 0)  // [1, n, D]

        var gridH = h
        var gridW = w
        for (index, layer) in visionTower.encoder.layers.enumerated() {
            hidden = layer(hidden)
            if index == config.insertLayerId {
                let (merged, mh, mw) = vitMerger(hidden[0], gridH: gridH, gridW: gridW)
                hidden = merged.expandedDimensions(axis: 0)
                gridH = mh
                gridW = mw
            }
        }
        hidden = visionTower.postLayerNorm(hidden)[0]

        let (tokens, _, _) = merger(hidden, gridH: gridH, gridW: gridW)
        return tokens
    }

    public func prepare(
        _ input: LMInput, cache: [any KVCache], windowSize _: Int?
    ) throws -> PrepareResult {
        var inputIds = input.text.tokens
        if inputIds.ndim == 1 {
            inputIds = inputIds.expandedDimensions(axis: 0)
        }

        var inputEmbeddings: MLXArray? = nil

        if let image = input.image, let frames = image.frames, !frames.isEmpty {
            let visionHook = MiniCPMV46Instrumentation.visionEncoded
            let visionStart = DispatchTime.now().uptimeNanoseconds
            let textEmbeds = languageModel.model.embedTokens(inputIds)

            // pixels: [1, patch, totalWidth, C] — slices concatenated on width.
            var pixels = image.pixels
            if pixels.ndim == 4 {
                pixels = pixels[0]
            }
            let patch = pixels.dim(0)

            var features: [MLXArray] = []
            var cursor = 0
            for frame in frames {
                let h = frame.h
                let w = frame.w
                let widthPx = h * w * patch
                let strip = pixels[0..., cursor ..< (cursor + widthPx), 0...]
                cursor += widthPx
                features.append(visionFeatures(strip: strip, h: h, w: w))
            }
            let imageFeatures = concatenated(features, axis: 0)
                .asType(textEmbeds.dtype)
            if let visionHook {
                eval(imageFeatures)
                visionHook(Double(DispatchTime.now().uptimeNanoseconds - visionStart) / 1_000_000)
            }

            inputEmbeddings = try scatterImageFeatures(
                features: imageFeatures,
                embeds: textEmbeds,
                inputIds: inputIds,
                placeholderId: config.imageTokenId
            )
        }

        let typedCache: [KVCache?]? = cache.isEmpty ? nil : cache.map { $0 }
        // Prefix cache stage B: continue from the prefix's rope delta, which a prepare in
        // between (another request) may have replaced.
        if input.image == nil, let arm = armedContinuation,
            arm.matches(cache, offset: languageModel.cacheOffset(typedCache))
        {
            armedContinuation = nil
            if case .ropeDelta(let delta) = arm.state { ropeDelta = delta }
        }
        var positionIds: MLXArray? = nil
        if config.usesCanvasRoPE {
            positionIds = try canvasPositionIds(
                inputIds: inputIds, frames: input.image?.frames ?? [],
                cacheOffset: languageModel.cacheOffset(typedCache))
        }
        let logits = languageModel(
            inputIds, inputsEmbeds: inputEmbeddings, cache: typedCache, positionIds: positionIds,
            lastPositionOnly: true)
        return .logits(LMOutput(logits: logits))
    }

    /// 4.7 canvas M-RoPE: `max(position) + 1 - length` of the prompt, so decode steps use
    /// `cacheOffset + ropeDelta` on all three axes. Kept on the model rather than in
    /// `LMOutput.State` because `TokenIterator.prepare` drops the state of a `.logits`
    /// prepare result. Set by every `prepare`; always 0 for 4.6.
    private(set) var ropeDelta = 0

    /// Prefix cache stage B's rope delta, for the prepare that continues the armed cache.
    private var armedContinuation: PrefixContinuationArm?

    /// Prompt positions [3, 1, L] for canvas M-RoPE; updates `ropeDelta`.
    ///
    /// A prompt that continues a non-empty cache (multi-turn reuse) is laid out on its own
    /// and shifted past the positions already in the cache.
    private func canvasPositionIds(inputIds: MLXArray, frames: [THW], cacheOffset: Int) throws
        -> MLXArray
    {
        let ids = inputIds[0].asArray(Int32.self).map(Int.init)
        let (positions, delta) = try MiniCPMVCanvasRoPE.positionIds(
            inputIds: ids, grids: frames.map { ($0.h, $0.w) }, markers: config.canvasMarkers,
            mergeFactor: config.canvasMergeFactor)
        let priorDelta = cacheOffset > 0 ? ropeDelta : 0
        let base = cacheOffset + priorDelta
        ropeDelta = priorDelta + delta
        let flat = positions.flatMap { $0.map { Int32($0 + base) } }
        return MLXArray(flat, [3, 1, ids.count])
    }

    public func callAsFunction(
        _ input: LMInput.Text, cache: [any KVCache]?, state _: LMOutput.State?
    ) -> LMOutput {
        let typedCache: [KVCache?]? = cache.map { c in c.map { $0 } }
        let logits = languageModel(
            input.tokens, inputsEmbeds: nil, cache: typedCache,
            ropeDelta: config.usesCanvasRoPE ? ropeDelta : 0)
        return LMOutput(logits: logits)
    }

    private func scatterImageFeatures(
        features: MLXArray, embeds: MLXArray, inputIds: MLXArray, placeholderId: Int
    ) throws -> MLXArray {
        let ids = inputIds[0].asArray(Int32.self)
        var indices: [UInt32] = []
        indices.reserveCapacity(features.dim(0))
        for (i, id) in ids.enumerated() where id == Int32(placeholderId) {
            indices.append(UInt32(i))
        }
        guard indices.count == features.dim(0) else {
            throw MiniCPMV46Error.placeholderMismatch(
                placeholders: indices.count, features: features.dim(0))
        }
        var flat = embeds[0]
        flat[MLXArray(indices)] = features
        return flat.expandedDimensions(axis: 0)
    }

    public func sanitize(weights: [String: MLXArray], metadata: [String: String]) -> [String:
        MLXArray]
    {
        if metadata["format"]?.lowercased() == "mlx" {
            return weights
        }
        return sanitize(weights: weights)
    }

    public func sanitize(weights: [String: MLXArray]) -> [String: MLXArray] {
        // mlx-community checkpoints are already in the target namespace; this
        // path only handles raw HF checkpoints (vpm./llm. style).
        var sanitized: [String: MLXArray] = [:]
        sanitized.reserveCapacity(weights.count)

        let normSuffixes = [
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            "model.norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
        ]

        for (originalKey, originalValue) in weights {
            var key = originalKey
            var value = originalValue

            if key.hasPrefix("model.") {
                key = String(key.dropFirst("model.".count))
            }
            if key.hasPrefix("llm.") {
                key = "language_model.model." + key.dropFirst("llm.".count)
            } else if key.hasPrefix("vpm.") {
                key = "vision_tower." + key.dropFirst("vpm.".count)
            } else if key.hasPrefix("language_model."), !key.hasPrefix("language_model.model.") {
                key = "language_model.model." + key.dropFirst("language_model.".count)
            } else if key.hasPrefix("lm_head.") {
                key = "language_model." + key
            }

            if key.contains("position_ids") { continue }

            if key.contains("conv1d.weight"), value.ndim == 3, value.dim(-1) != 1 {
                value = value.movedAxis(source: 2, destination: 1)
            }
            if key.hasSuffix("embeddings.patch_embedding.weight"), value.ndim == 4,
                value.dim(-1) != 3
            {
                value = value.transposed(0, 2, 3, 1)
            }
            if normSuffixes.contains(where: { key.hasSuffix($0) }), value.ndim == 1 {
                value = value + MLXArray(1, dtype: value.dtype)
            }

            sanitized[key] = value
        }

        if config.textConfiguration.tieWordEmbeddings {
            sanitized["language_model.lm_head.weight"] = nil
        }
        return sanitized
    }
}

enum MiniCPMV46Error: LocalizedError {
    case placeholderMismatch(placeholders: Int, features: Int)
    case imageProcessingFailed(String)

    var errorDescription: String? {
        switch self {
        case .placeholderMismatch(let p, let f):
            return "MiniCPM-V image placeholder span (\(p)) != vision feature count (\(f))"
        case .imageProcessingFailed(let msg):
            return "MiniCPM-V image processing failed: \(msg)"
        }
    }
}

// MARK: - Prefix cache

extension MiniCPMV46: PrefixCacheModel {
    var prefixImageTokenId: Int { config.imageTokenId }

    func promptPositions(tokens: [Int], frames: [THW]) throws -> PromptPositions {
        guard config.usesCanvasRoPE else {
            // 4.6: sequential ids on all three axes, delta 0.
            let ids = Array(0 ..< tokens.count)
            return PromptPositions(positions: [ids, ids, ids], ropeDelta: 0)
        }
        let (positions, delta) = try MiniCPMVCanvasRoPE.positionIds(
            inputIds: tokens, grids: frames.map { ($0.h, $0.w) }, markers: config.canvasMarkers,
            mergeFactor: config.canvasMergeFactor)
        return PromptPositions(positions: positions, ropeDelta: delta)
    }

    func prefixPositionState(after output: LMOutput) -> PrefixPositionState {
        .ropeDelta(ropeDelta)
    }

    func armContinuation(_ arm: PrefixContinuationArm) {
        armedContinuation = arm
    }
}

// MARK: - Processor

public struct MiniCPMVProcessorConfiguration: Codable, Sendable {
    public var maxSliceNums: Int = 9
    public var scaleResolution: Int = 448
    public var patchSize: Int = 14
    public var useImageId: Bool = true
    public var sliceMode: Bool = true
    public var imageMean: [CGFloat] = [0.5, 0.5, 0.5]
    public var imageStd: [CGFloat] = [0.5, 0.5, 0.5]

    enum CodingKeys: String, CodingKey {
        case maxSliceNums = "max_slice_nums"
        case scaleResolution = "scale_resolution"
        case patchSize = "patch_size"
        case useImageId = "use_image_id"
        case sliceMode = "slice_mode"
        case imageMean = "image_mean"
        case imageStd = "image_std"
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.maxSliceNums = try c.decodeIfPresent(Int.self, forKey: .maxSliceNums) ?? 9
        self.scaleResolution = try c.decodeIfPresent(Int.self, forKey: .scaleResolution) ?? 448
        self.patchSize = try c.decodeIfPresent(Int.self, forKey: .patchSize) ?? 14
        self.useImageId = try c.decodeIfPresent(Bool.self, forKey: .useImageId) ?? true
        self.sliceMode = try c.decodeIfPresent(Bool.self, forKey: .sliceMode) ?? true
        self.imageMean =
            try c.decodeIfPresent([CGFloat].self, forKey: .imageMean) ?? [
                0.5, 0.5, 0.5,
            ]
        self.imageStd = try c.decodeIfPresent([CGFloat].self, forKey: .imageStd) ?? [0.5, 0.5, 0.5]
    }
}

public final class MiniCPMVProcessor: UserInputProcessor {

    /// How the image block is wrapped in the user turn.
    public enum PromptLayout: Sendable {
        /// MiniCPM-V 4.6: `(<image_id>0</image_id><image>…</image><slice>…</slice>)\n{prompt}`.
        case v46
        /// MiniCPM-V 4.7 chat template: the `<|image_pad|>` item renders as
        /// `<image_id>0</image_id><image>…</image><slice>…</slice>` and is joined to the text
        /// with `\n`, without the parentheses.
        case v47
    }

    private let config: MiniCPMVProcessorConfiguration
    private let tokenizer: any Tokenizer
    private let layout: PromptLayout

    // Special token ids (MiniCPM-V 4.6 / 4.7 vocabulary)
    private let imStartId = 248_045  // <|im_start|>
    private let imEndId = 248_046  // <|im_end|>
    private let imageStartId = 248_078  // <image>
    private let imageEndId = 248_079  // </image>
    private let sliceStartId = 248_088  // <slice>
    private let sliceEndId = 248_089  // </slice>
    private let imageIdStartId = 248_090  // <image_id>
    private let imageIdEndId = 248_091  // </image_id>
    private let imagePadId = 248_056  // <|image_pad|> (fill token)
    private let tokenDivisor = 16  // downsample_mode "16x"

    public init(
        _ config: MiniCPMVProcessorConfiguration, tokenizer: any Tokenizer,
        layout: PromptLayout = .v46
    ) {
        self.config = config
        self.tokenizer = tokenizer
        self.layout = layout
    }

    // MARK: image slicing math (exact port of processing_minicpmv4_6.py)

    /// `max(round(length / patchSize) * patchSize, patchSize)`. Python's `round` is
    /// half-to-even (e.g. 364 / 56 = 6.5 -> 6); the 4.7 layout matches that. The 4.6 layout
    /// keeps its original half-away-from-zero rounding so 4.6 output is unchanged.
    private func ensureDivide(_ length: Int, _ patchSize: Int) -> Int {
        let rule: FloatingPointRoundingRule =
            layout == .v46 ? .toNearestOrAwayFromZero : .toNearestOrEven
        return max(Int((Double(length) / Double(patchSize)).rounded(rule)) * patchSize, patchSize)
    }

    private func findBestResize(
        _ size: (w: Int, h: Int), scaleResolution: Int, patchSize: Int, allowUpscale: Bool
    ) -> (w: Int, h: Int) {
        var width = size.w
        var height = size.h
        if width * height > scaleResolution * scaleResolution || allowUpscale {
            let ratio = Double(width) / Double(max(height, 1))
            height = Int(Double(scaleResolution) / max(ratio, 1e-6).squareRoot())
            width = Int(Double(height) * ratio)
        }
        let mergeFactor = patchSize * 4
        return (ensureDivide(width, mergeFactor), ensureDivide(height, mergeFactor))
    }

    private func getRefineSize(
        _ size: (w: Int, h: Int), grid: (x: Int, y: Int), scaleResolution: Int, patchSize: Int,
        allowUpscale: Bool
    ) -> (w: Int, h: Int) {
        let refineWidth = ensureDivide(size.w, grid.x)
        let refineHeight = ensureDivide(size.h, grid.y)
        let gridW = Double(refineWidth) / Double(grid.x)
        let gridH = Double(refineHeight) / Double(grid.y)
        let best = findBestResize(
            (Int(gridW), Int(gridH)), scaleResolution: scaleResolution, patchSize: patchSize,
            allowUpscale: allowUpscale)
        return (best.w * grid.x, best.h * grid.y)
    }

    private func getSlicedGrid(_ size: (w: Int, h: Int), maxSliceNums: Int) -> (x: Int, y: Int)? {
        let ratio =
            Double(size.w * size.h) / Double(config.scaleResolution * config.scaleResolution)
        let multiple = min(Int(ratio.rounded(.up)), maxSliceNums)
        if multiple <= 1 { return nil }

        var candidates: [Int] = []
        for gridNum in [multiple - 1, multiple, multiple + 1] {
            if gridNum == 1 || gridNum > maxSliceNums { continue }
            candidates.append(gridNum)
        }

        var grids: [(Int, Int)] = []
        for gridNum in candidates {
            var factor = 1
            while factor <= gridNum {
                if gridNum % factor == 0 {
                    grids.append((factor, gridNum / factor))
                }
                factor += 1
            }
        }

        let logRatio = log(Double(size.w) / Double(max(size.h, 1)))
        var best = (1, 1)
        var minError = Double.infinity
        for grid in grids {
            let error = abs(logRatio - log(Double(grid.0) / Double(grid.1)))
            if error < minError {
                best = grid
                minError = error
            }
        }
        return best
    }

    // MARK: image tensor helpers

    /// Bicubic resize + normalize + pack into a [patch, n*patch, C] strip.
    /// Returns (strip, h, w) with h,w in patch units.
    private func packedStrip(_ image: CIImage, size: (w: Int, h: Int)) throws -> (
        MLXArray, Int, Int
    ) {
        let resized = MediaProcessing.resampleBicubic(
            image, to: CGSize(width: size.w, height: size.h))
        // Core Image renders in its linear working space; the model was trained on
        // sRGB-encoded pixels (as the Python processor reads them), so put the sRGB
        // tone curve back before reading the values, as Qwen25VL does.
        // [1, C, H, W] float32 0...1
        var array = MediaProcessing.asMLXArray(MediaProcessing.inSRGBToneCurveSpace(resized))
        array = (array - 0.5) / 0.5
        // -> [H, W, C]
        array = array[0].transposed(1, 2, 0)

        let p = config.patchSize
        let h = size.h / p
        let w = size.w / p
        // crop any residual (sizes are multiples of 56 so this is a no-op)
        array = array[0 ..< (h * p), 0 ..< (w * p), 0...]
        // [H, W, C] -> [h, p, w, p, C] -> [p, h, w, p, C] -> [p, h*w*p, C]
        let c = array.dim(2)
        let strip = array.reshaped(h, p, w, p, c)
            .transposed(1, 0, 2, 3, 4)
            .reshaped(p, h * w * p, c)
        return (strip, h, w)
    }

    private func encode(_ text: String) -> [Int] {
        tokenizer.encode(text: text, addSpecialTokens: false)
    }

    // MARK: prompt extraction

    private func extractText(_ input: UserInput) -> String {
        switch input.prompt {
        case .text(let text):
            return text
        case .messages(let messages):
            let userTexts = messages.compactMap { message -> String? in
                guard message["role"] as? String == "user" else { return nil }
                return message["content"] as? String
            }
            return userTexts.last ?? ""
        case .chat(let messages):
            let userTexts = messages.filter { $0.role == .user }.map { $0.content }
            return userTexts.last ?? ""
        }
    }

    /// The chat's system message, if it has one: the last `.system` message's text.
    private func extractSystem(_ input: UserInput) -> String? {
        let texts: [String]
        switch input.prompt {
        case .text:
            return nil
        case .messages(let messages):
            texts = messages.compactMap { message -> String? in
                guard message["role"] as? String == "system" else { return nil }
                return message["content"] as? String
            }
        case .chat(let messages):
            texts = messages.filter { $0.role == .system }.map { $0.content }
        }
        // Trimmed, as the chat template trims each message's content.
        guard let text = texts.last?.trimmingCharacters(in: .whitespacesAndNewlines), !text.isEmpty
        else { return nil }
        return text
    }

    /// `<|im_start|>system\n{text}<|im_end|>\n`, as the model's ChatML chat template writes a
    /// system message, or nothing when the input has none.
    private func systemIds(_ input: UserInput) -> [Int] {
        guard let system = extractSystem(input) else { return [] }
        return [imStartId] + encode("system\n" + system) + [imEndId] + encode("\n")
    }

    // MARK: UserInputProcessor

    public func prepare(input: UserInput) async throws -> LMInput {
        // The chat template trims each message's content, so do the same.
        let prompt = extractText(input).trimmingCharacters(in: .whitespacesAndNewlines)

        // Text-only path
        if input.images.isEmpty {
            var ids: [Int] = systemIds(input) + [imStartId]
            ids += encode("user\n" + prompt)
            ids += [imEndId]
            ids += encode("\n")
            ids += [imStartId]
            ids += encode("assistant\n<think>\n\n</think>\n\n")
            return LMInput(tokens: MLXArray(ids.map { Int32($0) }).expandedDimensions(axis: 0))
        }

        // Image path (single image supported; first image used)
        let ciImage = try input.images[0].asCIImage()
        let oriented = MediaProcessing.apply(ciImage, processing: input.processing)
        let slicing = sliceLayout(oriented)

        var strips: [MLXArray] = []
        var frames: [THW] = []

        // Overview image (no upscale when sliced) + refined slices.
        let (overview, oh, ow) = try packedStrip(oriented, size: slicing.overview)
        strips.append(overview)
        frames.append(THW(1, oh, ow))

        if let grid = slicing.grid, let refineSize = slicing.refine {
            let refined = MediaProcessing.resampleBicubic(
                oriented, to: CGSize(width: refineSize.w, height: refineSize.h))
            let cellW = refineSize.w / grid.x
            let cellH = refineSize.h / grid.y
            for row in 0 ..< grid.y {
                for col in 0 ..< grid.x {
                    // CIImage origin is bottom-left; PIL crop boxes are top-left.
                    let top = row * cellH
                    let rect = CGRect(
                        x: CGFloat(col * cellW),
                        y: CGFloat(refineSize.h - top - cellH),
                        width: CGFloat(cellW),
                        height: CGFloat(cellH)
                    )
                    let cell = refined.cropped(to: rect)
                        .transformed(
                            by: CGAffineTransform(
                                translationX: -rect.origin.x, y: -rect.origin.y))
                    let (strip, sh, sw) = try packedStrip(cell, size: (cellW, cellH))
                    strips.append(strip)
                    frames.append(THW(1, sh, sw))
                }
            }
        }

        let ids = imageTokenIds(input, prompt: prompt, frames: frames, grid: slicing.grid)

        let pixels = concatenated(strips, axis: 1).expandedDimensions(axis: 0)

        return LMInput(
            text: .init(tokens: MLXArray(ids.map { Int32($0) }).expandedDimensions(axis: 0)),
            image: .init(pixels: pixels, frames: frames)
        )
    }

    // MARK: prompt layout

    /// Overview size, slice grid and refined size of an image, from its size alone.
    private func sliceLayout(_ oriented: CIImage) -> (
        overview: (w: Int, h: Int), grid: (x: Int, y: Int)?, refine: (w: Int, h: Int)?
    ) {
        let size = (
            w: Int(oriented.extent.width.rounded()), h: Int(oriented.extent.height.rounded())
        )
        let grid = config.sliceMode ? getSlicedGrid(size, maxSliceNums: config.maxSliceNums) : nil
        let overview = findBestResize(
            size, scaleResolution: config.scaleResolution, patchSize: config.patchSize,
            allowUpscale: grid == nil)
        guard let grid else { return (overview, nil, nil) }
        let refine = getRefineSize(
            size, grid: grid, scaleResolution: config.scaleResolution,
            patchSize: config.patchSize, allowUpscale: true)
        return (overview, grid, refine)
    }

    /// Token ids of an image prompt whose image has `frames` (overview first, then the slices
    /// row by row) laid out on `grid`.
    private func imageTokenIds(
        _ input: UserInput, prompt: String, frames: [THW], grid: (x: Int, y: Int)?
    ) -> [Int] {
        // Assemble token ids (4.7 drops the parentheses):
        // <|im_start|>user\n ( [image blocks] )\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
        let (open, close) = layout == .v46 ? ("(", ")") : ("", "")
        var ids: [Int] = systemIds(input) + [imStartId]
        ids += encode("user\n" + open)

        // <image_id>0</image_id>
        if config.useImageId {
            ids += [imageIdStartId]
            ids += encode("0")
            ids += [imageIdEndId]
        }

        // overview: <image> pads </image>
        let overviewTokens = (frames[0].h * frames[0].w) / tokenDivisor
        ids += [imageStartId]
        ids += Array(repeating: imagePadId, count: overviewTokens)
        ids += [imageEndId]

        // slices: rows of <slice> pads </slice>, newline between rows
        if let grid, frames.count > 1 {
            let sliceTokens = (frames[1].h * frames[1].w) / tokenDivisor
            let newlineIds = encode("\n")
            for row in 0 ..< grid.y {
                for _ in 0 ..< grid.x {
                    ids += [sliceStartId]
                    ids += Array(repeating: imagePadId, count: sliceTokens)
                    ids += [sliceEndId]
                }
                if row != grid.y - 1 {
                    ids += newlineIds
                }
            }
        }

        // An image-only user turn ends right after the image, as the template's trim leaves it.
        ids += encode(prompt.isEmpty ? close : close + "\n" + prompt)
        ids += [imEndId]
        ids += encode("\n")
        ids += [imStartId]
        ids += encode("assistant\n<think>\n\n</think>\n\n")

        return ids
    }
}

extension MiniCPMVProcessor: PromptTokenRendering {
    /// The token ids `prepare(input:)` gives, from the image size alone: no pixels are made.
    public func promptTokens(input: UserInput) throws -> [Int] {
        guard !input.images.isEmpty else {
            throw PrefixCache.Failure.unsupportedInput("text-only prompt")
        }
        let prompt = extractText(input).trimmingCharacters(in: .whitespacesAndNewlines)
        let oriented = MediaProcessing.apply(
            try input.images[0].asCIImage(), processing: input.processing)
        let slicing = sliceLayout(oriented)
        let p = config.patchSize
        var frames = [THW(1, slicing.overview.h / p, slicing.overview.w / p)]
        if let grid = slicing.grid, let refine = slicing.refine {
            let cell = THW(1, refine.h / grid.y / p, refine.w / grid.x / p)
            frames += Array(repeating: cell, count: grid.x * grid.y)
        }
        return imageTokenIds(input, prompt: prompt, frames: frames, grid: slicing.grid)
    }
}
