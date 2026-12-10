//
//  HalfResidency.swift
//  mlx-swift-lm
//
//  Dynamic residency: keep only the half of a VLM that a step needs (the vision tower for the
//  image, the language model for the answer) and read the other half back from its
//  safetensors when it is next needed. A port of the ExploraVist safety bench's version
//  (ML-RND vlm-bench/safety R20 and R21, from Dominick's
//  test/describe-qa-dynamic-residency). On an iPhone 18 Pro, Qwen3.5-4B at 1.24 MP peaked at
//  about 3.6 GB instead of 4.3 GB, and its image step took about 0.54 s longer. So it is a
//  fallback for memory pressure, not the default.
//

import Foundation
import MLX
import MLXLMCommon
import MLXNN

/// How much of a VLM's weights stay loaded between steps.
public enum VLMResidency: Sendable, Equatable {
    /// Every weight stays loaded: fastest.
    case allLoaded
    /// Only the half in use stays loaded; the other is read back from its files when needed.
    case dynamic
}

/// A VLM that can switch its residency after loading. Call it inside `ModelContainer.perform`,
/// so no request runs while it changes. `perform` alone is not enough: a request whose stream
/// was dropped can still run a decode step, so the caller must first wait for that request's
/// generation task to end. `weightsDirectory` is the folder it was loaded from. Dynamic
/// residency does not support LoRA adapters, because the reload reads only the model's files.
public protocol ResidencySwitchable: AnyObject {
    var residency: VLMResidency { get }
    func setResidency(_ residency: VLMResidency, weightsDirectory: URL) throws
}

enum HalfResidency {
    enum Failure: Error {
        case noWeightsDirectory
        /// The files did not hold every released tensor at its released shape, so the
        /// placeholders stay and the half stays released.
        case incompleteReload(missing: [String])
    }

    /// The name and shape of every parameter that `release` replaced.
    typealias Released = [String: [Int]]

    /// Replaces every parameter under `prefixes` with a one-element placeholder of the same
    /// dtype, then gives the freed buffers back to the system. Returns what it replaced, so
    /// `load` can check that the reload covers all of it.
    static func release(_ model: Module, prefixes: [String]) throws -> Released {
        let selected = model.parameters().flattened()
            .filter { entry in prefixes.contains { entry.0.hasPrefix($0) } }
        // Read the shapes first: `update` swaps the contents of these same arrays in place,
        // so after it every one of them has the placeholder's shape.
        let released = Dictionary(
            selected.map { ($0.0, $0.1.shape) }, uniquingKeysWith: { a, _ in a })
        let placeholders = selected.map { ($0.0, MLXArray.zeros([1], dtype: $0.1.dtype)) }
        try model.update(parameters: ModuleParameters.unflattened(placeholders), verify: .none)
        Memory.clearCache()
        return released
    }

    /// Reads the tensors under `prefixes` back from the safetensors in `directory`, with the
    /// same `sanitize` as `loadWeights`. The loader maps the files lazily, so only the selected
    /// tensors are read.
    ///
    /// It finds the files as `loadWeights` does (recursively, in enumeration order), and it
    /// throws `incompleteReload` before it changes the model when the files do not hold every
    /// tensor in `released` at its shape.
    static func load(
        _ model: Module, prefixes: [String], released: Released, directory: URL,
        sanitize: ([String: MLXArray], [String: String]) -> [String: MLXArray]
    ) throws {
        guard
            let enumerator = FileManager.default.enumerator(
                at: directory, includingPropertiesForKeys: nil)
        else { throw Failure.noWeightsDirectory }
        var files = [URL]()
        for case let url as URL in enumerator where url.pathExtension == "safetensors" {
            files.append(url)
        }
        var weights = [String: MLXArray]()
        var metadata = [String: String]()
        for url in files {
            let (w, m) = try loadArraysAndMetadata(url: url)
            for (key, value) in w { weights[key] = value }
            if metadata.isEmpty { metadata = m }
        }
        let subset = sanitize(weights, metadata)
            .filter { entry in prefixes.contains { entry.key.hasPrefix($0) } }
        weights.removeAll()
        let missing = released.filter { key, shape in subset[key]?.shape != shape }.keys.sorted()
        guard missing.isEmpty else { throw Failure.incompleteReload(missing: missing) }
        eval(Array(subset.values))
        try model.update(
            parameters: ModuleParameters.unflattened(subset.map { ($0.key, $0.value) }),
            verify: .none)
    }
}
