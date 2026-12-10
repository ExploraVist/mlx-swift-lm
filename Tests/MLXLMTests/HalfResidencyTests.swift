// Release and reload of one half of a model, as Qwen3.5's dynamic residency does it.

import Foundation
import MLX
import MLXNN
import XCTest

@testable import MLXVLM

final class HalfResidencyTests: XCTestCase {

    private final class Tiny: Module {
        @ModuleInfo(key: "vision_tower") var vision: Linear
        @ModuleInfo(key: "language_model") var language: Linear

        override init() {
            _vision.wrappedValue = Linear(4, 3)
            _language.wrappedValue = Linear(3, 2)
        }
    }

    private func saveWeights(_ model: Module, to directory: URL) throws {
        let arrays = Dictionary(uniqueKeysWithValues: model.parameters().flattened())
        try save(arrays: arrays, url: directory.appendingPathComponent("model.safetensors"))
    }

    private func tempDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("half-residency-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: url) }
        return url
    }

    /// `release` reports the real shapes, and `load` puts back the same values.
    func testReleaseThenLoadRestoresTheHalf() throws {
        let model = Tiny()
        eval(model)
        let directory = try tempDirectory()
        try saveWeights(model, to: directory)
        let before = model.vision.weight.asArray(Float.self)

        let released = try HalfResidency.release(model, prefixes: ["vision_tower."])
        XCTAssertEqual(released["vision_tower.weight"], [3, 4])
        XCTAssertEqual(released["vision_tower.bias"], [3])
        XCTAssertEqual(model.vision.weight.shape, [1])
        XCTAssertEqual(model.language.weight.shape, [2, 3], "the other half stays loaded")

        try HalfResidency.load(
            model, prefixes: ["vision_tower."], released: released, directory: directory,
            sanitize: { weights, _ in weights })
        XCTAssertEqual(model.vision.weight.shape, [3, 4])
        XCTAssertEqual(model.vision.weight.asArray(Float.self), before)
    }

    /// Files that miss a released tensor make `load` throw and leave the placeholders.
    func testLoadWithoutTheTensorsThrowsAndChangesNothing() throws {
        let model = Tiny()
        eval(model)
        let directory = try tempDirectory()
        let released = try HalfResidency.release(model, prefixes: ["vision_tower."])

        XCTAssertThrowsError(
            try HalfResidency.load(
                model, prefixes: ["vision_tower."], released: released, directory: directory,
                sanitize: { weights, _ in weights }))
        XCTAssertEqual(model.vision.weight.shape, [1])
    }
}
