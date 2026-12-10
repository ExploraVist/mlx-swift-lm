// A model whose prepare returns logits with state must see that state on its first decode step.

import Foundation
import MLX
import MLXNN
import Testing

@testable import MLXLMCommon

private let prefillMarkKey = LMOutput.Key<Int>("test.prefillMark")

/// Returns logits from prepare with a marked state, and records the state each decode step gets.
private final class StateRecordingModel: Module, LanguageModel, KVCacheDimensionProvider {
    var kvHeads: [Int] { [] }
    private(set) var seenMarks: [Int?] = []

    func prepare(_ input: LMInput, cache: [KVCache], windowSize: Int?) throws -> PrepareResult {
        var state = LMOutput.State()
        state[prefillMarkKey] = 7
        return .logits(LMOutput(logits: MLXArray.zeros([1, 1, 4]), state: state))
    }

    func callAsFunction(_ input: LMInput.Text, cache: [KVCache]?, state: LMOutput.State?)
        -> LMOutput
    {
        seenMarks.append(state?[prefillMarkKey])
        return LMOutput(logits: MLXArray.zeros([1, 1, 4]), state: state)
    }

    func callAsFunction(_ inputs: MLXArray, cache: [KVCache]?) -> MLXArray {
        MLXArray.zeros([1, 1, 4])
    }
}

@Test
func testPrefillLogitsStateReachesTheFirstDecodeStep() throws {
    let model = StateRecordingModel()
    var iterator = try TokenIterator(
        input: LMInput(tokens: MLXArray([Int32(1), 2, 3])), model: model,
        parameters: GenerateParameters(maxTokens: 3, temperature: 0))
    _ = iterator.next()
    _ = iterator.next()
    #expect(model.seenMarks.first == 7, "the first decode step got the prefill state")
    #expect(model.seenMarks.allSatisfy { $0 == 7 })
}
