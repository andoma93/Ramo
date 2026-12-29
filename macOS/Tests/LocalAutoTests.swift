import Foundation

enum LocalAutoTests {
    @MainActor static func run() throws {
        let files = FileManager.default
        let folder = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try files.createDirectory(at: folder, withIntermediateDirectories: false)
        defer { try? files.removeItem(at: folder) }
        let config = folder.appendingPathComponent("config.json")
        var metadata: [String: Any] = [
            "model_type": "qwen3_moe", "max_position_embeddings": 4096,
            "num_hidden_layers": 48, "num_experts": 128, "num_experts_per_tok": 8,
            "hidden_size": 2048, "moe_intermediate_size": 768, "tie_word_embeddings": false,
            "quantization": ["bits": 4, "group_size": 64]
        ]
        func check(_ expected: LocalModelProfile?) throws {
            try JSONSerialization.data(withJSONObject: metadata).write(to: config)
            precondition(LocalModelProfile.inspect(folder) == expected)
        }
        try check(.qwen30B)
        metadata["quantization"] = ["bits": 8, "group_size": 64]
        try check(.otherMoE)
        metadata["quantization"] = ["bits": 4, "group_size": 64, "model.layers.0.mlp.switch_mlp": ["bits": 3]] as [String: Any]
        try check(.otherMoE)
        metadata["model_type"] = "qwen3"
        try check(.mlx)
        metadata["auto_map"] = ["load": "other"]
        try check(nil)
        try Data(count: 65_537).write(to: config)
        precondition(LocalModelProfile.inspect(folder) == nil)
        let gguf = folder.appendingPathComponent("fixture.gguf")
        try Data().write(to: gguf)
        precondition(LocalModelProfile.inspect(gguf) == .gguf)
        precondition(!LocalModelProfile.hasNativeBuild(in: folder))
        let packages = folder.appendingPathComponent("lib/python3.13/site-packages")
        for marker in ["ramo/_ramo_native.cpython-313-darwin.so", "mlx-0.33.0.dist-info/METADATA",
                       "mlx_metal-0.33.0.dist-info/METADATA"] {
            precondition(!LocalModelProfile.hasNativeBuild(in: folder))
            let file = packages.appendingPathComponent(marker)
            try files.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data("fixture".utf8).write(to: file)
        }
        precondition(LocalModelProfile.hasNativeBuild(in: folder))

        func sample(_ available: Int, total: Int = 24 * 1024, pressure: Bool = false) -> MemoryBudget {
            MemoryBudget(availableMiB: available, totalMiB: total, lowMiB: 512, recommendedMiB: 1024,
                         maximumMiB: available, reserveMiB: total / 8, pauseReason: pressure ? "pressure" : nil)
        }
        let qwen = LocalModelProfile.qwen30B
        for profile in [LocalModelProfile.gguf, .mlx, .otherMoE] {
            precondition(profile.cache(budget: sample(12000), native: true) == nil)
        }
        for native in [true, false] {
            precondition(qwen.cache(budget: .unavailable, native: native) == nil)
            precondition(qwen.cache(budget: sample(12000, pressure: true), native: native) == nil)
            precondition(qwen.cache(budget: sample(4127), native: native) == nil)
            precondition(qwen.cache(budget: sample(4128), native: native)?.mib == 32)
            let smaller = qwen.cache(budget: sample(10000, total: 16384), native: native)!
            precondition(smaller.mib == 4096 && smaller.decode == .standard)
            let cache = qwen.cache(budget: sample(12000), native: native)!
            precondition(cache.mib == 6000 && cache.keepLoaded && cache.adaptive && cache.asynchronous)
            precondition(cache.streamlined == (native ? .m5 : nil))
            let input = LocalModelRunner.Input(backend: .mlx, path: folder.path, prompt: "Hello", limit: 32,
                                               stream: true, allowCPU: true, allowMetal: true, hasMetal: true, cache: cache)!
            precondition(input.nativeMetal == (native ? true : nil) && input.readers == (native ? 4 : nil))
            precondition(input.mixedExperts == nil && input.packedExperts == nil && input.gpuLayers == nil)
            precondition(input.stream == true && input.adaptiveCache == true && input.asyncExperts == true)
        }
        precondition(qwen.cache(budget: sample(9216), native: true)?.streamlined?.reserveRound == true)
    }
}
