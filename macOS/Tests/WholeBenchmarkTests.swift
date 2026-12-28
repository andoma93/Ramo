import AppKit
import Darwin

extension ModelTests {
    static func wholeFixture() throws -> Data {
        let sizes = [[18284544, 18874368, 18284544], [17596416, 17006592, 16023552]]
        var orders: [[String: Any]] = []
        for (index, row) in sizes.enumerated() {
            let groups = row.map { ["kv_bytes": $0, "peak_bytes": 2_500_000_000,
                                    "first_token_ns": 10, "elapsed_ns": 100] }
            orders.append(["order": index, "reserve_mib": 2048, "headroom_mib": 4500, "min_headroom_mib": 10,
                           "observed_peak_bytes": 2_510_000_000, "verify_ns": 90, "setup_ns": 20, "close_ns": 5,
                           "session_ns": 420, "released": true, "groups": groups])
        }
        let object: [String: Any] = ["model": WholeBenchmarkReport.modelID, "revision": WholeBenchmarkReport.revisionID,
                                     "cache_mib": 2048, "process_budget_mib": 4096, "matched": 24, "orders": orders]
        return try JSONSerialization.data(withJSONObject: object, options: .sortedKeys)
    }

    static func fakeWholeBenchmark() throws {
        precondition(Array(CommandLine.arguments.dropFirst()) == ["--benchmark-qwen", "--allow-public-prompts"])
        usleep(100_000)
        FileHandle.standardOutput.write(try wholeFixture() + Data([10]))
    }

    @MainActor static func wholeBenchmarkTests() async throws {
        let data = try wholeFixture()
        let report = WholeBenchmarkReport.parse(data)!
        precondition(report.totalNs == 840 && report.orders[1].groups[2].kvBytes == 16023552)
        precondition(WholeBenchmarkReport.parse(Data(report.sanitizedJSON!.utf8))?.matched == 24)
        let json = String(decoding: data, as: UTF8.self)
        for (key, changed) in [
            (#""matched":24"#, #""matched":23"#), (#""released":true"#, #""released":false"#),
            (#""verify_ns":90"#, #""verify_ns":9223372036854775807"#), (#""headroom_mib":4500"#, #""headroom_mib":4000"#),
            (#""kv_bytes":18284544"#, #""kv_bytes":1"#), (#""peak_bytes":2500000000"#, #""peak_bytes":5000000000"#),
            (#""first_token_ns":10"#, #""first_token_ns":150"#), (#""order":1"#, #""order":2"#),
            (#""session_ns":420"#, #""session_ns":400"#), (#""cache_mib":2048"#, #""cache_mib":2048,"extra":"private""#),
            (WholeBenchmarkReport.revisionID, "different")
        ] {
            let invalid = json.replacingOccurrences(of: key, with: changed)
            precondition(invalid != json && WholeBenchmarkReport.parse(Data(invalid.utf8)) == nil)
        }
        precondition(WholeBenchmarkReport.parse(data + data) == nil)
        precondition(WholeBenchmarkReport.parse(Data(repeating: 32, count: 16_385) + data) == nil)
        let capacity = Data("insufficient memory for the native Qwen worker\n".utf8)
        precondition(WholeBenchmark.diagnostic(capacity) == WholeBenchmark.memoryIssue)
        precondition(WholeBenchmark.diagnostic(Data("unexpected diagnostic".utf8)) == WholeBenchmark.failure)

        let agent = FakeAgent()
        let model = DiscoveryModel(agent: agent, metalName: "Metal", macOSMajor: 15, expertHelperAvailable: { true })
        model.start(monitorSystem: false)
        defer { model.stop() }
        var state = screen(offer: false, persistent: true)
        let ready = ClusterModel(id: WholeBenchmarkReport.modelID, bytes: 42, enabled: true, state: "ready", done: 42)
        let disabled = ClusterModel(id: ready.id, bytes: 42, enabled: false, state: "ready", done: 42)
        let other = ClusterModel(id: "deepseek-v2-lite-chat-4bit", bytes: 42, enabled: true, state: "ready", done: 42)
        precondition(!WholeBenchmark.eligible(disabled) && !WholeBenchmark.eligible(other))
        for items in [[ready, ready], [other], [disabled]] {
            state.clusterModels = items
            agent.receive?(state)
            precondition(WholeBenchmark.issue(model, fingerprint: ourKey) != nil)
        }
        state.clusterModels = [ready]
        agent.receive?(state)
        precondition(WholeBenchmark.issue(model, fingerprint: ourKey) == nil)
        let inactive = WholeBenchmark(foreground: { false })
        inactive.start(model, fingerprint: ourKey)
        precondition(!inactive.running && !model.localRunActive)
        let runner = WholeBenchmark(foreground: { true })
        runner.start(model, fingerprint: peerKey)
        precondition(!runner.running && !model.localRunActive)

        func finished(_ benchmark: WholeBenchmark) async throws {
            for _ in 0..<300 where benchmark.running { try await Task.sleep(nanoseconds: 10_000_000) }
            precondition(!benchmark.running && !benchmark.stopping && !model.localRunActive)
        }
        runner.start(model, fingerprint: ourKey)
        precondition(runner.running && model.localRunActive && !model.idle)
        precondition(!model.canChangeClusterModel(ready, .prepare, fingerprint: ourKey))
        try await finished(runner)
        precondition(runner.report?.matched == 24 && runner.error == nil && model.idle)
        for action in ["cancel", "disable", "session", "quit", "timeout"] {
            agent.receive?(state)
            let current = WholeBenchmark(timeout: action == "timeout" ? 0.001 : 660, foreground: { true })
            current.start(model, fingerprint: ourKey)
            precondition(current.running && model.localRunActive)
            switch action {
            case "cancel": current.cancel()
            case "disable":
                var changed = state
                changed.clusterModels = [disabled]
                agent.receive?(changed)
            case "session": agent.receive?(screen(session("test", "pending")))
            case "quit": NotificationCenter.default.post(name: NSApplication.willTerminateNotification, object: nil)
            default: break
            }
            try await finished(current)
            precondition(current.report == nil && current.error != nil)
        }
        precondition(agent.commands.isEmpty)
    }
}
