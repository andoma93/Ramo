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
        try providerBenchmarkTests()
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
        let mismatch = "native Qwen output did not match the public reference"
        precondition(WholeBenchmark.diagnostic(Data("\(mismatch)\n".utf8)).hasPrefix("The generated tokens"))
        for order in 0..<2 {
            for group in 0..<3 {
                let message = Data("\(mismatch) at order \(order) group \(group)\n".utf8)
                precondition(WholeBenchmark.diagnostic(message).hasPrefix("Order \(order + 1), group \(group + 1) "))
            }
        }
        for suffix in ["at order 2 group 0", "at order 0 group 3", "at order 0 group 0 extra"] {
            precondition(WholeBenchmark.diagnostic(Data("\(mismatch) \(suffix)\n".utf8)) == WholeBenchmark.failure)
        }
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
        for action in ["cancel", "disable", "session", "trusted", "quit", "timeout"] {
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
            case "trusted":
                var request = session("trusted", "active", known: true, mib: 4096, workload: .catalog)
                request.wholeJob = true
                request.trusted = true
                var changed = screen(request, persistent: true)
                changed.clusterModels = [ready]
                agent.receive?(changed)
                precondition(model.providingBenchmark && current.stopping)
            case "quit": NotificationCenter.default.post(name: NSApplication.willTerminateNotification, object: nil)
            default: break
            }
            try await finished(current)
            precondition(current.report == nil && current.error != nil)
        }
        precondition(agent.commands.isEmpty)
    }
}

extension ModelTests {
    @MainActor static func providerBenchmarkTests() throws {
        let agent = FakeAgent()
        let model = DiscoveryModel(agent: agent, canApproveFromSheet: { false }, metalName: "Metal",
                                   macOSMajor: 15, expertHelperAvailable: { true })
        model.start(monitorSystem: false)
        defer { model.stop() }
        let update = agent.receive!
        let qwen = ClusterModel(id: WholeBenchmarkReport.modelID, bytes: 42, enabled: true, state: "ready", done: 42)
        let disabled = ClusterModel(id: qwen.id, bytes: 42, enabled: false, state: "ready", done: 42)
        let memory = MemoryBudget(availableMiB: 8192, totalMiB: 16384, lowMiB: 2048,
                                  recommendedMiB: 4096, maximumMiB: 6144, reserveMiB: 2048)
        let trusted = DeviceAccess(workload: .blocks, adaptive: false, mib: 0, seconds: 0, link: "", trusted: true)
        let peer = DeviceInfo(fingerprint: peerKey, blocked: false, access: trusted)
        let second = DeviceInfo(fingerprint: newKey, blocked: false, access: trusted)
        func snapshot(_ known: [DeviceInfo], _ active: Session? = nil, offer: Bool = true, limit: Int = 4096,
                      room: MemoryBudget? = nil, devices: [ClusterModel]? = nil) -> Snapshot {
            var value = screen(active, offer: offer, known: known, limit: limit, persistent: true, budget: room ?? memory)
            value.clusterModels = devices ?? [qwen]
            return value
        }
        func checkStop(_ id: String) throws {
            let data = try JSONEncoder().encode(agent.take("stopWholeBenchmark"))
            let wire = try JSONSerialization.jsonObject(with: data) as! [String: String]
            precondition(wire == ["op": "stopWholeBenchmark", "fingerprint": ourKey, "id": id])
        }

        let ready = snapshot([peer, second])
        update(ready)
        precondition(model.benchmarkIssue(fingerprint: ourKey) == nil)
        precondition(model.benchmarkIssue(fingerprint: peerKey) != nil)
        precondition(!model.providingBenchmark && model.canRequest && LocalModelRunner.available(model))
        precondition(!model.stopWholeBenchmark(fingerprint: ourKey, id: "inactive"))
        let scoped = DeviceAccess(workload: .blocks, adaptive: false, mib: 4096, seconds: 300, link: "wifi")
        let untrusted = DeviceInfo(fingerprint: peerKey, blocked: false, access: scoped)
        let blocked = DeviceInfo(fingerprint: peerKey, blocked: true, access: trusted)
        let selfEntry = DeviceInfo(fingerprint: ourKey, blocked: false, access: trusted)
        let duplicate = DeviceInfo(fingerprint: peerKey.lowercased(), blocked: false, access: trusted)
        let malformed = DeviceInfo(fingerprint: "bad", blocked: false, access: trusted)
        let smallHost = MemoryBudget(availableMiB: 5632, totalMiB: 8192, lowMiB: 1800,
                                     recommendedMiB: 3200, maximumMiB: 4608, reserveMiB: 1024)
        // A 14 MiB budget gap and a drop in available RAM need different remedies.
        let enough = MemoryBudget(availableMiB: 6187, totalMiB: 16384, lowMiB: 1648,
                                  recommendedMiB: 2884, maximumMiB: 4120, reserveMiB: 2048)
        update(snapshot([peer], limit: 4082, room: enough))
        precondition(model.benchmarkIssue(fingerprint: ourKey)?.contains("Current budget is 14 MiB short") == true)
        precondition(enough.benchmarkMemoryIssue == nil)
        update(snapshot([peer], limit: 4096, room: enough))
        precondition(model.benchmarkIssue(fingerprint: ourKey) == nil)
        let short = MemoryBudget(availableMiB: 6143, totalMiB: 16384, lowMiB: 1638,
                                 recommendedMiB: 2866, maximumMiB: 4095, reserveMiB: 2048)
        update(snapshot([peer], room: short))
        precondition(model.benchmarkIssue(fingerprint: ourKey)?.contains("Live memory is 1 MiB short") == true)
        let both = short.benchmarkIssue(savedLimitMiB: 4082)
        precondition(both?.contains("14 MiB short") == true && both?.contains("1 MiB short") == true)
        precondition(smallHost.benchmarkMemoryIssue?.contains("512 MiB short") == true)
        precondition(MemoryBudget.unavailable.benchmarkMemoryIssue != nil)
        var paused = enough
        paused.pauseReason = "pressure"
        precondition(paused.benchmarkMemoryIssue == paused.pauseAdvice)
        for unit in [MemoryUnit.mib, MemoryUnit.gib] {
            precondition(unit.parse(unit.format(MemoryBudget.benchmarkMiB)) == 4096)
        }
        update(snapshot([second]))
        precondition(model.benchmarkIssue(fingerprint: ourKey) == nil)
        for value in [snapshot([]), snapshot([peer, duplicate]), snapshot([untrusted]), snapshot([blocked]),
                      snapshot([peer], room: smallHost),
                      snapshot([selfEntry, malformed, duplicate]), snapshot([peer], offer: false), snapshot([peer], limit: 4095),
                      snapshot([peer], room: sampleBudget), snapshot([peer], devices: [disabled]),
                      snapshot([peer], session("busy", "active"))] {
            update(value)
            precondition(model.benchmarkIssue(fingerprint: ourKey) != nil && !model.providingBenchmark)
        }
        update(ready)
        model.setLocalRunActive(true)
        precondition(model.benchmarkIssue(fingerprint: ourKey) != nil)
        model.setLocalRunActive(false)
        precondition(agent.commands.isEmpty)

        // The agent marks an active catalog session once the trusted benchmark starts.
        let wire = """
        {"id":"first","state":"active","fingerprint":"\(peerKey)","known":true,"mib":4096,
         "seconds":600,"remaining":0,"used":0,"progress":0,"route":"wifi","reason":"","result":"",
         "workload":"catalog","adaptive":false,"peer":"a","trusted":true,"unlimited":true,"wholeJob":true}
        """
        let job = try JSONDecoder().decode(Session.self, from: Data(wire.utf8))
        var catalog = job
        catalog.wholeJob = nil
        update(snapshot([peer], catalog))
        precondition(!model.providingBenchmark && !model.stopWholeBenchmark(fingerprint: ourKey, id: job.id))
        let active = snapshot([peer, second], job)
        update(active)
        precondition(model.providingBenchmark && !model.idle && agent.commands.isEmpty)
        precondition(!model.canRequest && !LocalModelRunner.available(model))
        precondition(!WholeBenchmark.permitted(active, fingerprint: ourKey))
        precondition(!model.canChangeClusterModel(qwen, .prepare, fingerprint: ourKey))
        precondition(model.canChangeClusterModel(qwen, .disable, fingerprint: ourKey))
        precondition(model.trustedComputers == [peer, second])

        let upgrade = RemoteUpdateRequest(id: String(repeating: "A", count: 32), fingerprint: peerKey, state: "requested")
        var concurrent = active
        concurrent.remoteUpdate = upgrade
        concurrent.remoteUpdatesEnabled = true
        update(concurrent)
        precondition(!model.allowsUpdate(upgrade, owner: ourKey))
        precondition(!model.stopWholeBenchmark(fingerprint: peerKey, id: job.id))
        precondition(model.stopWholeBenchmark(fingerprint: ourKey, id: job.id))
        try checkStop(job.id)

        // Completion and a new request require no UI action. A stale stop must be ignored.
        update(ready)
        precondition(!model.providingBenchmark && model.trustedComputers == [peer, second])
        precondition(!model.stopWholeBenchmark(fingerprint: ourKey, id: job.id))
        var later = session("next", "active", key: newKey, known: true, mib: 4096, workload: .catalog)
        later.wholeJob = true
        later.trusted = true
        update(snapshot([peer, second], later))
        precondition(model.providingBenchmark && agent.commands.isEmpty)
        precondition(!model.stopWholeBenchmark(fingerprint: ourKey, id: job.id))
        var stopping = snapshot([blocked], later, offer: false, limit: 512, devices: [disabled])
        stopping.accessError = "Saving access paused"
        update(stopping)
        precondition(model.stopWholeBenchmark(fingerprint: ourKey, id: later.id))
        try checkStop(later.id)
        update(ready)
        precondition(!model.providingBenchmark && agent.commands.isEmpty)
    }
}
