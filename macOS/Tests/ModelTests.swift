import Foundation

@MainActor
private final class FakeAgent: AgentConnection {
    var commands: [AgentCommand] = []
    var receive: (@MainActor (Snapshot?) -> Void)?
    var stopped = false

    func start(_ receive: @escaping @MainActor (Snapshot?) -> Void) throws { self.receive = receive }
    func send(_ command: AgentCommand) { commands.append(command) }
    func stop() { stopped = true }

    func take(_ op: String) -> AgentCommand {
        precondition(commands.count == 1 && commands[0].op == op)
        return commands.removeFirst()
    }
}

@main
struct ModelTests {
    static let ourKey = String(repeating: "A", count: 64)
    static let peerKey = String(repeating: "B", count: 64)
    static let newKey = String(repeating: "C", count: 64)

    static func session(_ id: String, _ state: String, key: String = peerKey, known: Bool = false,
                        mib: Int = 256, remaining: Int = 60, workload: Workload = .memory,
                        adaptive: Bool = false, peer: String = "a") -> Session {
        Session(id: id, state: state, fingerprint: key, known: known, mib: mib, seconds: 600,
                remaining: remaining, used: 0, progress: 0, route: "wifi", reason: "", result: "",
                workload: workload, adaptive: adaptive, peer: peer)
    }

    static func screen(_ incoming: Session? = nil, _ outgoing: Session? = nil,
                       enabled: Bool = true, offer: Bool = true, connecting: Bool = false,
                       known: [DeviceInfo] = [], providers: [Session] = [], limit: Int = 128) -> Snapshot {
        let link = LinkInfo(id: "wifi", title: "wifi", address: "10.0.0.1", enabled: enabled, port: offer ? 1234 : 0)
        let peer = PeerInfo(id: "a", name: "Ramo Test", links: [link.id], available: true, compatible: true)
        return Snapshot(alias: "Ramo Local", fingerprint: ourKey, persistent: false, browse: false,
                        offer: offer, limit: limit, connecting: connecting, links: [link], peers: [peer],
                        known: known, notice: "", incoming: incoming, outgoings: providers + [outgoing].compactMap { $0 })
    }

    @MainActor static func modelTests() throws {
        var unlocked = true
        var memory = 383
        let agent = FakeAgent()
        let model = DiscoveryModel(agent: agent, canApprove: { unlocked }, availableMiB: { memory })
        model.start(monitorSystem: false)
        let update = agent.receive!
        update(screen(enabled: false, offer: false))
        precondition(model.idle && !model.canRequest && agent.commands.isEmpty)
        model.setLocalRunActive(true)
        precondition(!model.idle && model.localRunActive)
        update(screen(enabled: false, offer: false))
        precondition(!model.idle)
        model.setLocalRunActive(false)
        precondition(model.idle && !model.localRunActive)
        model.setEnabled("wifi", true)
        let optIn = agent.take("configure")
        precondition(optIn.links == ["wifi"] && optIn.browse == false && optIn.offer == false && optIn.limit == 128)
        update(screen(offer: false))
        model.setOffering(true)
        precondition(agent.take("configure").offer == true)
        model.setBrowsing(true)
        precondition(agent.take("configure").browse == true)
        model.setLimit(1025)
        model.request("a", link: "other", mib: 10, seconds: 10)
        model.request("b", link: "", mib: 10, seconds: 10)
        model.request("a", link: "", mib: 0, seconds: 10)
        model.request("a", link: "", mib: 1, seconds: 601)
        model.manual("10.0.0.2", port: 0, on: "wifi", mib: 1, seconds: 1)
        model.manual("10.0.0.2", port: 1, on: "other", mib: 1, seconds: 1)
        for ip in ["localhost", "127.0.0.1", "8.8.8.8", "::1", "fe80::a%other",
                   "fd00::1%wifi", "10.1.1.1\0bad", "", "fe80::1%wifi%wifi"] {
            model.manual(ip, port: 1234, on: "wifi", mib: 1, seconds: 1)
        }
        precondition(agent.commands.isEmpty)
        for ip in ["10.2.3.4", "10.1.1.2", "172.20.255.1", "169.254.4.3", "fe80::1%wifi", "fd00::1"] {
            model.manual(ip, port: 65535, on: "wifi", mib: 1, seconds: 1)
            precondition(agent.take("manual").address == ip)
        }
        model.request("a", link: "", mib: 1024, seconds: 600)
        let request = agent.take("request")
        precondition(request.mib == 1024 && request.link == "" && request.peer == "a")
        update(screen(offer: false, connecting: true))
        precondition(!model.canRequest && !model.idle)

        let incoming = session("in", "pending")
        let outgoing = session("out", "verify", mib: 1024)
        update(screen(incoming, outgoing))
        model.reviewPending()
        precondition(model.review == 1 && agent.commands.isEmpty)
        model.decline("stale")
        model.confirm(outgoing, compared: false)
        model.allow(incoming, mib: 100, seconds: 30, compared: false)
        unlocked = false
        model.confirm(outgoing, compared: true)
        model.allow(incoming, mib: 100, seconds: 30, compared: true)
        unlocked = true
        model.allow(incoming, mib: 128, seconds: 30, compared: true)
        precondition(agent.commands.isEmpty && model.notice.contains("256 MiB"))
        memory = 384
        model.allow(incoming, mib: 129, seconds: 30, compared: true)
        model.allow(incoming, mib: 128, seconds: 601, compared: true)
        precondition(agent.commands.isEmpty)
        model.allow(incoming, mib: 128, seconds: 30, compared: true)
        let grant = agent.take("allow")
        precondition(grant.id == "in" && grant.mib == 128 && grant.seconds == 30)
        model.confirm(outgoing, compared: true)
        precondition(agent.take("confirm").id == "out")

        let reduced = session("out", "offer", mib: 32)
        update(screen(session("in", "waiting"), reduced))
        model.decline("in")
        model.confirm(outgoing, compared: true)
        unlocked = false
        model.accept(reduced)
        precondition(agent.commands.isEmpty)
        unlocked = true
        model.accept(reduced)
        precondition(agent.take("accept").id == "out")
        let changed = session("out", "offer", key: newKey, mib: 32)
        update(screen(nil, changed))
        model.accept(changed)
        precondition(agent.commands.isEmpty)

        let expired = session("in", "pending", remaining: 0)
        update(screen(expired))
        model.decline("in")
        model.allow(incoming, mib: 1, seconds: 1, compared: true)
        precondition(model.pending == nil && agent.commands.isEmpty)
        let known = session("next", "pending", known: true)
        update(screen(known))
        precondition(agent.commands.isEmpty)
        model.allow(known, mib: 32, seconds: 10, compared: false)
        precondition(agent.take("allow").id == "next")
        model.decline("next")
        precondition(agent.take("close").id == "next")
        update(screen(known, known: [DeviceInfo(fingerprint: peerKey, blocked: true)]))
        model.allow(known, mib: 32, seconds: 10, compared: true)
        precondition(agent.commands.isEmpty)
        model.forget(peerKey)
        precondition(agent.take("forget").fingerprint == peerKey)

        let lending = session("lending", "active")
        let borrowing = session("borrowing", "active")
        model.request("a", link: "", mib: 256, seconds: 600)
        _ = agent.take("request")
        let verify = session("borrowing", "verify")
        update(screen(lending, verify))
        model.confirm(verify, compared: true)
        _ = agent.take("confirm")
        update(screen(lending, borrowing))
        model.test(lending)
        model.test(borrowing)
        precondition(agent.take("test").id == "borrowing")
        model.close(lending)
        precondition(agent.take("close").id == "lending")
        update(screen(nil, borrowing, offer: false))
        precondition(!model.idle)
        model.block(peerKey)
        precondition(agent.take("block").fingerprint == peerKey)
        model.setPressure(true)
        _ = agent.take("reset")
        update(screen(known))
        model.allow(known, mib: 1, seconds: 1, compared: true)
        precondition(agent.commands.isEmpty && !model.ready && model.pending == nil)
        update(screen(enabled: false, offer: false))
        precondition(!model.ready)
        model.setPressure(false)
        precondition(model.ready && !model.offering && model.enabled.isEmpty && agent.commands.isEmpty)
        model.reset()
        _ = agent.take("reset")
        update(screen(known))
        precondition(model.pending == nil)
        update(nil)
        precondition(agent.stopped && !model.ready && !model.notice.isEmpty)
    }

    @MainActor static func workloadTests() throws {
        let agent = FakeAgent()
        var unlocked = true
        let model = DiscoveryModel(agent: agent, canApprove: { unlocked }, availableMiB: { 1024 })
        model.start(monitorSystem: false)
        let update = agent.receive!
        update(screen())
        let dynamic = ComputeConsent(cpu: true, model: true, adaptive: true)
        let fixed = ComputeConsent(cpu: true, model: true)
        let compute = session("job", "pending", known: true, workload: .moe, adaptive: true)
        let storage = session("job", "pending", known: true, workload: .blocks)
        precondition(compute.workload.notificationTitle.contains("CPU"))
        precondition(compute.notificationBody.contains("adaptive") && storage.notificationBody.contains("application data"))
        precondition(!storage.notificationBody.contains(storage.fingerprint))
        for incomplete in [ComputeConsent(), ComputeConsent(cpu: true), ComputeConsent(model: true), ComputeConsent(adaptive: true)] {
            model.request("a", link: "", mib: 16, seconds: 600, workload: .moe, permissions: incomplete)
            model.manual("10.2.3.4", port: 12, on: "wifi", mib: 16, seconds: 1, workload: .moe, permissions: incomplete)
        }
        model.request("a", link: "", mib: 15, seconds: 600, workload: .moe, permissions: fixed)
        model.request("a", link: "", mib: 16, seconds: 600, workload: .memory, permissions: fixed)
        model.request("a", link: "", mib: 16, seconds: 600, workload: .blocks)
        precondition(agent.commands.isEmpty)
        update(screen(compute))
        model.allow(compute, mib: 16, seconds: 10, compared: false)
        model.allow(compute, mib: 16, seconds: 10, compared: false, permissions: fixed)
        model.allow(compute, mib: 15, seconds: 10, compared: false, permissions: dynamic)
        model.allow(storage, mib: 16, seconds: 10, compared: false)
        precondition(agent.commands.isEmpty)
        model.allow(compute, mib: 16, seconds: 10, compared: false, permissions: dynamic)
        let grant = agent.take("allow")
        precondition(grant.workload == .moe && grant.cpu == true && grant.model == true && grant.adaptive == true)
        update(screen(storage))
        model.allow(storage, mib: 1, seconds: 10, compared: false, permissions: fixed)
        precondition(agent.commands.isEmpty)
        model.allow(storage, mib: 1, seconds: 10, compared: false)
        let blocks = agent.take("allow")
        precondition(blocks.workload == .blocks && blocks.cpu == false && blocks.model == false && blocks.adaptive == false)
        model.request("a", link: "", mib: 64, seconds: 600, workload: .moe, permissions: fixed)
        _ = agent.take("request")
        let stronger = session("stale", "verify", mib: 64, workload: .moe, adaptive: true)
        update(screen(nil, stronger))
        model.confirm(stronger, compared: true)
        precondition(!model.canConfirm(stronger) && agent.commands.isEmpty)
        update(screen())

        model.manual("10.2.3.4", port: 1234, on: "wifi", mib: 64, seconds: 600, workload: .moe, permissions: dynamic)
        let manual = agent.take("manual")
        precondition(manual.workload == .moe && manual.cpu == true && manual.model == true && manual.adaptive == true)
        let verify = session("run", "verify", mib: 64, workload: .moe, adaptive: true)
        update(screen(nil, verify))
        model.confirm(verify, compared: true)
        let approved = agent.take("confirm")
        precondition(approved.workload == .moe && approved.adaptive == true && approved.model == true && approved.cpu == true)
        let offer = session("run", "offer", mib: 16, workload: .moe, adaptive: true)
        update(screen(nil, offer))
        model.accept(offer)
        let accepted = agent.take("accept")
        precondition(accepted.workload == .moe && accepted.adaptive == true && accepted.model == true && accepted.cpu == true)
        let job = session("run", "active", mib: 16, workload: .moe, adaptive: true)
        update(screen(nil, job))
        model.test(job, repetitions: 0)
        model.test(job, repetitions: 21)
        model.test(session("run", "active", mib: 16))
        precondition(agent.commands.isEmpty)
        model.test(job)
        precondition(agent.take("test").repetitions == 3)
        model.test(job, repetitions: 20)
        precondition(agent.take("test").repetitions == 20)
        unlocked = false
        model.schedule(job, goal: .speed)
        unlocked = true
        model.schedule(offer, goal: .throughput)
        model.schedule(session("run", "active", mib: 16, workload: .moe), goal: .capacity)
        model.schedule(session("run", "active", key: newKey, mib: 16, workload: .moe, adaptive: true), goal: .speed)
        precondition(agent.commands.isEmpty)
        for goal in ScheduleGoal.allCases {
            model.schedule(job, goal: goal)
            let command = agent.take("schedule")
            let json = try JSONSerialization.jsonObject(with: JSONEncoder().encode(command)) as! [String: Any]
            precondition(json.count == 7 && json["id"] as? String == job.id && json["goal"] as? String == goal.rawValue)
            precondition(json["workload"] as? String == "moe" && json["cpu"] as? Bool == true &&
                         json["model"] as? Bool == true && json["adaptive"] as? Bool == true)
        }
        let busy = session("run", "testing", mib: 16, workload: .moe, adaptive: true)
        update(screen(nil, busy))
        model.schedule(job, goal: .speed)
        model.schedule(busy, goal: .speed)
        precondition(agent.commands.isEmpty)
        let check = try JSONSerialization.jsonObject(with: JSONEncoder().encode(accepted)) as! [String: Any]
        precondition(check["workload"] as? String == "moe" && check["gpu"] == nil)
        let changed = session("run", "active", mib: 16, workload: .memory)
        update(screen(nil, changed))
        model.test(changed)
        model.schedule(changed, goal: .capacity)
        precondition(agent.commands.isEmpty)
        model.stop()
    }

    @MainActor static func expertTests() throws {
        let files = FileManager.default
        let folder = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try files.createDirectory(at: folder.appendingPathComponent("bin"), withIntermediateDirectories: true)
        defer { try? files.removeItem(at: folder) }
        let python = folder.appendingPathComponent("bin/python")
        try files.createSymbolicLink(at: python, withDestinationURL: URL(fileURLWithPath: CommandLine.arguments[0]))
        let config = folder.appendingPathComponent("pyvenv.cfg")

        var unlocked = true
        var memory = 1024
        let agent = FakeAgent()
        let model = DiscoveryModel(agent: agent, canApprove: { unlocked }, availableMiB: { memory })
        model.start(monitorSystem: false)
        defer { model.stop() }
        let update = agent.receive!
        let request = session("bank", "pending", mib: 512, workload: .qwen)
        let approved = ComputeConsent(cpu: true, model: true, gpu: true)
        func grant(_ target: Session, compared: Bool = true) {
            model.allow(target, mib: 384, seconds: 120, compared: compared, permissions: approved, environment: folder)
        }
        precondition(request.workload.notificationTitle.contains("Metal") && request.notificationBody.contains("Qwen3"))
        precondition(!approved.allows(.moe, adaptive: false) && !approved.allows(.qwen, adaptive: true))
        update(screen(request, limit: 512))
        model.request("a", link: "", mib: 512, seconds: 600, workload: .qwen, permissions: approved)
        model.manual("10.2.3.4", port: 12, on: "wifi", mib: 512, seconds: 600, workload: .qwen, permissions: approved)
        grant(request) // No pyvenv.cfg.
        try Data().write(to: config)
        precondition(LocalModelRunner.interpreter(in: folder) == python)
        grant(request, compared: false)
        model.allow(request, mib: 384, seconds: 120, compared: true, permissions: approved)
        model.allow(request, mib: 383, seconds: 120, compared: true, permissions: approved, environment: folder)
        model.setLocalRunActive(true)
        grant(request)
        model.setLocalRunActive(false)
        unlocked = false
        grant(request)
        unlocked = true
        update(screen(request, limit: 383))
        grant(request)
        let known = session("bank", "pending", known: true, mib: 512, workload: .qwen)
        update(screen(known, limit: 512))
        grant(request) // Changed review.
        for invalid in [ComputeConsent(cpu: true, model: true), ComputeConsent(cpu: true, gpu: true),
                        ComputeConsent(model: true, gpu: true),
                        ComputeConsent(cpu: true, model: true, adaptive: true, gpu: true)] {
            model.allow(known, mib: 384, seconds: 120, compared: false, permissions: invalid, environment: folder)
        }
        try files.removeItem(at: python)
        grant(known)
        try files.createSymbolicLink(at: python, withDestinationURL: URL(fileURLWithPath: CommandLine.arguments[0]))
        memory = 639
        grant(known)
        precondition(agent.commands.isEmpty && model.notice.contains("256 MiB"))
        memory = 640
        grant(known, compared: false)
        let command = agent.take("allow")
        let json = try JSONSerialization.jsonObject(with: JSONEncoder().encode(command)) as! [String: Any]
        precondition(json["id"] as? String == "bank" && json["workload"] as? String == "qwen" &&
                     json["mib"] as? Int == 384 && json["seconds"] as? Int == 120 &&
                     json["cpu"] as? Bool == true && json["gpu"] as? Bool == true &&
                     json["model"] as? Bool == true && json["adaptive"] as? Bool == false &&
                     json["environment"] as? String == folder.path)
        let active = session("bank", "active", mib: 384, workload: .qwen)
        update(screen(active, limit: 512))
        grant(known)
        model.test(active)
        model.schedule(active, goal: .speed)
        model.close(active)
        let close = agent.take("close")
        precondition(close.id == active.id && close.environment == nil && close.gpu == nil)
        let memoryRequest = session("memory", "pending")
        update(screen(memoryRequest))
        model.allow(memoryRequest, mib: 64, seconds: 60, compared: true, environment: folder)
        model.allow(memoryRequest, mib: 64, seconds: 60, compared: true)
        let memoryGrant = agent.take("allow")
        precondition(memoryGrant.environment == nil && memoryGrant.gpu == nil)
        update(screen(known, limit: 512))
        model.reset()
        grant(known)
        precondition(agent.take("reset").environment == nil)
    }

    @MainActor static func providersTest() {
        let agent = FakeAgent()
        let model = DiscoveryModel(agent: agent, canApprove: { true })
        model.start(monitorSystem: false)
        let update = agent.receive!
        let incoming = session("share", "active")
        var providers: [Session] = []
        update(screen(incoming))
        for index in 1...8 {
            let id = String(index)
            let key = String(repeating: id, count: 64)
            model.manual("10.2.3.4", port: UInt16(1234 + index), on: "wifi", mib: 64, seconds: 600)
            _ = agent.take("manual")
            let verify = session(id, "verify", key: key, mib: 64, peer: id)
            update(screen(incoming, verify, providers: providers))
            precondition(model.borrowedMiB == providers.count * 64)
            model.confirm(verify, compared: true)
            precondition(agent.take("confirm").id == id)
            providers.append(session(id, "active", key: key, mib: 64, peer: id))
            update(screen(incoming, providers: providers))
        }
        precondition(model.borrowedMiB == 512 && !model.canRequest && !model.idle)
        model.request("a", link: "", mib: 1, seconds: 60)
        model.manual("10.2.3.4", port: 1234, on: "wifi", mib: 1, seconds: 60)
        precondition(agent.commands.isEmpty)
        let ended = providers.remove(at: 3)
        model.close(ended)
        precondition(agent.take("close").id == ended.id)
        update(screen(incoming, providers: providers))
        precondition(model.borrowedMiB == 448 && model.canRequest)
        model.test(ended)
        model.close(ended)
        model.test(providers[5])
        precondition(agent.take("test").id == providers[5].id)
        update(screen(offer: false, providers: [providers.last!]))
        precondition(!model.idle)
        update(screen(offer: false))
        precondition(model.idle && model.borrowedMiB == 0)
        model.stop()
    }

    static func hardwareTests() throws {
        let raw = """
        {"alias":"Ramo Test","fingerprint":"\(ourKey)","persistent":false,"browse":false,"offer":false,
         "links":[],"peers":[],"known":[],"limit":1024,"incoming":null,"notice":"",
         "hardware":{"os":"darwin","arch":"arm64","cpu":"","threads":8,"totalMiB":16384,"availableMiB":2048,"gpu":""},
         "outgoings":[{"id":"job","state":"active","fingerprint":"\(peerKey)","known":true,
         "mib":16,"seconds":100,"remaining":70,"used":0,"progress":100,"route":"first","reason":"",
         "result":"Completed","workload":"moe","adaptive":false,"peer":"provider",
         "hardware":{"os":"linux","arch":"amd64","threads":4,"totalMiB":8192},
         "metrics":[{"link":"first","rttMs":2.25,"p95Ms":3.5,"mibPerSec":94.5,"samples":9,"selected":true},
                    {"link":"second","rttMs":7,"p95Ms":10,"mibPerSec":7,"samples":9,"selected":false}]}]}
        """
        let snapshot = try JSONDecoder().decode(Snapshot.self, from: Data(raw.utf8))
        precondition(snapshot.hardware?.system == "macOS" && snapshot.hardware?.threads == 8)
        precondition(Hardware.memory(snapshot.hardware?.totalMiB) == "16 GiB")
        let provider = snapshot.outgoings[0]
        precondition(provider.hardware?.system == "Linux" && provider.hardware?.cpu == nil && provider.hardware?.gpu == nil)
        precondition(Hardware.memory(provider.hardware?.availableMiB) == "Unknown" && Hardware.memory(0) == "Unknown")
        precondition(provider.metrics?.count == 2 && provider.metrics?.first?.p95Ms == 3.5)
        precondition(provider.metrics?.first?.selected == true && provider.metrics?.last?.selected == false)
        var updated = provider
        updated.hardware = nil
        updated.metrics = nil
        precondition(updated.matches(provider))
    }

    // The test executable doubles as the local child without touching the network,
    // a credential store, user notifications or the production helper.
    static func fakeProcess() {
        let value = """
        {"alias":"Ramo Test","fingerprint":"\(ourKey)","persistent":false,"browse":false,"offer":false,
        "links":[],"peers":[],"known":[],"limit":1024,"incoming":null,"outgoing":null,"outgoings":[],"notice":""}
        """.replacingOccurrences(of: "\n", with: "")
        let output = FileHandle.standardOutput
        output.write(Data(value.prefix(40).utf8))
        output.write(Data((value.dropFirst(40) + "\n" + value + "\n").utf8))
        guard let line = readLine(), let json = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
              json.count == 2, json["op"] as? String == "close", json["id"] as? String == "line\nbreak" else { return }
        output.write(Data((value + "\ninvalid\n" + value + "\n").utf8))
    }

    @MainActor static func localModelTests() {
        let reply = #"{"text":"Answer","count":2,"ttft_ms":42,"decode_tps":11.25,"elapsed_ms":132,"peak_bytes":null}"#
        let frame = Data((reply + "\n").utf8)
        let result = LocalGeneration.parse(frame, limit: 2)
        precondition(result?.text == "Answer" && result?.count == 2 && result?.decodeTPS == 11.25)
        precondition(result?.peakBytes == nil && result?.ttftMS == 42)
        precondition(LocalGeneration.parse(frame, limit: 1) == nil)
        precondition(LocalGeneration.parse(Data(reply.utf8), limit: 2) == nil)
        precondition(LocalGeneration.parse(frame + frame, limit: 2) == nil)
        let invalid = reply.replacingOccurrences(of: "11.25", with: "-1")
        precondition(LocalGeneration.parse(Data((invalid + "\n").utf8), limit: 2) == nil)
        precondition(LocalGeneration.parse(Data(repeating: 10, count: 1_048_577), limit: 2) == nil)
        let runner = LocalModelRunner()
        runner.cancel()
        precondition(!runner.running && runner.result == nil && runner.error == nil)
    }

    @MainActor static func main() async throws {
        if CommandLine.arguments[0].hasSuffix("ramo-agent") { fakeProcess(); return }
        try modelTests()
        try workloadTests()
        try expertTests()
        try hardwareTests()
        localModelTests()
        providersTest()
        let bridge = AgentBridge()
        var received = 0
        var failed = false
        try bridge.start { value in
            guard let value else { failed = true; return }
            precondition(value.alias == "Ramo Test" && value.idle)
            received += 1
            if received == 2 { bridge.send(AgentCommand(op: "close", id: "line\nbreak")) }
        }
        for _ in 0..<150 where !failed { try await Task.sleep(nanoseconds: 20_000_000) }
        bridge.stop()
        guard received == 3 && failed else {
            print("Bridge expected three complete snapshots before disconnect. Received \(received), disconnected \(failed).")
            exit(1)
        }
        print("Passed · macOS controls, eight providers, consent, SDK storage, hardware, routes, CPU benchmark, scheduler, local model replies, Qwen approvals, safety reset and local agent bridge")
    }
}
