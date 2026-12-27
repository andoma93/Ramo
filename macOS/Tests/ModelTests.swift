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
                        mib: Int = 256, remaining: Int = 60) -> Session {
        Session(id: id, state: state, fingerprint: key, known: known, mib: mib, seconds: 600,
                remaining: remaining, used: 0, progress: 0, route: "wifi", reason: "", result: "")
    }

    static func screen(_ incoming: Session? = nil, _ outgoing: Session? = nil,
                       enabled: Bool = true, offer: Bool = true, connecting: Bool = false,
                       known: [DeviceInfo] = []) -> Snapshot {
        let link = LinkInfo(id: "wifi", title: "wifi", address: "10.0.0.1", enabled: enabled, port: offer ? 1234 : 0)
        let peer = PeerInfo(id: "a", name: "Ramo Test", links: [link.id], available: true, compatible: true)
        return Snapshot(alias: "Ramo Local", fingerprint: ourKey, persistent: false, browse: false,
                        offer: offer, limit: 128, connecting: connecting, links: [link], peers: [peer],
                        known: known, notice: "", incoming: incoming, outgoing: outgoing)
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
        let outgoing = session("out", "verify")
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

    // The test executable doubles as the local child without touching the network,
    // a credential store, user notifications or the production helper.
    static func fakeProcess() {
        let value = """
        {"alias":"Ramo Test","fingerprint":"\(ourKey)","persistent":false,"browse":false,"offer":false,
        "links":[],"peers":[],"known":[],"limit":1024,"incoming":null,"outgoing":null,"notice":""}
        """.replacingOccurrences(of: "\n", with: "")
        let output = FileHandle.standardOutput
        output.write(Data(value.prefix(40).utf8))
        output.write(Data((value.dropFirst(40) + "\n" + value + "\n").utf8))
        guard let line = readLine(), let json = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
              json.count == 2, json["op"] as? String == "close", json["id"] as? String == "line\nbreak" else { return }
        output.write(Data((value + "\ninvalid\n" + value + "\n").utf8))
    }

    @MainActor static func main() async throws {
        if CommandLine.arguments[0].hasSuffix("ramo-agent") { fakeProcess(); return }
        try modelTests()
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
        print("Passed · macOS controls, consent, safety reset, two-way sessions and local agent bridge")
    }
}
