import Foundation
import Darwin

@MainActor
final class FakeAgent: AgentConnection {
    var commands: [AgentCommand] = []
    var receive: (@MainActor (Snapshot?) -> Void)?
    var stopped = false
    private var configID: Int?

    func start(_ receive: @escaping @MainActor (Snapshot?) -> Void) throws {
        self.receive = { [weak self] value in
            var next = value
            if next?.configID == nil { next?.configID = self?.configID }
            receive(next)
        }
    }
    func send(_ command: AgentCommand) {
        if let id = command.configID { configID = id }
        commands.append(command)
    }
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
    static let sampleBudget = MemoryBudget(availableMiB: 3072, totalMiB: 4096, lowMiB: 1024,
                                          recommendedMiB: 1792, maximumMiB: 2560, reserveMiB: 512)

    static func session(_ id: String, _ state: String, key: String = peerKey, known: Bool = false,
                        mib: Int = 256, remaining: Int = 60, workload: Workload = .memory,
                        adaptive: Bool = false, peer: String = "a", used: Int = 0, progress: Int = 0) -> Session {
        Session(id: id, state: state, fingerprint: key, known: known, mib: mib, seconds: 600,
                remaining: remaining, used: used, progress: progress, route: "wifi", reason: "", result: "",
                workload: workload, adaptive: adaptive, peer: peer)
    }

    static func screen(_ incoming: Session? = nil, _ outgoing: Session? = nil,
                       enabled: Bool = true, offer: Bool = true, connecting: Bool = false,
                       known: [DeviceInfo] = [], providers: [Session] = [], limit: Int = 128,
                       persistent: Bool = false, budget: MemoryBudget? = sampleBudget,
                       browse: Bool = false, extra: [LinkInfo] = [], configID: Int? = nil,
                       discovered: [PeerInfo]? = nil, notice: String = "") -> Snapshot {
        let link = LinkInfo(id: "wifi", title: "wifi", address: "10.0.0.1", enabled: enabled, port: offer ? 1234 : 0)
        let peer = PeerInfo(id: "a", name: "Ramo Test", links: [link.id], available: true, compatible: true)
        return Snapshot(alias: "Ramo Local", fingerprint: ourKey, persistent: persistent, browse: browse,
                        offer: offer, limit: limit, connecting: connecting, links: [link] + extra, peers: discovered ?? [peer],
                        known: known, notice: notice, incoming: incoming, outgoings: providers + [outgoing].compactMap { $0 },
                        budget: budget, configID: configID)
    }

    @MainActor static func clusterControlTests() throws {
        let agent = FakeAgent()
        var foreground = true
        let model = DiscoveryModel(agent: agent, canApprove: { foreground }, canApproveFromSheet: { foreground },
                                   canApproveSettings: { foreground })
        model.start(monitorSystem: false)
        defer { model.stop() }
        let update = agent.receive!
        let json = """
        {"nodeName":"Studio","risk":"medium-high","managed":true,"capacityMiB":2176,"activeID":"work",
         "groups":[{"id":"work","name":"Work","members":["\(peerKey)"]},
                   {"id":"home","name":"Home","members":["\(newKey)"]}],
         "nodes":[{"fingerprint":"\(peerKey)","peer":"a","online":true,"name":"Desk","os":"macOS","gpu":true,"capacityMiB":2400},
                  {"fingerprint":"\(newKey)","peer":"b","online":true,"name":"Lab","os":"Linux","gpu":true,"capacityMiB":2120}]}
        """
        let data = try JSONDecoder().decode(ClusterState.self, from: Data(json.utf8))
        let work = data.groups[0], home = data.groups[1]
        let access = DeviceAccess(workload: .memory, adaptive: false, mib: 0, seconds: 0, link: "", trusted: true)
        let trusted = DeviceInfo(fingerprint: peerKey, blocked: false, access: access)
        let lab = DeviceInfo(fingerprint: newKey, blocked: false, access: access)
        let a = screen().peers[0]
        let b = PeerInfo(id: "b", name: "Ramo Other", links: ["wifi"], available: true, compatible: true,
                         appVersion: "0.38.0", os: "Linux")
        let item = ClusterModel(id: "deepseek-v2-lite-chat-bf16", bytes: 42, enabled: true, state: "ready", done: 42)
        var state = screen(known: [trusted, lab], persistent: true, browse: true, discovered: [a, b])
        state.cluster = data
        state.clusterModels = [item]
        update(state)
        precondition(model.activeCluster == work && model.clusterNodes.count == 2 && model.node(peerKey)?.title == "Desk")
        precondition(model.cluster?.capacityMiB == 2176 && model.cluster?.risk == ClusterRisk.mediumHigh.rawValue)
        precondition(model.candidates(for: item.id).map(\.id) == ["a"] && DevicesSheet.questionModel(model) == item)
        precondition(!model.generateCluster(item, peer: "b", prompt: "Hello"))
        precondition(model.generateCluster(item, peer: "", prompt: "Hello"))
        let automatic = agent.take("generateCluster")
        precondition(automatic.peer == nil && automatic.clusterID == "work" && automatic.fingerprint == ourKey)
        let encoded = try JSONSerialization.jsonObject(with: JSONEncoder().encode(automatic)) as? [String: Any]
        precondition(encoded?["peer"] == nil && encoded?["clusterID"] as? String == "work")
        model.testCluster(work)
        let borrow = agent.take("borrowCluster")
        precondition(borrow.clusterID == "work" && borrow.mib == 1 && borrow.fingerprint == ourKey)
        model.testCluster(home)
        let leaseJSON = """
        {"id":"lease","state":"active","fingerprint":"\(peerKey)","known":true,"mib":1,"seconds":600,"remaining":0,
         "used":0,"progress":0,"route":"wifi","reason":"","result":"","workload":"","adaptive":false,"peer":"a",
         "clusterBorrow":true,"trusted":true,"requestedUnlimited":true,"unlimited":true,"caller":"desktop","reconnect":true}
        """
        let lease = try JSONDecoder().decode(Session.self, from: Data(leaseJSON.utf8))
        func leaseScreen(_ session: Session, known: [DeviceInfo] = [trusted, lab]) -> Snapshot {
            var active = screen(nil, session, known: known, persistent: true, browse: true, discovered: [a, b])
            active.cluster = data
            return active
        }
        update(leaseScreen(lease))
        precondition(model.reviewedProvider(lease))
        model.test(lease)
        let checkMemory = agent.take("test")
        precondition(checkMemory.id == lease.id && checkMemory.repetitions == nil)
        foreground = false
        model.test(lease)
        foreground = true
        var unmarked = lease
        unmarked.clusterBorrow = nil
        update(leaseScreen(unmarked))
        model.test(lease)
        model.test(unmarked)
        precondition(!model.reviewedProvider(unmarked))
        var untrusted = lease
        untrusted.trusted = false
        update(leaseScreen(untrusted))
        model.test(untrusted)
        update(leaseScreen(lease, known: [lab]))
        model.test(lease)
        var outside = leaseScreen(lease)
        outside.cluster = ClusterState(nodeName: data.nodeName, risk: data.risk, capacityMiB: data.capacityMiB,
                                       activeID: home.id, groups: data.groups, nodes: data.nodes, managed: true)
        update(outside)
        model.test(lease)
        let compute = try JSONDecoder().decode(Session.self, from: Data(leaseJSON
            .replacingOccurrences(of: "\"workload\":\"\"", with: "\"workload\":\"moe\"").utf8))
        update(leaseScreen(compute))
        model.test(compute)
        precondition(!model.reviewedProvider(compute) && agent.commands.isEmpty)
        update(state)
        precondition(model.selectCluster(home) && agent.take("selectCluster").clusterID == "home")
        precondition(model.selectCluster(nil) && agent.take("selectCluster").clusterID == "")
        precondition(!model.selectCluster(work))
        precondition(!model.setNodeName("Desk", fingerprint: peerKey))
        for bad in ["", "  ", "Lab\nDesk", "a\u{202e}b", "Desk\u{fffd}", String(repeating: "x", count: 33)] {
            precondition(!model.setNodeName(bad, fingerprint: ourKey))
        }
        precondition(model.setNodeName("  Studio 2  ", fingerprint: ourKey))
        let rename = agent.take("setNodeName")
        precondition(rename.nodeName == "Studio 2" && rename.fingerprint == ourKey)
        precondition(model.setRisk(.high) && agent.take("setRisk").risk == "high")
        precondition(!model.setRisk(.mediumHigh))
        model.setLimit(64)
        model.setOffering(false)
        precondition(!model.saveCluster(nil, name: "home", members: [peerKey], fingerprint: ourKey))
        precondition(!model.saveCluster(nil, name: "Team", members: [ourKey], fingerprint: ourKey))
        precondition(!model.saveCluster(nil, name: "Team", members: [], fingerprint: ourKey))
        precondition(model.saveCluster(nil, name: "Team", members: [newKey, peerKey], fingerprint: ourKey))
        let created = agent.take("saveCluster")
        precondition(created.clusterID == "" && created.clusterName == "Team" && created.members == [peerKey, newKey])
        precondition(model.saveCluster(home, name: "Home", members: [peerKey], fingerprint: ourKey))
        precondition(agent.take("saveCluster").clusterID == home.id)
        precondition(model.deleteCluster(home, fingerprint: ourKey) && agent.take("deleteCluster").clusterID == home.id)
        foreground = false
        precondition(!model.setRisk(.low) && !model.selectCluster(home) && !model.deleteCluster(work, fingerprint: ourKey))
        precondition(!model.setNodeName("Kitchen", fingerprint: ourKey))
        precondition(!model.saveCluster(nil, name: "Team", members: [peerKey], fingerprint: ourKey))
        model.testCluster(work)
        precondition(agent.commands.isEmpty)
        foreground = true
        // A live nonmember cannot silently replace a missing or revoked member.
        var stale = screen(known: [lab], persistent: true, browse: true, discovered: [a, b])
        stale.cluster = data
        stale.clusterModels = [item]
        update(stale)
        precondition(model.node(peerKey) == nil && model.candidates(for: item.id).isEmpty)
        precondition(DevicesSheet.questionModel(model) == item && !model.canTestCluster)
        precondition(!model.generateCluster(item, peer: "a", prompt: "Hello"))
        precondition(!model.generateCluster(item, peer: "b", prompt: "Hello"))
        precondition(model.generateCluster(item, peer: "", prompt: "Hello"))
        let fallback = agent.take("generateCluster")
        precondition(fallback.peer == nil && fallback.clusterID == work.id && fallback.catalogID == item.id)
        precondition(!model.saveCluster(work, name: "Work", members: [peerKey], fingerprint: ourKey))
        // Without local files the same stale group still cannot use the nonmember.
        let missing = ClusterModel(id: item.id, bytes: 42, enabled: true, state: "idle", done: 0)
        stale.clusterModels = [missing]
        update(stale)
        precondition(DevicesSheet.questionModel(model) == nil && !model.canTestCluster)
        precondition(!model.generateCluster(missing, peer: "", prompt: "Hello"))
        precondition(!model.generateCluster(item, peer: "", prompt: "Stale files"))
        stale.generation = ClusterGeneration(model: item.id, status: "Complete", text: "Last answer", running: false, tokens: 2)
        update(stale)
        precondition(HomeAction(model) == .answer(item.displayName))
        precondition(!model.generateCluster(missing, peer: "", prompt: "New question"))
        precondition(agent.commands.isEmpty)

        let empty = ClusterState(nodeName: "Studio", risk: "medium-high", capacityMiB: 0,
                                 activeID: "", groups: [], nodes: [], managed: true)
        var alone = screen(persistent: true, browse: true, discovered: [])
        alone.cluster = empty
        var onDisk = missing
        onDisk.filesPresent = true
        alone.clusterModels = [onDisk]
        update(alone)
        precondition(model.clusterNodes.isEmpty && HomeAction(model) == .ask(onDisk.displayName))
        precondition(!model.canTestCluster && !model.generateCluster(onDisk, peer: "a", prompt: "Hello"))
        foreground = false
        precondition(!model.generateCluster(onDisk, peer: "", prompt: "Hello"))
        foreground = true
        precondition(model.generateCluster(onDisk, peer: "", prompt: "Hello"))
        let local = agent.take("generateCluster")
        precondition(local.peer == nil && local.clusterID == nil && local.fingerprint == ourKey)
        for invalid in [screen(enabled: false, persistent: true, browse: true), screen(persistent: true),
                        screen(persistent: false, browse: true)] {
            var broken = invalid
            broken.cluster = empty
            broken.clusterModels = [onDisk]
            update(broken)
            precondition(!model.generateCluster(onDisk, peer: "", prompt: "Hello"))
            precondition(DevicesSheet.questionModel(model) == nil)
        }
        alone.retryAccess = true
        update(alone)
        precondition(!model.generateCluster(onDisk, peer: "", prompt: "Hello"))
        alone.retryAccess = nil
        alone.cluster = ClusterState(nodeName: "Studio", risk: "medium-high", capacityMiB: 0,
                                     activeID: "gone", groups: [], nodes: [], managed: true)
        update(alone)
        precondition(!model.generateCluster(onDisk, peer: "", prompt: "Hello"))
        alone.cluster = empty
        let disabled = ClusterModel(id: item.id, bytes: 42, enabled: false, state: "ready", done: 42)
        alone.clusterModels = [disabled]
        update(alone)
        precondition(!model.generateCluster(disabled, peer: "", prompt: "Hello"))
        precondition(DevicesSheet.questionModel(model) == nil)
        for status in ["preparing", "removing", "failed", "unknown"] {
            let unavailable = ClusterModel(id: item.id, bytes: 42, enabled: true, state: status, done: 0, filesPresent: true)
            alone.clusterModels = [unavailable]
            update(alone)
            precondition(!model.generateCluster(unavailable, peer: "", prompt: "Hello"))
        }
        precondition(agent.commands.isEmpty)
        var disconnected = screen(enabled: false, offer: false, persistent: true)
        // Safety can skip restore at launch. Selecting a network also asks
        // the agent to activate its saved risk policy.
        disconnected.cluster = ClusterState(nodeName: "Studio", risk: "medium-high", capacityMiB: 0,
                                            activeID: "", groups: [], nodes: [], managed: false)
        update(disconnected)
        model.setEnabled("wifi", true)
        let resumed = agent.take("configure")
        precondition(resumed.offer == true && resumed.browse == true && resumed.links == ["wifi"])
        precondition(resumed.saveSettings == true && resumed.risk == "medium-high")
        update(disconnected)
        // Establishing a pairing or receiving a grant cannot silently confer trust.
        func pairingScreen(_ session: Session? = nil, saved: Bool = false) -> Snapshot {
            let known = saved ? [DeviceInfo(fingerprint: peerKey, blocked: false)] : []
            var screen = screen(nil, session, known: known, persistent: true, browse: true)
            screen.cluster = ClusterState(nodeName: "Studio", risk: "medium-high", capacityMiB: 2176,
                                          activeID: "", groups: [], nodes: [], managed: true)
            return screen
        }
        update(pairingScreen())
        precondition(HomeAction(model) == .pair && model.canPair)
        model.pair(a)
        let pair = agent.take("request")
        precondition(pair.mib == 1 && pair.seconds == 60 && pair.peer == a.id && pair.id != nil)
        func check(_ state: String) -> Session {
            Session(id: "pair", state: state, fingerprint: peerKey, known: state == "active", mib: 1, seconds: 60,
                    remaining: 60, used: 0, progress: 0, route: "wifi", reason: "", result: "", workload: .memory,
                    adaptive: false, peer: "a", requestID: pair.id)
        }
        let verify = check("verify"), granted = check("active")
        update(pairingScreen(verify))
        model.confirm(verify, compared: false)
        precondition(model.pairing(verify) && !model.canPair && !model.finishPairing(verify) && agent.commands.isEmpty)
        model.confirm(verify, compared: true)
        precondition(agent.take("confirm").id == verify.id)
        update(pairingScreen(granted))
        precondition(!model.finishPairing(granted))
        update(pairingScreen(granted, saved: true))
        foreground = false
        precondition(!model.finishPairing(granted) && agent.commands.isEmpty)
        foreground = true
        precondition(model.finishPairing(granted))
        precondition(agent.commands.map(\.op) == ["trust", "close"] && agent.commands.first?.fingerprint == peerKey)
    }

    @MainActor static func discoveryTests() throws {
        let agent = FakeAgent()
        let model = DiscoveryModel(agent: agent)
        model.start(monitorSystem: false)
        defer { model.stop() }
        let json = """
        [
          {"id":"a","name":"Ramo Test","links":["wifi"],"available":true,"compatible":true,
           "appVersion":"1.0.2","os":"macOS","osVersion":"15.3","protocolVersion":"3"},
          {"id":"b","name":"Older","links":["wifi"],"available":true,"compatible":true,"protocolVersion":"3"},
          {"id":"c","name":"Unknown","links":["wifi"],"available":true,"compatible":true},
          {"id":"a","name":"Newer","links":["wifi"],"available":true,"compatible":false,
           "os":"Linux","protocolVersion":"4"},
          {"id":"e","name":"Offline","links":[],"available":false,"compatible":true}
        ]
        """
        let rows = try JSONDecoder().decode([PeerInfo].self, from: Data(json.utf8))
        precondition(rows[0].softwareSummary == "Ramo 1.0.2 · macOS 15.3" &&
                     rows[0].protocolStatus == "Protocol v3 · Compatible")
        precondition(rows[1].softwareSummary == "App version unknown · OS unknown" &&
                     rows[1].protocolStatus == rows[0].protocolStatus)
        precondition(rows[2].protocolVersion == nil && rows[2].protocolStatus.contains("unknown"))
        precondition(rows[3].softwareSummary == "App version unknown · Linux" &&
                     rows[3].protocolStatus == "Protocol v4 · Incompatible")
        agent.receive?(screen(browse: true, discovered: Array(rows.prefix(3))))
        precondition(model.peers.allSatisfy { model.canRequest($0) })
        // A request sheet may still hold the previous entry when a route changes.
        agent.receive?(screen(browse: true, discovered: Array(rows.suffix(2))))
        precondition(!model.canRequest(rows[3]) && !model.canRequest(rows[4]))
        model.request(rows[0].id, link: "wifi", mib: 10, seconds: 10)
        precondition(agent.commands.isEmpty)
    }

    @MainActor static func settingsTests() {
        let agent = FakeAgent()
        let model = DiscoveryModel(agent: agent)
        model.start(makeEvents: { nil }, canRestore: { true })
        model.start(makeEvents: { nil }, canRestore: { true })
        let restore = agent.take("restore")
        precondition(restore.configID == nil && restore.saveSettings == nil)
        let update = agent.receive!
        update(screen(enabled: false, offer: false))
        update(screen(limit: 512, persistent: true, browse: true))
        precondition(model.remembersSettings && model.browsing && model.offering && model.sharingLimit == 512 && model.enabled.count == 1)
        model.setBrowsing(false)
        let browse = agent.take("configure")
        precondition(browse.saveSettings == true && browse.browse == false && browse.offer == true)
        model.setOffering(false)
        precondition(agent.take("configure").saveSettings == true)
        model.setLimit(128)
        precondition(agent.take("configure").saveSettings == true)
        model.setEnabled("wifi", false)
        precondition(agent.take("configure").saveSettings == true)
        model.reset("Safety stop")
        precondition(agent.take("reset").saveSettings == nil)
        update(screen(enabled: false, offer: false))
        precondition(model.notice == "Safety stop")
        model.reset(saveSettings: true)
        precondition(agent.take("reset").saveSettings == true)
        update(screen(enabled: false, offer: false, notice: "Could not save network settings"))
        precondition(model.notice == "Could not save network settings")
        model.stop()
        precondition(agent.commands.isEmpty)

        let linksAgent = FakeAgent()
        let linksModel = DiscoveryModel(agent: linksAgent)
        linksModel.start(monitorSystem: false)
        let lan = LinkInfo(id: "ethernet", title: "Cable", address: "10.0.0.2", enabled: false, port: 0, auto: true)
        let cable = LinkInfo(id: "bridge0", title: "Bridge", address: "fe80::1", enabled: false, port: 0, auto: true)
        let disabled = LinkInfo(id: "offline", title: "No address", address: "", enabled: false, port: 0, auto: true)
        let virtual = LinkInfo(id: "bridge100", title: "VM", address: "10.1.1.1", enabled: false, port: 0, auto: false)
        let legacy = LinkInfo(id: "legacy", title: "Unknown", address: "10.1.1.2", enabled: false, port: 0)
        linksAgent.receive?(screen(offer: false, persistent: true, extra: [lan, cable, disabled, virtual, legacy]))
        precondition(linksModel.additionalLANs.map(\.id) == ["ethernet", "bridge0"])
        linksModel.selectAllLANs()
        let grouped = linksAgent.take("configure")
        precondition(grouped.links == ["bridge0", "ethernet", "wifi"] && grouped.browse == false &&
                     grouped.offer == false && grouped.saveSettings == true)
        linksModel.selectAllLANs()
        precondition(linksAgent.commands.isEmpty && linksModel.additionalLANs.isEmpty)
        linksModel.setEnabled("bridge0", false)
        precondition(linksAgent.take("configure").links == ["ethernet", "wifi"])
        precondition(linksModel.additionalLANs.map(\.id) == ["bridge0"])
        linksAgent.receive?(screen(offer: true, persistent: true, browse: true, extra: [lan, cable]))
        linksModel.selectAllLANs()
        let offering = linksAgent.take("configure")
        precondition(offering.offer == true && offering.browse == true)
        linksModel.stop()

        for scenario in ["diagnostic", "locked", "pressure", "unmonitored"] {
            let other = FakeAgent()
            let model = DiscoveryModel(agent: other)
            if scenario == "pressure" { model.setPressure(true) }
            model.start(wifiTest: scenario == "diagnostic", monitorSystem: scenario != "unmonitored",
                        makeEvents: { nil }, canRestore: { scenario != "locked" })
            precondition(other.commands.isEmpty)
            if scenario == "diagnostic" {
                other.receive?(screen(persistent: true))
                precondition(!model.remembersSettings)
                model.setBrowsing(true)
                precondition(other.take("configure").saveSettings == nil)
                model.reset(saveSettings: true)
                precondition(other.take("reset").saveSettings == nil)
            }
            model.stop()
        }
    }

    @MainActor static func modelTests() throws {
        var unlocked = true
        var memory = 639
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
        update(screen(browse: true))
        model.setLimit(65_537)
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
        precondition(agent.commands.isEmpty && model.notice.contains("512 MiB"))
        memory = 640
        model.allow(incoming, mib: 129, seconds: 30, compared: true)
        model.allow(incoming, mib: 128, seconds: 601, compared: true)
        precondition(agent.commands.isEmpty)
        model.allow(incoming, mib: 128, seconds: 30, compared: true)
        let grant = agent.take("allow")
        precondition(grant.id == "in" && grant.mib == 128 && grant.seconds == 30 && grant.remember == false)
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
        let memoryTest = agent.take("test")
        precondition(memoryTest.id == "borrowing" && memoryTest.repetitions == nil)
        model.close(lending)
        precondition(agent.take("close").id == "lending")
        update(screen(nil, borrowing, offer: false))
        precondition(!model.idle)
        model.block(peerKey)
        precondition(agent.take("block").fingerprint == peerKey)
        model.setPressure(true)
        precondition(agent.take("reset").saveSettings == nil)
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

    @MainActor static func configurationTests() {
        let agent = FakeAgent()
        let model = DiscoveryModel(agent: agent, canApprove: { true }, availableMiB: { 3072 })
        model.start(monitorSystem: false)
        defer { model.stop() }
        let update = agent.receive!
        let wired = LinkInfo(id: "wired", title: "wired", address: "10.0.1.1", enabled: false, port: 0)
        let request = session("in", "pending", known: true)
        let access = DeviceAccess(workload: .memory, adaptive: false, mib: 64, seconds: 60, link: "wifi")
        let peer = DeviceInfo(fingerprint: peerKey, blocked: false, access: access)
        let old = screen(request, known: [peer], persistent: true, extra: [wired], configID: 0)
        update(old)
        model.setOffering(false)
        let off = agent.take("configure")
        precondition(off.configID == 1 && off.offer == false && !model.offering && model.configuring)
        update(old)
        precondition(!model.offering && !model.canRequest && model.pending == nil)
        model.allow(request, mib: 64, seconds: 60, compared: false)
        model.setBrowsing(true)
        let browse = agent.take("configure")
        precondition(browse.offer == false && browse.browse == true)
        model.setLimit(48)
        let lower = agent.take("configure")
        precondition(lower.offer == false && lower.limit == 48 && lower.browse == true)
        update(screen(offer: false, extra: [wired], configID: off.configID))
        precondition(!model.offering && model.browsing && model.sharingLimit == 48)
        model.setEnabled("wired", true)
        let both = agent.take("configure")
        precondition(both.links == ["wifi", "wired"] && both.offer == false && both.limit == 48)
        model.setEnabled("wifi", false)
        let one = agent.take("configure")
        precondition(one.links == ["wired"] && one.browse == true && one.offer == false && one.limit == 48)
        model.setEnabled("wired", false)
        let none = agent.take("configure")
        precondition(none.links == [] && none.offer == false && none.browse == false)
        model.setEnabled("wifi", true)
        let wifi = agent.take("configure")
        precondition(wifi.links == ["wifi"] && wifi.offer == false && wifi.browse == false && wifi.limit == 48)
        model.setOffering(true)
        let on = agent.take("configure")
        model.setOffering(false)
        let last = agent.take("configure")
        update(screen(offer: false, limit: 48, configID: wifi.configID)) // Same values, earlier revision.
        update(screen(limit: 48, configID: on.configID))
        precondition(model.configuring && !model.offering && !model.idle)
        update(screen(offer: false, limit: 48, configID: last.configID))
        precondition(!model.configuring && model.canRequest && !model.offering && model.sharingLimit == 48)
        model.setOffering(true)
        let superseded = agent.take("configure")
        model.reset()
        let reset = agent.take("reset")
        update(screen(enabled: false, offer: false, configID: superseded.configID))
        precondition(model.resetting && !model.ready && !model.offering)
        update(screen(enabled: false, offer: false, configID: reset.configID))
        precondition(model.ready && !model.configuring && model.enabled.isEmpty && !model.offering)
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
        let selector = SessionCard(model: model, session: job, incoming: false).repetitions
        selector.wrappedValue = 0
        selector.wrappedValue = 21
        model.test(session("run", "active", mib: 16))
        precondition(agent.commands.isEmpty && selector.wrappedValue == 3)
        model.test(job)
        precondition(agent.take("test").repetitions == 3)
        selector.wrappedValue = 20
        model.test(job)
        precondition(agent.take("test").repetitions == 20)
        selector.wrappedValue = 10
        model.test(job)
        precondition(agent.take("test").repetitions == 10)
        let busy = session("run", "testing", mib: 16, workload: .moe, adaptive: true)
        update(screen(nil, busy))
        // A stale control cannot edit the choice while the benchmark is running.
        selector.wrappedValue = 1
        model.test(job)
        precondition(agent.commands.isEmpty)
        update(screen(nil, job))
        let rebuilt = SessionCard(model: model, session: job, incoming: false)
        precondition(rebuilt.repetitions.wrappedValue == 10)
        model.test(job)
        precondition(agent.take("test").repetitions == 10)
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
        update(screen(nil, busy))
        model.schedule(job, goal: .speed)
        model.schedule(busy, goal: .speed)
        precondition(agent.commands.isEmpty)
        update(screen(nil, job))
        precondition(selector.wrappedValue == 10)
        let check = try JSONSerialization.jsonObject(with: JSONEncoder().encode(accepted)) as! [String: Any]
        precondition(check["workload"] as? String == "moe" && check["gpu"] == nil)
        let changed = session("run", "active", mib: 16, workload: .memory)
        update(screen(nil, changed))
        precondition(selector.wrappedValue == 3)
        model.test(changed)
        model.schedule(changed, goal: .capacity)
        precondition(agent.commands.isEmpty)
        model.stop()
    }

    @MainActor static func expertTests() throws {
        let files = FileManager.default
        let bundle = files.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".app")
        let directory = bundle.appendingPathComponent("Contents/MacOS")
        try files.createDirectory(at: directory, withIntermediateDirectories: true)
        defer { try? files.removeItem(at: bundle) }
        let executable = directory.appendingPathComponent("Ramo")
        let helper = bundle.appendingPathComponent("Contents/Helpers/RamoExpert.app/Contents/MacOS/ramo-expert")
        try files.createDirectory(at: helper.deletingLastPathComponent(), withIntermediateDirectories: true)
        func installed() -> Bool { AgentBridge.hasExpertHelper(for: executable) }
        precondition(!installed() && !AgentBridge.hasExpertHelper(for: nil))
        try files.createSymbolicLink(at: helper, withDestinationURL: URL(fileURLWithPath: CommandLine.arguments[0]))
        precondition(!installed())
        try files.removeItem(at: helper)
        try Data().write(to: helper)
        precondition(!installed())
        try files.setAttributes([.posixPermissions: 0o700], ofItemAtPath: helper.path)
        precondition(installed())
        precondition(!AgentBridge.hasExpertHelper(for: bundle.appendingPathComponent("Ramo")))

        var unlocked = true
        var memory = 1024
        let agent = FakeAgent()
        let model = DiscoveryModel(agent: agent, canApprove: { unlocked }, availableMiB: { memory },
                                   metalName: "Test", macOSMajor: 15, expertHelperAvailable: installed)
        model.start(monitorSystem: false)
        defer { model.stop() }
        let update = agent.receive!
        let request = session("bank", "pending", mib: 512, workload: .qwen)
        let approved = ComputeConsent(cpu: true, model: true, gpu: true)
        func grant(_ target: Session, compared: Bool = true) {
            model.allow(target, mib: 384, seconds: 120, compared: compared, permissions: approved)
        }
        precondition(model.expertIssue == nil)
        for (metal, version, phrase) in [("Test", 14, "macOS 15"), (nil, 15, "Metal")] {
            let blockedAgent = FakeAgent()
            let unsupported = DiscoveryModel(agent: blockedAgent, canApprove: { true }, availableMiB: { 1024 },
                                             metalName: metal, macOSMajor: version, expertHelperAvailable: installed)
            unsupported.start(monitorSystem: false)
            blockedAgent.receive!(screen(request, limit: 512, persistent: true))
            precondition(!unsupported.canRemember(request))
            unsupported.allow(request, mib: 384, seconds: 120, compared: true, permissions: approved)
            precondition(blockedAgent.commands.isEmpty && unsupported.notice.contains(phrase))
            unsupported.stop()
        }
        precondition(request.workload.notificationTitle.contains("Metal") && request.notificationBody.contains("Qwen3"))
        precondition(!approved.allows(.moe, adaptive: false) && !approved.allows(.qwen, adaptive: true))
        update(screen(request, limit: 512))
        model.request("a", link: "", mib: 512, seconds: 600, workload: .qwen, permissions: approved)
        model.manual("10.2.3.4", port: 12, on: "wifi", mib: 512, seconds: 600, workload: .qwen, permissions: approved)
        model.allow(request, mib: 384, seconds: 120, compared: true)
        grant(request, compared: false)
        model.allow(request, mib: 383, seconds: 120, compared: true, permissions: approved)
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
            model.allow(known, mib: 384, seconds: 120, compared: false, permissions: invalid)
        }
        try files.removeItem(at: helper)
        grant(known)
        precondition(agent.commands.isEmpty && model.notice.contains("built-in Metal helper"))
        try Data().write(to: helper)
        try files.setAttributes([.posixPermissions: 0o700], ofItemAtPath: helper.path)
        memory = 895
        grant(known)
        precondition(agent.commands.isEmpty && model.notice.contains("512 MiB"))
        memory = 896
        grant(known, compared: false)
        let command = agent.take("allow")
        let json = try JSONSerialization.jsonObject(with: JSONEncoder().encode(command)) as! [String: Any]
        precondition(json["id"] as? String == "bank" && json["workload"] as? String == "qwen" &&
                     json["mib"] as? Int == 384 && json["seconds"] as? Int == 120 &&
                     json["cpu"] as? Bool == true && json["gpu"] as? Bool == true &&
                     json["model"] as? Bool == true && json["adaptive"] as? Bool == false &&
                     json["environment"] == nil && json["remember"] as? Bool == false)
        update(screen(request, limit: 512, persistent: true))
        model.allow(request, mib: 384, seconds: 120, compared: false, permissions: approved, remember: true)
        model.allow(request, mib: 384, seconds: 120, compared: true, permissions: approved, remember: true)
        let remembered = agent.take("allow")
        precondition(remembered.remember == true && remembered.gpu == true && remembered.workload == .qwen)
        let active = session("bank", "active", mib: 384, workload: .qwen)
        update(screen(active, limit: 512))
        grant(known)
        model.test(active)
        model.schedule(active, goal: .speed)
        model.close(active)
        let close = agent.take("close")
        precondition(close.id == active.id && close.gpu == nil)
        let memoryRequest = session("memory", "pending")
        update(screen(memoryRequest))
        model.allow(memoryRequest, mib: 64, seconds: 60, compared: true)
        let memoryGrant = agent.take("allow")
        precondition(memoryGrant.gpu == nil)
        update(screen(known, limit: 512))
        model.reset()
        grant(known)
        precondition(agent.take("reset").gpu == nil)
    }

    @MainActor static func stageTests() throws {
        precondition(Workload.stage.minimumMiB == 448 && !Workload.stage.desktopRequestable)
        for (mib, count) in [(447, 0), (448, 1), (767, 1), (768, 2), (1119, 2),
                             (1120, 3), (1439, 3), (1440, 4), (65_536, 4)] {
            precondition(Workload.maxStageLayers(mib: mib) == count)
        }
        let agent = FakeAgent()
        var installed = true
        let model = DiscoveryModel(agent: agent, canApprove: { true }, availableMiB: { 3072 },
                                   metalName: "Test", macOSMajor: 15, expertHelperAvailable: { installed })
        model.start(monitorSystem: false)
        defer { model.stop() }
        let update = agent.receive!
        let request = session("layers", "pending", mib: 768, workload: .stage)
        let bank = session("layers", "pending", mib: 768, workload: .qwen)
        let approved = ComputeConsent(cpu: true, model: true, gpu: true)
        precondition(request.notificationBody.contains("2 consecutive") && request.notificationBody.contains("tokens"))
        precondition(!bank.matches(request) && !approved.allows(.stage, adaptive: true))
        update(screen(request, limit: 768, persistent: true))
        model.request("a", link: "", mib: 768, seconds: 600, workload: .stage, permissions: approved)
        model.manual("10.2.3.4", port: 12, on: "wifi", mib: 768, seconds: 600, workload: .stage, permissions: approved)
        model.allow(bank, mib: 768, seconds: 600, compared: true, permissions: approved)
        model.allow(request, mib: 447, seconds: 600, compared: true, permissions: approved)
        model.allow(request, mib: 768, seconds: 600, compared: false, permissions: approved)
        for invalid in [ComputeConsent(cpu: true, model: true), ComputeConsent(cpu: true, gpu: true),
                        ComputeConsent(model: true, gpu: true),
                        ComputeConsent(cpu: true, model: true, adaptive: true, gpu: true)] {
            model.allow(request, mib: 768, seconds: 600, compared: true, permissions: invalid)
        }
        installed = false
        precondition(!model.canRemember(request))
        model.allow(request, mib: 768, seconds: 600, compared: true, permissions: approved)
        precondition(agent.commands.isEmpty && model.notice.contains("built-in Metal helper"))
        installed = true
        update(screen(request, limit: 767, persistent: true))
        model.allow(request, mib: 768, seconds: 600, compared: true, permissions: approved)
        model.allow(request, mib: 448, seconds: 90, compared: true, permissions: approved)
        let once = agent.take("allow")
        precondition(once.workload == .stage && once.remember == false && once.mib == 448 && once.seconds == 90)

        // A known fingerprint skips only the comparison. A saved bank approval cannot cover layers.
        let savedBank = DeviceAccess(workload: .qwen, adaptive: false, mib: 768, seconds: 600, link: "wifi")
        let device = DeviceInfo(fingerprint: peerKey, blocked: false, access: savedBank)
        let known = session("layers", "pending", known: true, mib: 768, workload: .stage)
        precondition(savedBank.covers(bank) && !savedBank.covers(known))
        update(screen(known, known: [device], limit: 768, persistent: true))
        precondition(model.canRemember(known) && agent.commands.isEmpty)
        model.allow(known, mib: 768, seconds: 600, compared: false, remember: true)
        model.allow(known, mib: 768, seconds: 600, compared: false, permissions: approved, remember: true)
        let command = agent.take("allow")
        let json = try JSONSerialization.jsonObject(with: JSONEncoder().encode(command)) as! [String: Any]
        precondition(json["id"] as? String == "layers" && json["workload"] as? String == "stage" &&
                     json["mib"] as? Int == 768 && json["seconds"] as? Int == 600 &&
                     json["cpu"] as? Bool == true && json["gpu"] as? Bool == true &&
                     json["model"] as? Bool == true && json["adaptive"] as? Bool == false &&
                     json["environment"] == nil && json["remember"] as? Bool == true)
        let data = Data(#"{"workload":"stage","adaptive":false,"mib":768,"seconds":600,"link":"wifi"}"#.utf8)
        let saved = try JSONDecoder().decode(DeviceAccess.self, from: data)
        precondition(saved.covers(known) && !saved.covers(bank))
        precondition(!saved.covers(session("other", "active", mib: 1120, workload: .stage)))
        var active = session("layers", "active", known: true, mib: 768, workload: .stage)
        active.automatic = true
        update(screen(active, limit: 768, persistent: true))
        model.allow(known, mib: 768, seconds: 600, compared: true, permissions: approved)
        model.test(active)
        model.schedule(active, goal: .speed)
        model.close(active)
        precondition(agent.take("close").id == active.id)
    }

    @MainActor static func budgetTests() {
        var sample = session("storage", "active")
        precondition(sample.workerMemory == nil)
        sample.workerRSSBytes = 2 * 1_048_576
        precondition(sample.workerMemory?.contains("MiB") == true)
        precondition(sample.reviewKey == session("storage", "active").reviewKey)
        sample.workerRSSBytes = -1
        precondition(sample.workerMemory == nil)
        precondition(sampleBudget.risk(1024) == .low && sampleBudget.risk(1025) == .moderate)
        precondition(sampleBudget.risk(1792) == .moderate && sampleBudget.risk(1793) == .high)
        precondition(sampleBudget.risk(2560) == .high && sampleBudget.risk(2561) == .exceedsLimit)
        precondition(MemoryBudget.unavailable.risk(1) == .unavailable)
        precondition(MemoryUnit.gib.format(4284) == "4.184")
        for value in 1...MemoryBudget.protocolLimit {
            for unit in [MemoryUnit.mib, .gib] {
                precondition(unit.parse(unit.format(value)) == value)
            }
        }
        precondition(MemoryUnit.gib.parse("1,5") == 1536 && MemoryUnit.gib.parse("1.2") == 1228)
        for invalid in ["", "-1", "nan", "0", "∞", "2e1", "1.2.3", "65537"] {
            precondition(MemoryUnit.gib.parse(invalid) == nil && MemoryUnit.mib.parse(invalid) == nil)
        }
        precondition(MemoryUnit.gib.parse("64.001") == nil && MemoryUnit.mib.parse("1.5") == nil)

        let large = MemoryBudget(availableMiB: 90_000, totalMiB: 131_072, lowMiB: 26_214,
                                 recommendedMiB: 45_875, maximumMiB: 65_536, reserveMiB: 16_384)
        let agent = FakeAgent()
        var available = 90_000
        let model = DiscoveryModel(agent: agent, canApprove: { true }, availableMiB: { available }, metalName: nil)
        model.start(monitorSystem: false)
        defer { model.stop() }
        let update = agent.receive!
        let request = session("in", "pending", known: true, mib: 65_536)
        var current = screen(request, limit: 65_536, budget: large)
        current.hardware = Hardware(os: "darwin", arch: "arm64", cpu: "CPU", gpu: "Display",
                                    threads: 8, totalMiB: large.totalMiB, availableMiB: available)
        update(current)
        precondition(!model.hasMetal && model.grantLimit(request) == 65_536)
        model.setLimit(65_536)
        precondition(agent.take("configure").limit == 65_536)
        update(current)
        model.request("a", link: "", mib: 65_536, seconds: 600)
        precondition(agent.take("request").mib == 65_536)
        model.request("a", link: "", mib: 65_537, seconds: 600)
        available = 81_919
        model.allow(request, mib: 65_536, seconds: 600, compared: false)
        available = 81_920
        model.allow(request, mib: 65_536, seconds: 600, compared: false)
        precondition(agent.take("allow").mib == 65_536)
        update(screen(request, limit: 65_536))
        precondition(model.grantLimit(request) == sampleBudget.ceiling)
        model.allow(request, mib: 65_536, seconds: 600, compared: false)
        model.setLimit(2561)
        for budget in [MemoryBudget.unavailable, nil] {
            update(screen(request, budget: budget))
            precondition(model.grantLimit(request) == 0)
            model.allow(request, mib: 1, seconds: 600, compared: false)
            model.setLimit(1)
        }
        precondition(agent.commands.isEmpty)
        let small = MemoryBudget(availableMiB: 513, totalMiB: 4096, lowMiB: 0, recommendedMiB: 0,
                                 maximumMiB: 1, reserveMiB: 512)
        precondition(small.risk(1) == .high && small.risk(2) == .exceedsLimit)
        for (reason, phrase) in [("pressure", "memory pressure"), ("reserve", "1 MiB"), ("unavailable", "cannot read")] {
            var paused = small
            paused.pauseReason = reason
            update(screen(request, budget: paused))
            precondition(model.grantLimit(request) == 0)
            model.allow(request, mib: 1, seconds: 60, compared: false)
            precondition(model.notice.contains(phrase) && agent.commands.isEmpty)
        }
        update(screen(request, budget: small))
        precondition(model.grantLimit(request) == 1)
        available = 513
        model.allow(request, mib: 2, seconds: 60, compared: false) // Never silently reduce a requested amount.
        available = 512
        model.allow(request, mib: 1, seconds: 60, compared: false)
        precondition(agent.commands.isEmpty)
        available = 513
        model.allow(request, mib: 1, seconds: 60, compared: false)
        precondition(agent.take("allow").mib == 1)

        let normal = MemoryBudget(availableMiB: 6144, totalMiB: 16384, lowMiB: 1638,
                                  recommendedMiB: 2867, maximumMiB: 4096, reserveMiB: 2048)
        available = 6144
        let single = session("small", "pending", known: true, mib: 1, workload: .blocks)
        update(screen(single, limit: 1, budget: normal))
        precondition(model.grantLimit(single) == 1 && model.budget.risk(1) == .low)
        model.allow(single, mib: 1, seconds: 60, compared: false)
        precondition(agent.take("allow").mib == 1)
    }

    @MainActor static func accessTests() throws {
        let agent = FakeAgent()
        let model = DiscoveryModel(agent: agent, canApprove: { true }, availableMiB: { 3072 })
        model.start(monitorSystem: false)
        defer { model.stop() }
        let update = agent.receive!
        let job = session("job", "pending", workload: .moe, adaptive: true)
        let consent = ComputeConsent(cpu: true, model: true, adaptive: true)
        func approve(_ subject: Session, compared: Bool = true) {
            model.allow(subject, mib: 64, seconds: 45, compared: compared, permissions: consent, remember: true)
        }
        update(screen(job))
        precondition(!model.canRemember(job))
        approve(job)
        update(screen(job, enabled: false, persistent: true))
        approve(job)
        update(screen(job, persistent: true))
        precondition(model.canRemember(job))
        approve(job, compared: false)
        approve(session("job", "pending", key: newKey, workload: .moe, adaptive: true))
        approve(session("job", "pending", workload: .moe))
        model.allow(job, mib: 64, seconds: 45, compared: true, remember: true)
        approve(job)
        let saved = agent.take("allow")
        precondition(saved.remember == true && saved.id == job.id && saved.workload == .moe &&
                     saved.mib == 64 && saved.seconds == 45 && saved.adaptive == true)
        let rule = DeviceAccess(workload: .moe, adaptive: true, mib: 64, seconds: 45, link: "wifi")
        let device = DeviceInfo(fingerprint: peerKey, blocked: false, access: rule)
        var automatic = session("auto", "active", known: true, mib: 64, workload: .moe, adaptive: true)
        let manual = automatic
        automatic.automatic = true
        precondition(!automatic.matches(manual))
        update(screen(automatic, known: [device], persistent: true))
        precondition(model.savedPermissions.count == 1 && model.pending == nil)
        model.revokeAccess(newKey)
        model.revokeAccess(peerKey)
        let revoke = try JSONSerialization.jsonObject(with: JSONEncoder().encode(agent.take("revokeAccess"))) as! [String: Any]
        precondition(revoke.count == 2 && revoke["fingerprint"] as? String == peerKey)
        var failed = screen(job, known: [device], persistent: true)
        failed.accessError = "Automatic access paused."
        failed.retryAccess = true
        update(failed)
        precondition(model.notice == failed.accessError && !model.canRemember(job))
        approve(job)
        model.revokeAccess(peerKey)
        precondition(agent.take("revokeAccess").fingerprint == peerKey)
        failed = screen(persistent: true)
        failed.retryAccess = true
        update(failed)
        model.retryAccess()
        let retry = try JSONSerialization.jsonObject(with: JSONEncoder().encode(agent.take("retryAccess"))) as! [String: Any]
        precondition(retry.count == 1)
        update(screen(known: [DeviceInfo(fingerprint: peerKey, blocked: false)], persistent: true))
        model.retryAccess()
        model.revokeAccess(peerKey)
        precondition(model.savedPermissions.isEmpty && agent.commands.isEmpty)
    }

    @MainActor static func largeModelTests() throws {
        let agent = FakeAgent()
        var foreground = false
        let model = DiscoveryModel(agent: agent, canApprove: { true }, canApproveFromSheet: { foreground },
                                   metalName: "Metal", macOSMajor: 15, expertHelperAvailable: { true })
        model.start(monitorSystem: false)
        defer { model.stop() }
        var stateBefore = screen(persistent: true, browse: true)
        stateBefore.openCode = OpenCodeStatus(enabled: false, active: false, status: "Off")
        agent.receive!(stateBefore)
        precondition(!model.setOpenCode(true, fingerprint: ourKey))
        foreground = true
        precondition(!model.setOpenCode(true, fingerprint: peerKey))
        precondition(model.setOpenCode(true, fingerprint: ourKey))
        let activation = agent.take("setOpenCode")
        precondition(activation.openCodeEnabled == true && activation.fingerprint == ourKey)
        foreground = false
        stateBefore.openCode = OpenCodeStatus(enabled: true, active: true, status: "Active")
        agent.receive!(stateBefore)
        precondition(!model.setCoder(true, fingerprint: ourKey))
        stateBefore.openCode?.coder = false
        agent.receive!(stateBefore)
        precondition(!model.setCoder(true, fingerprint: ourKey))
        foreground = true
        precondition(!model.setCoder(true, fingerprint: peerKey))
        precondition(model.setCoder(true, fingerprint: ourKey))
        precondition(agent.take("setCoder").modelEnabled == true)
        stateBefore.openCode?.coder = true
        agent.receive!(stateBefore)
        foreground = false
        precondition(model.setCoder(false, fingerprint: ourKey))
        precondition(agent.take("setCoder").modelEnabled == false)
        precondition(model.setOpenCode(false, fingerprint: ourKey))
        precondition(agent.take("setOpenCode").openCodeEnabled == false)
        var peer = stateBefore.peers[0]
        peer.os = "Linux"
        precondition(!peer.canRunLargeModel)
        peer.appVersion = "0.36.9"
        precondition(!peer.supportsLargeModel("deepseek-v2-lite-chat-bf16"))
        peer.appVersion = "0.37.0"
        precondition(peer.supportsLargeModel("deepseek-v2-lite-chat-bf16"))
        precondition(!peer.supportsLargeModel("qwen3-30b-a3b-instruct-2507-8bit"))
        peer.os = "macOS"
        peer.osVersion = "14.7"
        precondition(!peer.canRunLargeModel)
        peer.osVersion = "15.1"
        peer.appVersion = "0.33.9"
        precondition(!peer.canRunLargeModel)
        peer.appVersion = "0.34.0"
        precondition(peer.canRunLargeModel)
        let access = DeviceAccess(workload: .memory, adaptive: false, mib: 0, seconds: 0, link: "", trusted: true)
        let trusted = DeviceInfo(fingerprint: peerKey, blocked: false, access: access)
        var state = screen(known: [trusted], persistent: true, browse: true, discovered: [peer])
        for (id, bytes) in [("qwen3-30b-a3b-instruct-2507-8bit", 32_456_735_594),
                            ("deepseek-v2-lite-chat-bf16", 31_418_716_933)] {
            let item = ClusterModel(id: id, bytes: bytes, enabled: false, state: "idle", done: 0)
            precondition(item.large && item.title != id && item.purpose != nil)
            state.clusterModels = [item]
            state.generation = nil
            agent.receive!(state)
            foreground = false
            precondition(!model.changeClusterModel(item, .enableAndPrepare, fingerprint: ourKey))
            foreground = true
            precondition(model.changeClusterModel(item, .enableAndPrepare, fingerprint: ourKey))
            let prepare = agent.take("enableAndPrepare")
            precondition(prepare.modelEnabled == true && prepare.catalogID == id)
            precondition(!model.generateCluster(item, peer: "a", prompt: "Hello"))
            let on = ClusterModel(id: id, bytes: bytes, enabled: true, state: "idle", done: 0)
            state.clusterModels = [on]
            agent.receive!(state)
            precondition(DevicesSheet.questionModel(model) == on)
            var noTrust = screen(persistent: true, browse: true, discovered: [peer])
            noTrust.clusterModels = [on]
            agent.receive!(noTrust)
            precondition(DevicesSheet.questionModel(model) == nil)
            var missing = screen(known: [trusted], persistent: true, browse: true, discovered: [])
            missing.clusterModels = [on]
            agent.receive!(missing)
            precondition(DevicesSheet.questionModel(model) == nil)
            var choices = state
            let otherID = id.hasPrefix("qwen3-") ? "deepseek-v2-lite-chat-bf16" : "qwen3-30b-a3b-instruct-2507-8bit"
            choices.clusterModels = [on, ClusterModel(id: otherID, bytes: 42, enabled: true, state: "ready", done: 42)]
            agent.receive!(choices)
            precondition(DevicesSheet.questionModel(model) == nil)
            agent.receive!(state)
            precondition(agent.commands.isEmpty)
            precondition(!model.generateCluster(on, peer: "gone", prompt: "Hello"))
            precondition(!model.generateCluster(on, peer: "a", prompt: "   "))
            precondition(!model.generateCluster(on, peer: "a", prompt: String(repeating: "a", count: 4097)))
            precondition(model.generateCluster(on, peer: "a", prompt: "  Hello  "))
            let start = agent.take("generateCluster")
            precondition(start.prompt == "Hello" && start.peer == "a" && start.catalogID == id && start.fingerprint == ourKey)
            state.generation = ClusterGeneration(model: id, status: "Writing", text: "", running: true, tokens: 0)
            agent.receive!(state)
            precondition(DevicesSheet.questionModel(model) == nil)
            precondition(model.hasSessions && !model.idle && !model.generateCluster(on, peer: "a", prompt: "Again"))
            model.stopGeneration()
            _ = agent.take("stopGeneration")
            model.clearGeneration()
            _ = agent.take("clearGeneration")
        }
        let busy = ClusterModel(id: "deepseek-v2-lite-chat-bf16", bytes: 31_418_716_933,
                                enabled: true, state: "preparing", done: 1024)
        model.reset()
        _ = agent.take("reset")
        var disconnected = screen(enabled: false, offer: false, persistent: true)
        disconnected.clusterModels = [busy]
        agent.receive!(disconnected)
        precondition(model.ready && !model.idle && !model.resetting)
        precondition(model.changeClusterModel(busy, .cancel, fingerprint: ourKey))
        _ = agent.take("cancelClusterModel")
    }

    @MainActor static func clusterModelTests() throws {
        let agent = FakeAgent()
        var foreground = false
        let model = DiscoveryModel(agent: agent, canApprove: { true }, canApproveFromSheet: { foreground },
                                   metalName: "Metal", macOSMajor: 15, expertHelperAvailable: { true })
        model.start(monitorSystem: false)
        defer { model.stop() }
        let update = agent.receive!
        let json = """
        {"alias":"Ramo Test","fingerprint":"\(ourKey)","persistent":true,"browse":false,"offer":false,
         "links":[],"peers":[],"known":[],"limit":512,"outgoings":[],"notice":"",
         "clusterModels":[{"id":"qwen3-30b-a3b-4bit","enabled":false,"bytes":17179869184,"done":0,"state":"idle"},
                          {"id":"deepseek-v2-lite-chat-4bit","enabled":false,"bytes":9000000000,"done":0,"state":"idle","filesPresent":true}]}
        """
        var local = try JSONDecoder().decode(Snapshot.self, from: Data(json.utf8))
        let item = local.clusterModels![0]
        precondition(item.size.contains("GiB") && item.purpose == "Qwen3 inference")
        precondition(local.clusterModels![1].purpose?.contains("only") == true)
        let found = local.clusterModels![1]
        precondition(item.filesPresent == nil && found.filesPresent == true)
        precondition(!found.enabled && found.status == "On this Mac · Off" && found.state == "idle")
        update(screen(persistent: true))
        precondition(!model.canChangeClusterModel(item, .enable, fingerprint: ourKey))
        update(local)
        precondition(!model.changeClusterModel(item, .enable, fingerprint: peerKey))
        precondition(!model.changeClusterModel(item, .enable, fingerprint: ourKey))
        foreground = true
        precondition(!model.changeClusterModel(item, .prepare, fingerprint: ourKey))
        precondition(model.changeClusterModel(item, .enable, fingerprint: ourKey))
        func check(_ op: String, enabled: Bool? = nil) throws {
            let data = try JSONEncoder().encode(agent.take(op))
            let wire = try JSONSerialization.jsonObject(with: data) as! [String: Any]
            precondition(wire.count == (enabled == nil ? 3 : 4) && wire["catalogID"] as? String == item.id &&
                         wire["fingerprint"] as? String == ourKey && wire["modelEnabled"] as? Bool == enabled)
        }
        try check("setClusterModel", enabled: true)
        precondition(!model.browsing && !model.offering && model.savedPermissions.isEmpty)
        let enabled = ClusterModel(id: item.id, bytes: item.bytes, enabled: true, state: "idle", done: 0)
        local.clusterModels = [enabled]
        update(local)
        precondition(!model.changeClusterModel(item, .remove, fingerprint: ourKey))
        precondition(!model.changeClusterModel(enabled, .remove, fingerprint: ourKey))
        precondition(model.changeClusterModel(enabled, .prepare, fingerprint: ourKey))
        try check("prepareClusterModel")
        precondition(!model.changeClusterModel(enabled, .importFolder, fingerprint: ourKey))
        let localFolder = FileManager.default.temporaryDirectory.resolvingSymlinksInPath()
        precondition(!model.changeClusterModel(enabled, .prepare, fingerprint: ourKey, source: localFolder))
        precondition(model.changeClusterModel(enabled, .importFolder, fingerprint: ourKey, source: localFolder))
        let imported = agent.take("importClusterModel")
        precondition(imported.importFolder == localFolder.path && imported.catalogID == item.id)
        let busy = ClusterModel(id: item.id, bytes: item.bytes, enabled: true, state: "preparing", done: 9)
        local.clusterModels = [ClusterModel(id: item.id, bytes: item.bytes, enabled: true, state: "preparing", done: 42)]
        local.retryAccess = true
        update(local)
        precondition(!model.idle)
        foreground = false
        precondition(!model.changeClusterModel(enabled, .prepare, fingerprint: ourKey))
        precondition(model.changeClusterModel(busy, .cancel, fingerprint: ourKey))
        try check("cancelClusterModel")
        precondition(model.changeClusterModel(busy, .disable, fingerprint: ourKey))
        try check("setClusterModel", enabled: false)
        local.retryAccess = false
        local.clusterModels = [item]
        update(local)
        precondition(model.idle)
        precondition(!model.changeClusterModel(item, .remove, fingerprint: ourKey))
        foreground = true
        precondition(model.changeClusterModel(item, .remove, fingerprint: ourKey))
        try check("removeClusterModel")
        precondition(!Workload.catalog.desktopRequestable && Workload.catalog.usesMetalHelper &&
                     Workload.catalog.minimumMiB == 384)
        let request = session("model", "pending", known: true, mib: 384, workload: .catalog)
        update(screen(request, limit: 512, persistent: true))
        let permissions = ComputeConsent(cpu: true, model: true, gpu: true)
        precondition(!model.canRemember(request) && !permissions.allows(.catalog, adaptive: false))
        model.allow(request, mib: 384, seconds: 60, compared: true, permissions: permissions,
                    remember: true, trust: true)
        model.request("a", link: "", mib: 384, seconds: 60, workload: .catalog, permissions: permissions)
        precondition(agent.commands.isEmpty)
    }

    @MainActor static func sdkAccessTests() throws {
        let agent = FakeAgent()
        var foregroundSheet = false
        let model = DiscoveryModel(agent: agent, canApprove: { true }, canApproveFromSheet: { foregroundSheet })
        model.start(monitorSystem: false)
        defer { model.stop() }
        let update = agent.receive!
        let old = screen(persistent: true)
        update(old)
        let sheet = DevicesSheet(model: model)
        precondition(sheet.sdkStatus.contains("unavailable"))
        precondition(!model.canSetSDK(true, fingerprint: ourKey))
        var unavailable = screen()
        unavailable.sdkEnabled = false
        update(unavailable)
        precondition(!model.canSetSDK(true, fingerprint: ourKey))

        // Enabling only changes local access. It must not select a network,
        // turn on browsing or offering, or make a trust decision.
        var off = screen(enabled: false, offer: false, persistent: true)
        off.sdkEnabled = false
        update(off)
        precondition(sheet.sdkStatus.hasPrefix("Off"))
        precondition(model.canSetSDK(true, fingerprint: ourKey) && !model.setSDK(true, fingerprint: ourKey))
        foregroundSheet = true
        precondition(!model.setSDK(true, fingerprint: peerKey) && !model.setSDK(false, fingerprint: ourKey))
        model.setLocalRunActive(true)
        precondition(!model.setSDK(true, fingerprint: ourKey))
        model.setLocalRunActive(false)
        var failed = off
        failed.accessError = "Saved permissions unavailable"
        update(failed)
        precondition(!model.setSDK(true, fingerprint: ourKey))
        failed.accessError = nil
        failed.retryAccess = true
        update(failed)
        precondition(!model.setSDK(true, fingerprint: ourKey))
        update(off)
        precondition(model.setSDK(true, fingerprint: ourKey))

        func checkCommand(_ enabled: Bool) throws {
            let data = try JSONEncoder().encode(agent.take("setSDK"))
            let json = try JSONSerialization.jsonObject(with: data) as! [String: Any]
            precondition(json.count == 3 && json["fingerprint"] as? String == ourKey && json["sdkEnabled"] as? Bool == enabled)
        }
        try checkCommand(true)
        precondition(model.snapshot?.sdkEnabled == false && model.enabled.isEmpty && !model.browsing && !model.offering)
        var paused = off
        paused.sdkEnabled = true
        update(paused)
        precondition(sheet.sdkStatus.hasPrefix("Paused"))
        precondition(model.canSetSDK(false, fingerprint: ourKey) && !model.canSetSDK(true, fingerprint: ourKey))
        let raw = """
        {"alias":"Ramo Test","fingerprint":"\(ourKey)","persistent":true,"browse":true,"offer":false,
         "links":[{"id":"wifi","title":"wifi","address":"10.0.0.1","enabled":true,"port":0}],
         "peers":[],"known":[{"fingerprint":"\(peerKey)","blocked":false}],"limit":128,
         "outgoings":[],"notice":"","sdkEnabled":true,"sdkActive":true}
        """
        var active = try JSONDecoder().decode(Snapshot.self, from: Data(raw.utf8))
        update(active)
        precondition(sheet.sdkStatus.hasPrefix("Active"))
        precondition(model.snapshot?.sdkEnabled == true && model.snapshot?.sdkActive == true)
        precondition(!model.setSDK(true, fingerprint: ourKey) && !model.setSDK(false, fingerprint: peerKey))
        foregroundSheet = false
        active.accessError = "Saving changes paused"
        active.retryAccess = true
        active.sdkActive = false
        update(active)
        precondition(model.setSDK(false, fingerprint: ourKey))
        try checkCommand(false)
        precondition(model.browsing && !model.offering && model.snapshot?.known.first?.fingerprint == peerKey)
        update(off)
        foregroundSheet = true
        model.setBrowsing(true)
        _ = agent.take("configure")
        precondition(!model.setSDK(true, fingerprint: ourKey) && agent.commands.isEmpty)
    }

    @MainActor static func diagnosticsAccessTests() throws {
        let agent = FakeAgent()
        var foreground = false
        let model = DiscoveryModel(agent: agent, canApproveFromSheet: { foreground })
        model.start(monitorSystem: false)
        defer { model.stop() }
        let update = agent.receive!
        let raw = """
        {"alias":"Ramo Test","fingerprint":"\(ourKey)","persistent":true,"browse":false,"offer":false,
         "links":[],"peers":[],"known":[],"limit":4082,"outgoings":[],"notice":""}
        """
        let old = try JSONDecoder().decode(Snapshot.self, from: Data(raw.utf8))
        update(old)
        precondition(model.snapshot?.diagnosticsEnabled == nil && !model.setDiagnostics(true, fingerprint: ourKey))
        let wire = raw.dropLast() + ",\"diagnosticsEnabled\":false}"
        var off = try JSONDecoder().decode(Snapshot.self, from: Data(wire.utf8))
        update(off)
        precondition(model.canSetDiagnostics(true, fingerprint: ourKey))
        precondition(!model.setDiagnostics(true, fingerprint: ourKey))
        foreground = true
        precondition(!model.setDiagnostics(true, fingerprint: peerKey))
        precondition(!model.setDiagnostics(false, fingerprint: ourKey))
        off.retryAccess = true
        update(off)
        precondition(!model.setDiagnostics(true, fingerprint: ourKey))
        off.retryAccess = false
        update(off)
        precondition(agent.commands.isEmpty && model.setDiagnostics(true, fingerprint: ourKey))

        func checkCommand(_ enabled: Bool) throws {
            let data = try JSONEncoder().encode(agent.take("setDiagnostics"))
            let json = try JSONSerialization.jsonObject(with: data) as! [String: Any]
            precondition(json.count == 3 && json["fingerprint"] as? String == ourKey &&
                         json["diagnosticsEnabled"] as? Bool == enabled)
        }
        try checkCommand(true)
        // Never optimistically enable diagnostics or change a quota or network.
        precondition(model.snapshot?.diagnosticsEnabled == false && model.sharingLimit == 4082)
        precondition(!model.browsing && !model.offering && model.enabled.isEmpty && !model.configuring)
        var on = off
        on.diagnosticsEnabled = true
        on.accessError = "Saving changes paused"
        update(on)
        foreground = false
        precondition(!model.setDiagnostics(true, fingerprint: ourKey))
        precondition(!model.setDiagnostics(false, fingerprint: peerKey))
        precondition(model.setDiagnostics(false, fingerprint: ourKey))
        try checkCommand(false)
        precondition(model.snapshot?.diagnosticsEnabled == true && agent.commands.isEmpty)
    }

    @MainActor static func trustTests() throws {
        let agent = FakeAgent()
        var foregroundSheet = false
        let model = DiscoveryModel(agent: agent, canApprove: { true }, canApproveFromSheet: { foregroundSheet },
                                   availableMiB: { 3072 }, metalName: "Test", macOSMajor: 15,
                                   expertHelperAvailable: { true })
        model.start(monitorSystem: false)
        defer { model.stop() }
        let update = agent.receive!
        let device = DeviceInfo(fingerprint: peerKey, blocked: false)
        let blocked = DeviceInfo(fingerprint: peerKey, blocked: true)
        let scoped = DeviceInfo(fingerprint: peerKey, blocked: false,
                                access: DeviceAccess(workload: .blocks, adaptive: false, mib: 128, seconds: 600, link: "wifi"))
        let raw = """
        {"fingerprint":"\(peerKey)","blocked":false,
         "access":{"trusted":true,"workload":"blocks","adaptive":false,"link":"","seconds":0,"mib":0}}
        """
        let trusted = try JSONDecoder().decode(DeviceInfo.self, from: Data(raw.utf8))
        precondition(trusted.trusted && !device.trusted && !scoped.trusted)
        update(screen(known: [device]))
        precondition(!model.canTrust(device))
        update(screen(known: [device], persistent: true))
        precondition(model.canTrust(device) && !model.trust(device))
        foregroundSheet = true
        update(screen(known: [blocked], persistent: true))
        precondition(!model.trust(blocked) && !model.trust(device))
        var unavailable = screen(known: [device], persistent: true)
        unavailable.accessError = "Automatic access paused"
        update(unavailable)
        precondition(!model.trust(device))
        for saved in [device, scoped] {
            update(screen(known: [saved], persistent: true))
            precondition(!model.trust(saved == device ? scoped : device))
            precondition(model.trust(saved))
            let data = try JSONEncoder().encode(agent.take("trust"))
            let json = try JSONSerialization.jsonObject(with: data) as! [String: Any]
            precondition(json.count == 2 && json["fingerprint"] as? String == peerKey)
        }
        update(screen(known: [trusted], persistent: true))
        precondition(model.trustedComputers == [trusted] && !model.trust(trusted))
        model.revokeAccess(peerKey)
        precondition(agent.take("revokeAccess").fingerprint == peerKey)

        var stage = session("first", "pending", mib: 768, workload: .stage)
        let timed = stage
        stage.requestedUnlimited = true
        precondition(!stage.matches(timed) && stage.notificationBody.contains("no time limit"))
        update(screen(stage, limit: 768, persistent: true))
        let metal = ComputeConsent(cpu: true, model: true, gpu: true)
        model.allow(stage, mib: 768, seconds: 600, compared: true, remember: true, trust: true)
        model.allow(stage, mib: 768, seconds: 600, compared: false, permissions: metal, remember: true, trust: true)
        model.allow(stage, mib: 768, seconds: 600, compared: true, permissions: metal, trust: true)
        model.allow(timed, mib: 768, seconds: 600, compared: true, permissions: metal, remember: true, trust: true)
        model.allow(stage, mib: 768, seconds: 30, compared: true, permissions: metal, remember: true, trust: true)
        model.allow(stage, mib: 448, seconds: 600, compared: true, permissions: metal, remember: true, trust: true)
        let grant = agent.take("allow")
        precondition(grant.trust == true && grant.remember == true && grant.gpu == true && grant.model == true &&
                     grant.cpu == true && grant.unlimited == nil && grant.seconds == 600 && grant.mib == 448)
        model.allow(stage, mib: 768, seconds: 30, compared: true, permissions: metal, remember: true)
        let limited = agent.take("allow")
        precondition(limited.trust == nil && limited.remember == true && limited.seconds == 30)
        var expired = session("timeout", "pending", remaining: 0)
        expired.requestedUnlimited = true
        expired.unlimited = true
        update(screen(expired, persistent: true))
        precondition(model.pending == nil && !expired.noTimeLimit)

        let cpu = ComputeConsent(cpu: true, model: true)
        for wants in [true, false] {
            update(screen())
            if wants {
                model.request("a", link: "", mib: 64, seconds: 600, workload: .moe, permissions: cpu, unlimited: true)
            } else {
                model.manual("10.2.3.4", port: 12, on: "wifi", mib: 64, seconds: 600, workload: .moe,
                             permissions: cpu, unlimited: false)
            }
            let sent = agent.take(wants ? "request" : "manual")
            precondition((sent.unlimited == true) == wants && sent.seconds == 600)
            var verify = session("job", "verify", mib: 64, workload: .moe)
            verify.requestedUnlimited = wants
            update(screen(nil, verify))
            model.confirm(verify, compared: true)
            precondition(agent.take("confirm").unlimited == nil)
            if wants {
                var timed = session("job", "offer", mib: 32, workload: .moe)
                timed.requestedUnlimited = true
                timed.trusted = true
                var open = timed
                open.unlimited = true
                precondition(open.offersNoTimeLimit && !open.noTimeLimit && !timed.offersNoTimeLimit)
                update(screen(nil, timed))
                precondition(!model.canAccept(open) && model.canAccept(timed))
                update(screen(nil, open))
                precondition(model.canAccept(open) && !model.canAccept(timed))
                var expiredOffer = session("job", "offer", mib: 32, remaining: 0, workload: .moe)
                expiredOffer.requestedUnlimited = true
                expiredOffer.trusted = true
                expiredOffer.unlimited = true
                update(screen(nil, expiredOffer))
                model.accept(open)
                precondition(!model.canAccept(expiredOffer) && agent.commands.isEmpty)
                update(screen(nil, open))
                model.accept(open)
                precondition(agent.take("accept").id == open.id)
            }
            var job = session("job", "active", mib: wants ? 32 : 64, workload: .moe)
            job.requestedUnlimited = wants
            job.trusted = true
            update(screen(nil, job))
            model.test(job)
            precondition(agent.take("test").id == job.id && !job.noTimeLimit)
            var live = session("job", "active", mib: wants ? 32 : 64, remaining: 0, workload: .moe)
            live.requestedUnlimited = wants
            live.trusted = true
            live.unlimited = true
            precondition(!job.matches(live) && live.noTimeLimit)
            precondition(trusted.access?.covers(live) == true && scoped.access?.covers(live) == false)
            update(screen(nil, live))
            model.test(live)
            model.schedule(live, goal: .speed)
            if wants {
                precondition(agent.commands.map(\.op) == ["test", "schedule"])
                agent.commands.removeAll()
            }
            model.close(live)
            precondition(agent.take("close").id == live.id)
        }
    }

    @MainActor static func reconnectTests() {
        let agent = FakeAgent()
        var foreground = true
        let model = DiscoveryModel(agent: agent, canApprove: { foreground }, availableMiB: { 3072 })
        model.start(monitorSystem: false)
        defer { model.stop() }
        let update = agent.receive!
        let device = DeviceInfo(fingerprint: peerKey, blocked: false)
        let cpu = ComputeConsent(cpu: true, model: true, adaptive: true)
        var ids = Set<String>()
        for scenario in ["nearby", "manual", "legacy", "unknown", "changed", "blocked", "expired",
                         "missing", "stale", "background", "temporary", "no link", "no browse",
                         "no pairing", "local run", "changed terms", "access error", "retry"] {
            update(screen(known: [device], persistent: true, browse: true))
            let manual = scenario == "manual"
            if manual {
                model.manual("10.2.3.4", port: 12, on: "wifi", mib: 64, seconds: 600, unlimited: true)
            } else {
                model.request("a", link: "", mib: 64, seconds: 600, workload: .moe, permissions: cpu, unlimited: true)
            }
            let command = agent.take(manual ? "manual" : "request")
            precondition(UUID(uuidString: command.id!) != nil && ids.insert(command.id!).inserted)
            var verify = session("job", "verify", key: scenario == "changed" ? newKey : peerKey,
                                 known: scenario != "unknown", mib: scenario == "changed terms" ? 32 : 64,
                                 remaining: scenario == "expired" ? 0 : 60, workload: manual ? .memory : .moe,
                                 adaptive: !manual)
            verify.requestedUnlimited = true
            verify.reconnect = scenario == "legacy" ? nil : true
            verify.requestID = scenario == "missing" ? nil : (scenario == "stale" ? "another" : command.id)
            let paired = DeviceInfo(fingerprint: peerKey, blocked: scenario == "blocked")
            var response = screen(nil, verify, enabled: scenario != "no link",
                                  known: scenario == "no pairing" ? [] : [paired],
                                  persistent: scenario != "temporary", browse: !manual && scenario != "no browse")
            if scenario == "access error" { response.accessError = "Automatic access paused" }
            if scenario == "retry" { response.retryAccess = true }
            foreground = scenario != "background"
            model.setLocalRunActive(scenario == "local run")
            update(response)
            if scenario == "nearby" || manual {
                let confirmed = agent.take("confirm")
                precondition(model.submitted(verify) && !model.canConfirm(verify))
                precondition(confirmed.id == verify.id && confirmed.workload == verify.workload &&
                             confirmed.cpu == !manual && confirmed.model == !manual && confirmed.adaptive == !manual)
            }
            // Replaying a snapshot, even after unlocking, cannot submit a second request.
            foreground = true
            model.setLocalRunActive(false)
            update(response)
            precondition(agent.commands.isEmpty, scenario)
            if scenario == "nearby" {
                var reduced = session("job", "offer", known: true, mib: 32, workload: .moe, adaptive: true)
                reduced.requestedUnlimited = true
                reduced.trusted = true
                update(screen(nil, reduced, known: [device], persistent: true, browse: true))
                precondition(model.canAccept(reduced) && agent.commands.isEmpty)
            } else if scenario == "legacy" {
                model.confirm(verify, compared: false)
                precondition(agent.take("confirm").id == verify.id)
            }
        }
        var pending = session("incoming", "pending", known: true, mib: 32)
        for caller in [nil, "desktop", "sdk", "temporary", "unknown"] as [String?] {
            pending.caller = caller
            update(screen(pending, known: [device], persistent: true))
            let durable = caller != "temporary" && caller != "unknown"
            precondition(model.canRemember(pending) == durable && (pending.callerDescription == nil) == (caller == nil))
            if caller == "sdk" {
                precondition(pending.callerDescription?.contains("desktop fingerprint") == true)
            }
            model.allow(pending, mib: 32, seconds: 600, compared: false, remember: true, trust: true)
            if durable {
                precondition(agent.take("allow").trust == true)
            } else {
                precondition(agent.commands.isEmpty)
                model.allow(pending, mib: 32, seconds: 600, compared: false)
                precondition(agent.take("allow").remember == false)
            }
        }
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
         "links":[],"peers":[],"limit":1024,"incoming":null,"notice":"",
         "known":[{"fingerprint":"\(peerKey)","blocked":false,
                   "access":{"workload":"moe","adaptive":false,"mib":2048,"seconds":100,"link":"first"}}],
         "budget":{"totalMiB":16384,"availableMiB":2048,"reserveMiB":2048,"lowMiB":0,"recommendedMiB":0,"maximumMiB":0,
                   "pauseReason":"pressure"},
         "hardware":{"os":"darwin","arch":"arm64","cpu":"","threads":8,"totalMiB":16384,"availableMiB":2048,"gpu":""},
         "outgoings":[{"id":"job","state":"active","fingerprint":"\(peerKey)","known":true,
         "mib":16,"seconds":100,"remaining":70,"used":0,"progress":100,"route":"first","reason":"",
         "result":"Completed","workload":"moe","adaptive":false,"peer":"provider","automatic":false,
         "hardware":{"os":"linux","arch":"amd64","threads":4,"totalMiB":8192},
         "metrics":[{"link":"first","rttMs":2.25,"p95Ms":3.5,"mibPerSec":94.5,"samples":9,"selected":true},
                    {"link":"second","rttMs":7,"p95Ms":10,"mibPerSec":7,"samples":9,"selected":false}]}]}
        """
        let snapshot = try JSONDecoder().decode(Snapshot.self, from: Data(raw.utf8))
        precondition(snapshot.hardware?.system == "macOS" && snapshot.hardware?.threads == 8)
        precondition(Hardware.memory(snapshot.hardware?.totalMiB) == "16 GiB")
        precondition(snapshot.budget?.ceiling == 0 && snapshot.budget?.reserveMiB == 2048)
        precondition(snapshot.budget?.pauseReason == "pressure")
        precondition(snapshot.known.first?.access == DeviceAccess(workload: .moe, adaptive: false, mib: 2048,
                                                                seconds: 100, link: "first"))
        let provider = snapshot.outgoings[0]
        precondition(provider.automatic == false)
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

    @MainActor static func localModelTests() throws {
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
        func input(_ backend: LocalBackend, cpu: Bool = true, metal: Bool = false,
                   available: Bool = true, stream: Bool = false, cache: LocalExpertCache? = nil) -> LocalModelRunner.Input? {
            LocalModelRunner.Input(backend: backend, path: "fixture", prompt: "test", limit: 2, stream: stream,
                                   allowCPU: cpu, allowMetal: metal, hasMetal: available, cache: cache)
        }
        func fields(_ input: LocalModelRunner.Input) throws -> [String: Any] {
            try JSONSerialization.jsonObject(with: JSONEncoder().encode(input)) as! [String: Any]
        }
        let cpu = try fields(input(.llama, available: false)!)
        precondition(cpu["gpu_layers"] == nil && cpu["stream"] == nil)
        let gpu = try fields(input(.llama, metal: true)!)
        precondition(gpu["gpu_layers"] as? Int == -1 && gpu["stream"] == nil)
        let mlx = try fields(input(.mlx, metal: true, stream: true)!)
        precondition(mlx["gpu_layers"] == nil && mlx["stream"] as? Bool == true)
        for request in [cpu, gpu, mlx] {
            precondition(request["read_policy"] == nil && request["hint_window"] == nil)
            precondition(request["readers"] == nil && request["split_min"] == nil && request["cost_aware"] == nil)
            precondition(request["expert_cache_mib"] == nil && request["async_experts"] == nil &&
                         request["adaptive_cache"] == nil && request["experimental_metal"] == nil &&
                         request["adaptive_metal"] == nil && request["mapped_layers"] == nil &&
                         request["native_metal"] == nil && request["mixed_experts"] == nil &&
                         request["reserve_round"] == nil && request["prefill_guard"] == nil &&
                         request["packed_experts"] == nil && request["dynamic_reserve"] == nil &&
                         request["direct_groups"] == nil)
        }
        for invalid in ["", "31", "65537", "0", "33.0", " 32", "+32", "1e2", "32 MiB"] {
            precondition(LocalExpertCache(invalid, asynchronous: true) == nil)
        }
        let synchronous = LocalExpertCache("32", asynchronous: false)!
        let asynchronous = LocalExpertCache("65536", asynchronous: true)!
        for cache in [synchronous, asynchronous] {
            precondition(input(.llama, metal: true, cache: cache) == nil)
            precondition(input(.mlx, metal: true, cache: cache) == nil)
            precondition(input(.mlx, stream: true, cache: cache) == nil)
            precondition(input(.mlx, cpu: false, metal: true, stream: true, cache: cache) == nil)
            let request = try fields(input(.mlx, metal: true, stream: true, cache: cache)!)
            precondition(request["stream"] as? Bool == true && request["gpu_layers"] == nil &&
                         request["resident_layers"] == nil && request["expert_cache_mib"] as? Int == cache.mib &&
                         request["async_experts"] as? Bool == cache.asynchronous &&
                         request["adaptive_cache"] == nil && request["experimental_metal"] == nil &&
                         request["adaptive_metal"] == nil && request["mapped_layers"] == nil &&
                         request["native_metal"] == nil && request["mixed_experts"] == nil &&
                         request["reserve_round"] == nil && request["prefill_guard"] == nil &&
                         request["packed_experts"] == nil && request["dynamic_reserve"] == nil &&
                         request["direct_groups"] == nil)
            precondition(LocalGeneration.parse(frame, limit: 2, cache: cache) == nil)
        }
        let files = FileManager.default
        let folder = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try files.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? files.removeItem(at: folder) }
        let sidecar = folder.appendingPathComponent("mixed fixture.ramo")
        let symlink = folder.appendingPathComponent("link.ramo")
        let other = folder.appendingPathComponent("fixture.bin")
        precondition(!LocalModelRunner.validSidecar(sidecar))
        try Data([1]).write(to: sidecar)
        try Data([1]).write(to: other)
        try files.createSymbolicLink(at: symlink, withDestinationURL: sidecar)
        precondition(LocalModelRunner.validSidecar(sidecar) && !LocalModelRunner.validSidecar(symlink))
        precondition(!LocalModelRunner.validSidecar(other) && !LocalModelRunner.validSidecar(folder))
        let packed = folder.appendingPathComponent("packed fixture.ramopack")
        try Data([1]).write(to: packed)
        let packedLink = folder.appendingPathComponent("link.ramopack")
        try files.createSymbolicLink(at: packedLink, withDestinationURL: packed)
        precondition(LocalModelRunner.validSidecar(packed, kind: .packed))
        precondition(!LocalModelRunner.validSidecar(packedLink, kind: .packed))
        precondition(!LocalModelRunner.validSidecar(sidecar, kind: .packed))
        precondition(!LocalModelRunner.validSidecar(packed))
        precondition(LocalExpertCache("512", asynchronous: false, decode: .streamlined,
                                      streamlined: LocalStreamlined(packedExperts: sidecar)) == nil)
        precondition(LocalStreamlined().roundMiB == 972)
        precondition(LocalStreamlined(mappedLayers: 3).roundMiB == 1884)
        let m5Cache = LocalExpertCache(LocalStreamlined.m5Budget, asynchronous: true, adaptive: true,
                                       decode: .streamlined, streamlined: .m5)!
        let m5 = try fields(input(.mlx, metal: true, stream: true, cache: m5Cache)!)
        precondition(m5["expert_cache_mib"] as? Int == 6000 && m5["async_experts"] as? Bool == true &&
                     m5["adaptive_cache"] as? Bool == true && m5["native_metal"] as? Bool == true &&
                     m5["mapped_layers"] as? Int == 3 && m5["readers"] as? Int == 4)
        precondition(LocalStreamlined.m5.readPolicy == .rows)
        for field in ["reserve_round", "dynamic_reserve", "prefill_guard", "packed_experts",
                      "direct_groups", "split_min", "cost_aware", "read_policy", "hint_window"] {
            precondition(m5[field] == nil)
        }
        precondition(input(.mlx, cpu: false, metal: true, stream: true, cache: m5Cache) == nil)
        precondition(input(.mlx, metal: false, stream: true, cache: m5Cache) == nil)
        func streamlinedCache(_ options: LocalStreamlined, budget: Int = 65536) -> LocalExpertCache? {
            LocalExpertCache(String(budget), asynchronous: false, decode: .streamlined, streamlined: options)
        }
        var dynamic = LocalStreamlined(prefillGuard: false)
        precondition(dynamic.reserve == .fixed)
        dynamic.reserve = .dynamic
        precondition(dynamic.dynamicReserve && !dynamic.reserveRound)
        let dynamicRequest = try fields(input(.mlx, metal: true, stream: true, cache: streamlinedCache(dynamic)!)!)
        precondition(dynamicRequest["dynamic_reserve"] as? Bool == true && dynamicRequest["reserve_round"] == nil &&
                     dynamicRequest["prefill_guard"] == nil && dynamicRequest["direct_groups"] == nil)
        dynamic.reserveRound = true
        precondition(streamlinedCache(dynamic) == nil)
        dynamic.reserve = .off
        precondition(!dynamic.reserveRound && !dynamic.dynamicReserve && streamlinedCache(dynamic) == nil)
        dynamic.reserve = .fixed
        precondition(dynamic.reserveRound && !dynamic.dynamicReserve && streamlinedCache(dynamic) != nil)
        precondition(streamlinedCache(LocalStreamlined(directGroups: 1)) == nil)
        for groups in [-1, 9, Int.min, Int.max] {
            precondition(streamlinedCache(LocalStreamlined(packedExperts: packed, directGroups: groups)) == nil)
        }
        for (layers, groups, minimum) in [(0, 1, 1004), (3, 1, 1916), (3, 2, 2827), (47, 8, 15422)] {
            var options = LocalStreamlined(reserveRound: false, prefillGuard: false, mappedLayers: layers,
                                           packedExperts: packed, dynamicReserve: true, directGroups: groups)
            precondition(options.minimumMiB == minimum)
            precondition(streamlinedCache(options, budget: minimum - 1) == nil)
            let cache = streamlinedCache(options, budget: minimum)!
            let request = try fields(input(.mlx, metal: true, stream: true, cache: cache)!)
            precondition(request["dynamic_reserve"] as? Bool == true && request["reserve_round"] == nil &&
                         request["direct_groups"] as? Int == groups && request["packed_experts"] as? String == packed.path &&
                         request["native_metal"] == nil)
            if layers == 3 && groups == 1 { precondition(options.roundMiB == 2795) }
            options.packedExperts = nil
            precondition(options.directGroups == 0 && options.minimumMiB == 324 * layers + 32)
        }
        for layers in [-1, 48, Int.max] {
            precondition(LocalExpertCache("65536", asynchronous: false, decode: .streamlined,
                                          streamlined: LocalStreamlined(mappedLayers: layers)) == nil)
        }
        // Every combination of the original five controls, including mapped or native alone.
        for mask in 0..<32 {
            let reserve = mask & 1 != 0, protect = mask & 2 != 0, pack = mask & 4 != 0
            let layers = mask & 8 == 0 ? 0 : 47, native = mask & 16 != 0
            let options = LocalStreamlined(reserveRound: reserve, prefillGuard: protect, mappedLayers: layers,
                                           nativeMetal: native, packedExperts: pack ? packed : nil)
            let minimum = 324 * layers + 32
            precondition(LocalExpertCache(String(minimum - 1), asynchronous: false, decode: .streamlined,
                                          streamlined: options) == nil)
            let cache = LocalExpertCache(String(minimum), asynchronous: true, decode: .streamlined,
                                         streamlined: options)
            // Native async loading can run alone as a reference for the read controls.
            precondition((cache != nil) == (reserve || protect || pack || native))
            precondition((streamlinedCache(options, budget: minimum) != nil) == (reserve || protect || pack))
            guard let cache else { continue }
            let request = try fields(input(.mlx, metal: true, stream: true, cache: cache)!)
            precondition(reserve ? request["reserve_round"] as? Bool == true : request["reserve_round"] == nil)
            precondition(protect ? request["prefill_guard"] as? Bool == true : request["prefill_guard"] == nil)
            precondition(pack ? request["packed_experts"] as? String == packed.path : request["packed_experts"] == nil)
            precondition(request["dynamic_reserve"] == nil && request["direct_groups"] == nil)
            precondition(request["readers"] == nil && request["split_min"] == nil && request["cost_aware"] == nil)
            precondition(native ? request["native_metal"] as? Bool == true : request["native_metal"] == nil)
            precondition(layers > 0 ? request["mapped_layers"] as? Int == layers : request["mapped_layers"] == nil)
            precondition(request["mixed_experts"] == nil && request["experimental_metal"] == nil &&
                         request["adaptive_metal"] == nil)
            precondition(input(.mlx, metal: true, stream: true, cache: cache)?.frame?.last == 10)
            precondition(input(.mlx, metal: true, available: false, stream: true, cache: cache) == nil)
        }
        func readCache(_ options: LocalStreamlined) -> LocalExpertCache? {
            LocalExpertCache("1004", asynchronous: true, decode: .streamlined, streamlined: options)
        }
        for readers in [0, -1, 3, 5, Int.max] {
            precondition(readCache(LocalStreamlined(nativeMetal: true, readers: readers)) == nil)
        }
        for split in [0, -1, 9, Int.max] {
            precondition(readCache(LocalStreamlined(nativeMetal: true, splitMin: split)) == nil)
        }
        for window in [-1, 1, 2047, 4097, 8193, Int.max] {
            precondition(readCache(LocalStreamlined(nativeMetal: true, hintWindow: window)) == nil)
        }
        for window in [2048, 4096, 8192] {
            precondition(readCache(LocalStreamlined(hintWindow: window)) == nil)
            for readers in [1, 2, 4] {
                var options = LocalStreamlined(nativeMetal: true, readers: readers, hintWindow: window)
                precondition(streamlinedCache(options) == nil)
                let request = try fields(input(.mlx, metal: true, stream: true, cache: readCache(options)!)!)
                precondition(request["hint_window"] as? Int == window && request["read_policy"] == nil)
                options.readers = 1
                precondition(options.hintWindow == window)
                options.resetReads()
                precondition(options == LocalStreamlined(nativeMetal: true))
                options.hintWindow = window
                options.nativeMetal = false
                precondition(options == LocalStreamlined())
            }
        }
        for policy in [LocalStreamlined.ReadPolicy.projections, .adaptive] {
            precondition(readCache(LocalStreamlined(nativeMetal: true, readPolicy: policy)) == nil)
            for readers in [2, 4] {
                precondition(readCache(LocalStreamlined(readers: readers, readPolicy: policy)) == nil)
                var options = LocalStreamlined(nativeMetal: true, readers: readers, readPolicy: policy)
                precondition(streamlinedCache(options) == nil)
                let request = try fields(input(.mlx, metal: true, stream: true, cache: readCache(options)!)!)
                precondition(request["read_policy"] as? String == policy.rawValue &&
                             request["readers"] as? Int == readers && request["async_experts"] as? Bool == true)
                options.readers = 1
                precondition(options == LocalStreamlined(nativeMetal: true))
                options.readers = readers
                precondition(options.readPolicy == .rows)
                options.readPolicy = policy
                options.resetReads()
                precondition(options == LocalStreamlined(nativeMetal: true))
                options.readers = readers
                options.readPolicy = policy
                options.nativeMetal = false
                precondition(options == LocalStreamlined())
            }
        }
        for readers in [1, 2, 4] {
            for split in 1...8 {
                for costAware in [false, true] {
                    var options = LocalStreamlined(reserveRound: false, prefillGuard: false, mappedLayers: 3,
                                                   nativeMetal: true, readers: readers, splitMin: split, costAware: costAware)
                    let cache = readCache(options)!
                    let request = try fields(input(.mlx, metal: true, stream: true, cache: cache)!)
                    precondition(request["native_metal"] as? Bool == true && request["async_experts"] as? Bool == true)
                    precondition(request["read_policy"] == nil && request["hint_window"] == nil)
                    precondition(readers == 1 ? request["readers"] == nil : request["readers"] as? Int == readers)
                    precondition(split == 1 ? request["split_min"] == nil : request["split_min"] as? Int == split)
                    precondition(costAware ? request["cost_aware"] as? Bool == true : request["cost_aware"] == nil)
                    let overlaps = LocalGeneration.ExpertStats(hits: 1, misses: 7, peakBytes: 100, overlapBatches: 1)
                    precondition(overlaps.matches(cache) == (split < 8))
                    let defaults = readers == 1 && split == 1 && !costAware
                    options.reserveRound = true
                    precondition((streamlinedCache(options) != nil) == defaults)
                    let nonNative = LocalStreamlined(readers: readers, splitMin: split, costAware: costAware)
                    precondition((readCache(nonNative) != nil) == defaults)
                    options.nativeMetal = false
                    precondition(options == LocalStreamlined(prefillGuard: false, mappedLayers: 3))
                }
            }
        }
        for layers in [0, -1, 48, Int.max] {
            precondition(LocalExpertCache("65536", asynchronous: false, decode: .mapped, mappedLayers: layers) == nil)
        }
        for layers in [1, 3, 47] {
            let minimum = 324 * layers + 32
            precondition(LocalExpertCache(String(minimum), asynchronous: false, decode: .mapped, mappedLayers: layers) != nil)
            precondition(LocalExpertCache(String(minimum - 1), asynchronous: false, decode: .mapped, mappedLayers: layers) == nil)
        }
        precondition(LocalExpertCache("1004", asynchronous: false, decode: .mapped) == nil)
        precondition(LocalExpertCache("1004", asynchronous: false, decode: .mixed) == nil)
        precondition(LocalExpertCache("1004", asynchronous: false, decode: .mixed, mixedExperts: other) == nil)
        precondition(LocalExpertCache("323", asynchronous: true, decode: .mixed, mixedExperts: sidecar) == nil)
        precondition(LocalExpertCache("324", asynchronous: true, decode: .mixed, mixedExperts: sidecar) != nil)
        for mode in LocalMetalDecode.allCases {
            if mode != .streamlined {
                precondition(LocalExpertCache("1004", asynchronous: false, decode: mode,
                                              mappedLayers: mode == .mapped ? 3 : nil,
                                              mixedExperts: mode == .mixed ? sidecar : nil,
                                              streamlined: LocalStreamlined()) == nil)
            }
            precondition(LocalExpertCache("1004", asynchronous: false, decode: mode, mappedLayers: 3,
                                          mixedExperts: sidecar) == nil)
            if mode != .mapped {
                precondition(LocalExpertCache("1004", asynchronous: false, decode: mode, mappedLayers: 3) == nil)
            }
            if mode != .mixed {
                precondition(LocalExpertCache("1004", asynchronous: false, decode: mode, mixedExperts: sidecar) == nil)
            }
            for keep in [false, true] {
                let config = LocalExpertCache("1004", asynchronous: false, adaptive: keep, keepLoaded: keep,
                                              decode: mode, mappedLayers: mode == .mapped ? 3 : nil,
                                              mixedExperts: mode == .mixed ? sidecar : nil)!
                let request = try fields(input(.mlx, metal: true, stream: true, cache: config)!)
                precondition(request["gpu_layers"] == nil)
                precondition(request["read_policy"] == nil && request["hint_window"] == nil)
                precondition(request["readers"] == nil && request["split_min"] == nil && request["cost_aware"] == nil)
                precondition(mode == .experimental ? request["experimental_metal"] as? Bool == true :
                                request["experimental_metal"] == nil)
                precondition(mode == .adaptive ? request["adaptive_metal"] as? Bool == true :
                                request["adaptive_metal"] == nil)
                precondition(mode == .mapped ? request["mapped_layers"] as? Int == 3 : request["mapped_layers"] == nil)
                precondition(mode == .native ? request["native_metal"] as? Bool == true : request["native_metal"] == nil)
                precondition(mode == .mixed ? request["mixed_experts"] as? String == sidecar.path :
                                request["mixed_experts"] == nil)
                precondition(mode == .streamlined ? request["reserve_round"] as? Bool == true :
                                request["reserve_round"] == nil)
                precondition(mode == .streamlined ? request["prefill_guard"] as? Bool == true :
                                request["prefill_guard"] == nil)
                precondition(request["packed_experts"] == nil && request["dynamic_reserve"] == nil &&
                             request["direct_groups"] == nil)
                precondition((request["adaptive_cache"] as? Bool) == (keep ? true : nil))
                precondition(input(.mlx, metal: true, cache: config) == nil)
                precondition(input(.mlx, stream: true, cache: config) == nil)
                precondition(input(.mlx, cpu: false, metal: true, stream: true, cache: config) == nil)
                precondition(input(.llama, metal: true, stream: true, cache: config) == nil)
            }
        }
        func cached(_ stats: String) -> Data {
            Data((reply.dropLast() + ",\"expert_cache\":" + stats + "}\n").utf8)
        }
        let stats = #"{"hits":8,"misses":3,"peak_bytes":33554432,"overlap_batches":0}"#
        let adaptive = LocalExpertCache("32", asynchronous: false, adaptive: true)!
        let persistent = LocalExpertCache("32", asynchronous: true, adaptive: true, keepLoaded: true)!
        for config in [adaptive, persistent] {
            let request = try fields(input(.mlx, metal: true, stream: true, cache: config)!)
            precondition(request["adaptive_cache"] as? Bool == true && request["request_index"] == nil &&
                         request["session"] == nil && request["experimental_metal"] == nil && request["adaptive_metal"] == nil)
            precondition(input(.mlx, cpu: false, metal: true, stream: true, cache: config) == nil)
            precondition(input(.mlx, stream: true, cache: config) == nil)
            precondition(input(.llama, metal: true, cache: config) == nil)
            precondition(LocalGeneration.parse(cached(stats), limit: 2, cache: config) == nil)
        }
        for size in ["0", "33", "-1", "true", "1.5", "null", "1", "32"] {
            let data = cached(stats + ",\"active_cache_mib\":" + size)
            let value = LocalGeneration.parse(data, limit: 2, cache: adaptive)
            precondition((value != nil) == (size == "32"))
        }
        let indexed = cached(stats + ",\"active_cache_mib\":32,\"request_index\":2")
        for index in [nil, 0, 1, 2, 3] {
            let value = LocalGeneration.parse(indexed, limit: 2, cache: persistent, requestIndex: index)
            precondition((value != nil) == (index == 2))
        }
        precondition(LocalGeneration.parse(indexed, limit: 2, cache: adaptive, requestIndex: 2) == nil)
        precondition(LocalGeneration.parse(cached(stats + ",\"active_cache_mib\":1"), limit: 2, cache: synchronous) == nil)
        precondition(LocalGeneration.parse(cached(stats + ",\"request_index\":1"), limit: 2, cache: synchronous) == nil)
        let sync = LocalGeneration.parse(cached(stats), limit: 2, cache: synchronous)
        precondition(sync?.expertCache?.hits == 8 && sync?.expertCache?.misses == 3 &&
                     sync?.expertCache?.peakBytes == 32 * 1_048_576 && sync?.expertCache?.overlapBatches == 0)
        precondition(sync?.hasCacheMeasurements == false)
        func measured(_ reads: String, _ gap: String, count: Int = 2, cached: Bool = true) -> LocalGeneration? {
            let fields = "\"generation_read_bytes\":\(reads),\"gap_p95_ms\":\(gap)"
            let extra = cached ? ",\"expert_cache\":" + stats : ""
            let line = "{\"text\":\"Answer\",\"count\":\(count),\"elapsed_ms\":132,\(fields)\(extra)}\n"
            return LocalGeneration.parse(Data(line.utf8), limit: 2, cache: cached ? synchronous : nil)
        }
        let measuredRun = measured("4294967296", "87.25")
        precondition(measuredRun?.generationReadBytes == 4_294_967_296 && measuredRun?.gapP95MS == 87.25)
        precondition(measured("null", "null")?.hasCacheMeasurements == false)
        precondition(measured("null", "0")?.gapP95MS == 0)
        precondition(measured("0", "null", count: 1)?.generationReadBytes == 0)
        precondition(measured("0", "1", count: 1) == nil)
        precondition(measured("0", "1", cached: false) == nil)
        for invalid in ["-1", "true", "\"1\"", "1.5", "9223372036854775808"] {
            precondition(measured(invalid, "null") == nil)
        }
        for invalid in ["-0.1", "true", "\"NaN\"", "1e999"] {
            precondition(measured("0", invalid) == nil)
        }
        precondition(LocalGeneration.parse(cached(stats), limit: 2) == nil)
        let overlapped = cached(stats.replacingOccurrences(of: ":0}", with: ":2}"))
        precondition(LocalGeneration.parse(overlapped, limit: 2, cache: asynchronous)?.expertCache?.overlapBatches == 2)
        precondition(LocalGeneration.parse(overlapped, limit: 2, cache: synchronous) == nil)
        for invalid in ["null", "{}", stats.replacingOccurrences(of: "33554432", with: "33554433"),
                        stats.replacingOccurrences(of: ":8", with: ":true"),
                        stats.replacingOccurrences(of: ":8", with: ":-1"),
                        stats.replacingOccurrences(of: ":0}", with: ":-1}")] {
            precondition(LocalGeneration.parse(cached(invalid), limit: 2, cache: synchronous) == nil)
        }
        precondition(input(.llama, cpu: false, metal: true) == nil)
        precondition(input(.llama, metal: true, available: false) == nil)
        precondition(input(.llama, metal: true, stream: true) == nil)
        precondition(input(.mlx) == nil && input(.mlx, metal: true, available: false) == nil)
        precondition(LocalGeneration.parse(frame, limit: 2, offload: true) == nil)
        for value in ["1", "65536", "0", "-1", "65537", "true", "1.5"] {
            let data = Data((reply.dropLast() + ",\"offloaded\":" + value + "}\n").utf8)
            let output = LocalGeneration.parse(data, limit: 2, offload: true)
            if value == "1" || value == "65536" {
                precondition(output?.offloaded == Int(value))
            } else {
                precondition(output == nil)
            }
            precondition(LocalGeneration.parse(data, limit: 2) == nil)
        }
        let runner = LocalModelRunner()
        runner.cancel()
        precondition(!runner.running && runner.result == nil && runner.error == nil)
    }

    // Reexecute this binary through a disposable environment. No SDK, model
    // or GPU is involved. A second request must reach the same live process.
    static func fakeLocalWorker() throws {
        let args = Array(CommandLine.arguments.dropFirst())
        let base = ["-I", "-B", "-m", "ramo._desktop"]
        let keep = args == base + ["--session"]
        guard keep || args == base else { exit(1) }
        var index = 0
        let output = FileHandle.standardOutput
        while let line = readLine() {
            index += 1
            let request = try JSONSerialization.jsonObject(with: Data(line.utf8)) as! [String: Any]
            guard request["backend"] as? String == "mlx", request["stream"] as? Bool == true,
                  request["expert_cache_mib"] as? Int == 1004, request["async_experts"] as? Bool == (request["readers"] != nil),
                  let prompt = request["prompt"] as? String, let limit = request["limit"] as? Int else { exit(1) }
            if prompt == "wait" { sleep(8); exit(1) }
            if prompt == "exit" { exit(1) }
            let modes = ["experimental_metal", "adaptive_metal", "mapped_layers", "native_metal", "mixed_experts"]
            let keys = modes.filter { request[$0] != nil }
            let extra = ["reserve_round", "dynamic_reserve", "prefill_guard", "packed_experts", "direct_groups"]
                .filter { request[$0] != nil }
            var suffix = ""
            if request["readers"] != nil {
                guard extra.isEmpty, keys == ["mapped_layers", "native_metal"],
                      request["native_metal"] as? Bool == true, request["mapped_layers"] as? Int == 3,
                      request["readers"] as? Int == 4, request["split_min"] as? Int == 8,
                      request["cost_aware"] as? Bool == true else { exit(1) }
                if let policy = request["read_policy"] {
                    guard let policy = policy as? String, ["projections", "adaptive"].contains(policy),
                          request["hint_window"] as? Int == 4096 else { exit(1) }
                    suffix = "|" + policy
                } else {
                    guard request["hint_window"] == nil else { exit(1) }
                    suffix = "|rows"
                }
            } else if request["direct_groups"] != nil {
                guard extra == ["dynamic_reserve", "packed_experts", "direct_groups"], keys.isEmpty,
                      request["dynamic_reserve"] as? Bool == true, request["direct_groups"] as? Int == 1,
                      let model = request["path"] as? String,
                      request["packed_experts"] as? String == model + "/fixture.ramopack" else { exit(1) }
                suffix = "|direct"
            } else if !extra.isEmpty {
                guard extra.count == 3, keys == ["mapped_layers", "native_metal"],
                      request["reserve_round"] as? Bool == true, request["prefill_guard"] as? Bool == true,
                      request["mapped_layers"] as? Int == 3, request["native_metal"] as? Bool == true,
                      let model = request["path"] as? String,
                      request["packed_experts"] as? String == model + "/fixture.ramopack" else { exit(1) }
                suffix = "|streamlined"
            } else if let key = keys.first {
                guard keys.count == 1 else { exit(1) }
                switch key {
                case "mapped_layers":
                    guard request[key] as? Int == 3 else { exit(1) }
                case "mixed_experts":
                    guard let model = request["path"] as? String,
                          request[key] as? String == model + "/fixture.ramo" else { exit(1) }
                default:
                    guard request[key] as? Bool == true else { exit(1) }
                }
                suffix = "|" + key
            }
            var reply: [String: Any] = [
                "text": "\(getpid())|\(prompt)|\(limit)\(suffix)", "count": 1, "elapsed_ms": 10,
                "expert_cache": ["hits": index - 1, "misses": 1, "peak_bytes": 100, "overlap_batches": 0]
            ]
            if keep { reply["request_index"] = prompt == "stale" ? 1 : index }
            if request["adaptive_cache"] as? Bool == true {
                reply["active_cache_mib"] = request["direct_groups"] != nil || request["readers"] != nil ? 1004 : 32
            }
            let data = try JSONSerialization.data(withJSONObject: reply) + Data([10])
            output.write(data.prefix(20))
            output.write(data.dropFirst(20))
            if !keep { return }
        }
    }

    @MainActor static func localWorkerTests() async throws {
        let files = FileManager.default
        let folder = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let bin = folder.appendingPathComponent("bin")
        let sidecar = folder.appendingPathComponent("fixture.ramo")
        let packed = folder.appendingPathComponent("fixture.ramopack")
        try files.createDirectory(at: bin, withIntermediateDirectories: true)
        defer { try? files.removeItem(at: folder) }
        try Data().write(to: folder.appendingPathComponent("pyvenv.cfg"))
        try files.createSymbolicLink(at: bin.appendingPathComponent("python"),
                                     withDestinationURL: Bundle.main.executableURL!)
        let agent = FakeAgent()
        let model = DiscoveryModel(agent: agent, metalName: "Test")
        model.start(monitorSystem: false)
        defer { model.stop() }
        let update = agent.receive!
        let idle = screen(enabled: false, offer: false)
        update(idle)
        var foreground = true
        let runner = LocalModelRunner(isActive: { foreground })
        defer { runner.cancel() }

        func launch(_ runner: LocalModelRunner, keep: Bool = true, adaptive: Bool = true,
                    decode: LocalMetalDecode = .standard, direct: Bool = false,
                    readPolicy: LocalStreamlined.ReadPolicy? = nil) {
            var options = direct
                ? LocalStreamlined(reserveRound: false, prefillGuard: false, packedExperts: packed,
                                   dynamicReserve: true, directGroups: 1)
                : LocalStreamlined(mappedLayers: 3, nativeMetal: true, packedExperts: packed)
            if let readPolicy {
                options = LocalStreamlined(reserveRound: false, prefillGuard: false, mappedLayers: 3,
                                           nativeMetal: true, readers: 4, splitMin: 8, costAware: true,
                                           readPolicy: readPolicy, hintWindow: readPolicy == .rows ? 0 : 4096)
            }
            runner.start(model: model, environment: folder, backend: .mlx, checkpoint: folder,
                         prompt: "first", limit: 2, allowCPU: true, allowMetal: true, stream: true,
                         cache: LocalExpertCache("1004", asynchronous: readPolicy != nil, adaptive: adaptive, keepLoaded: keep,
                                                 decode: decode, mappedLayers: decode == .mapped ? 3 : nil,
                                                 mixedExperts: decode == .mixed ? sidecar : nil,
                                                 streamlined: decode == .streamlined ? options : nil))
        }
        func wait(_ done: () -> Bool) async throws {
            for _ in 0..<300 {
                if done() { return }
                try await Task.sleep(nanoseconds: 10_000_000)
            }
            preconditionFailure("Timed out waiting for the local worker.")
        }
        func pid(_ runner: LocalModelRunner) -> pid_t {
            pid_t(runner.result!.text.split(separator: "|")[0])!
        }
        func stopped(_ process: pid_t) async throws {
            try await wait { Darwin.kill(process, 0) == -1 && errno == ESRCH }
            precondition(!model.localRunActive)
        }

        launch(runner, keep: false)
        try await wait { !runner.running }
        precondition(!runner.loaded && model.idle && runner.result?.requestIndex == nil &&
                     runner.result?.activeCacheMiB == 32 && runner.result?.text.hasSuffix("|first|2") == true)
        try await stopped(pid(runner))
        launch(runner, decode: .mixed)
        precondition(!runner.running && !runner.loaded && model.idle && runner.error?.contains(".ramo") == true)
        try Data([1]).write(to: sidecar)
        launch(runner, decode: .streamlined)
        precondition(!runner.running && !runner.loaded && model.idle && runner.error?.contains(".ramopack") == true)
        try Data([1]).write(to: packed)
        let modes: [(LocalMetalDecode, String)] = [(.experimental, "experimental_metal"), (.adaptive, "adaptive_metal"),
                                                  (.mapped, "mapped_layers"), (.native, "native_metal"), (.mixed, "mixed_experts"),
                                                  (.streamlined, "streamlined"), (.streamlined, "direct"),
                                                  (.streamlined, "rows"), (.streamlined, "projections"), (.streamlined, "adaptive")]
        for (mode, flag) in modes {
            let direct = flag == "direct", policy = LocalStreamlined.ReadPolicy(rawValue: flag)
            launch(runner, decode: mode, direct: direct, readPolicy: policy)
            try await wait { !runner.running }
            precondition(runner.loaded && model.localRunActive && !model.idle &&
                         runner.result?.requestIndex == 1 && runner.result?.activeCacheMiB == (direct || policy != nil ? 1004 : 32) &&
                         runner.result?.text.hasSuffix("|first|2|\(flag)") == true)
            let first = pid(runner)
            runner.clear()
            foreground = false
            runner.generateAgain(prompt: "hidden", limit: 4)
            foreground = true
            launch(runner, keep: false)
            precondition(!runner.running && runner.loaded && runner.result == nil)
            runner.generateAgain(prompt: "next\nline", limit: 4)
            runner.generateAgain(prompt: "busy", limit: 4)
            try await wait { !runner.running }
            precondition(runner.loaded && runner.result?.requestIndex == 2 && runner.result?.expertCache?.hits == 1 &&
                         runner.result?.text == "\(first)|next\nline|4|\(flag)")
            runner.cancel()
            runner.generateAgain(prompt: "ended", limit: 4)
            precondition(!runner.running && !runner.loaded && model.idle)
            try await stopped(first)
        }

        let expiring = LocalModelRunner(idleSeconds: 0.1, isActive: { true })
        launch(expiring, adaptive: false)
        try await wait { !expiring.running && !expiring.loaded }
        precondition(expiring.error?.contains("inactivity") == true && expiring.result?.requestIndex == 1)
        try await stopped(pid(expiring))

        for action in ["stale", "exit", "pending", "reset", "pressure"] {
            launch(runner)
            try await wait { !runner.running }
            precondition(runner.loaded && runner.result?.requestIndex == 1)
            let process = pid(runner)
            switch action {
            case "pending":
                update(screen(session("test", "pending")))
            case "reset":
                model.reset()
                _ = agent.take("reset")
            case "pressure":
                runner.generateAgain(prompt: "wait", limit: 2)
                precondition(runner.running)
                model.setPressure(true)
                _ = agent.take("reset")
                model.setPressure(false)
            default:
                runner.generateAgain(prompt: action, limit: 2)
                try await wait { !runner.running }
                precondition(runner.error != nil && runner.result == nil)
            }
            precondition(!runner.running && !runner.loaded)
            try await stopped(process)
            update(idle)
            precondition(model.ready && model.idle && agent.commands.isEmpty)
        }
    }

    @MainActor static func main() async throws {
        if CommandLine.arguments[0].hasSuffix("ramo-agent"), CommandLine.arguments.count > 1 {
            try fakeWholeBenchmark()
            return
        }
        if CommandLine.arguments[0].hasSuffix("ramo-agent") { fakeProcess(); return }
        if CommandLine.arguments.count > 1 { try fakeLocalWorker(); return }
        try discoveryTests()
        settingsTests()
        try modelTests()
        configurationTests()
        try workloadTests()
        try expertTests()
        try stageTests()
        budgetTests()
        try accessTests()
        try sdkAccessTests()
        try diagnosticsAccessTests()
        try remoteUpdateTests()
        try clusterModelTests()
        try largeModelTests()
        try clusterControlTests()
        try await wholeBenchmarkTests()
        try trustTests()
        reconnectTests()
        try dashboardTests()
        try hardwareTests()
        try localModelTests()
        try LocalAutoTests.run()
        try await localWorkerTests()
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
        print("Passed · macOS controls, discovery versions, saved settings, named clusters, automatic routing, live cluster, memory budget, access rules, trusted reconnects, unlimited sessions, eight providers, consent, SDK access and storage, cluster model permissions, hardware, routes, CPU benchmark repetitions, scheduler, local model replies, expert cache, GGUF offload, Qwen bank and decoder approvals, safety reset and local agent bridge")
    }
}
