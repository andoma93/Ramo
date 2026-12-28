import Foundation

extension ModelTests {
    @MainActor static func remoteUpdateTests() throws {
        let url = "https://github.com/andoma93/Ramo/releases/download/v1.2.3/Ramo-1.2.3-arm64.zip"
        func eligible(_ version: String = "1.2.3", build: String = "12", file: String? = nil,
                      signed: Bool = true, interactive: Bool = false) -> Bool {
            RemoteRelease.allowed(version: version, build: build, current: "11", url: file ?? url,
                                  signed: signed, interactiveOnly: interactive)
        }
        precondition(eligible() && !eligible(signed: false) && !eligible(interactive: true))
        precondition(!eligible(build: "10") && !eligible(build: "11") && !eligible(build: "+12"))
        precondition(!eligible(file: url + "?extra") && !eligible("1.2.4") && !eligible("1.2.3-beta"))
        precondition(!eligible(file: url.replacingOccurrences(of: "github.com", with: "example.org")))

        let agent = FakeAgent()
        var foreground = false
        let model = DiscoveryModel(agent: agent, canApproveSettings: { foreground })
        model.start(monitorSystem: false)
        defer { model.stop() }
        let update = agent.receive!
        let peer = DeviceInfo(fingerprint: peerKey, blocked: false,
                              access: DeviceAccess(workload: .memory, adaptive: false, mib: 0,
                                                   seconds: 0, link: "", trusted: true))
        var state = screen(known: [peer], persistent: true)
        update(state)
        precondition(!model.canSetRemoteUpdates(true, fingerprint: ourKey))
        state.remoteUpdatesEnabled = false
        update(state)
        precondition(!model.setRemoteUpdates(true, fingerprint: ourKey))
        foreground = true
        precondition(!model.setRemoteUpdates(true, fingerprint: peerKey))
        precondition(model.setRemoteUpdates(true, fingerprint: ourKey))
        let encoded = try JSONEncoder().encode(agent.take("setRemoteUpdates"))
        let fields = try JSONSerialization.jsonObject(with: encoded) as! [String: Any]
        precondition(fields.count == 3 && fields["fingerprint"] as? String == ourKey &&
                     fields["remoteUpdatesEnabled"] as? Bool == true)
        precondition(model.snapshot?.remoteUpdatesEnabled == false)
        state.remoteUpdatesEnabled = true
        foreground = false
        func request(_ id: String, _ phase: String) -> RemoteUpdateRequest {
            RemoteUpdateRequest(id: id, fingerprint: peerKey, state: phase)
        }
        for scenario in ["busy", "untrusted", "revoke", "replaced", "expired", "restart", "disable"] {
            let id = String(repeating: String(format: "%02X", scenario.utf8.count), count: 16)
            let first = request(id, "requested")
            state.remoteUpdate = first
            update(state)
            let cycle = RemoteUpdateCycle(first, owner: ourKey, model: model)
            if scenario == "busy" {
                model.setLocalRunActive(true)
                precondition(!cycle.begin() && agent.commands.isEmpty)
                model.setLocalRunActive(false)
                continue
            }
            if scenario == "untrusted" {
                var other = screen(known: [peer, peer], persistent: true)
                other.remoteUpdatesEnabled = true
                other.remoteUpdate = first
                update(other)
                precondition(!cycle.begin() && agent.commands.isEmpty)
                continue
            }
            precondition(cycle.begin() && agent.take("beginRemoteUpdate").id == id)
            var starts = 0
            func observe() -> Bool { cycle.observe { starts += 1; return true } }
            precondition(observe() && starts == 0)
            state.remoteUpdate = request(id, "checking")
            update(state)
            precondition(observe() && observe() && starts == 1 && cycle.canDownload)
            var answers: [Bool] = []
            if scenario == "expired" {
                cycle.cancellation { answers.append(false) }
                state.remoteUpdate = nil
                update(state)
                precondition(!observe())
                cycle.finish()
                cycle.finish()
                precondition(answers == [false] && agent.commands.isEmpty)
                continue
            }
            cycle.prepare { answers.append($0) }
            precondition(agent.take("prepareRemoteRestart").id == id && observe() && answers.isEmpty)
            if scenario == "revoke" {
                model.revokeAccess(peerKey)
                precondition(agent.take("revokeAccess").fingerprint == peerKey)
            } else if scenario == "disable" {
                precondition(model.setRemoteUpdates(false, fingerprint: ourKey))
                precondition(agent.take("setRemoteUpdates").remoteUpdatesEnabled == false)
            }
            state.remoteUpdate = request(scenario == "replaced" ? String(repeating: "D", count: 32) : id, "ready")
            update(state)
            let accepted = scenario == "restart"
            precondition(observe() == accepted && model.restartingForUpdate == accepted)
            cycle.finish()
            cycle.finish()
            precondition(answers == [accepted] && !model.restartingForUpdate)
            if scenario != "replaced" { precondition(agent.take("finishRemoteUpdate").id == id) }
            precondition(agent.commands.isEmpty)
        }
    }
}
