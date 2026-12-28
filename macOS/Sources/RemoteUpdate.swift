import Foundation

/// A remote peer selects neither the source nor the build. Only accept Ramo's
/// normal signed Apple silicon archive, even if Sparkle has another feed set.
enum RemoteRelease {
    static let feed = "https://raw.githubusercontent.com/andoma93/Ramo/main/updates/appcast.xml"

    static func allowed(version: String, build: String, current: String, url: String?,
                        signed: Bool, interactiveOnly: Bool) -> Bool {
        let parts = version.split(separator: ".", omittingEmptySubsequences: false)
        guard signed, !interactiveOnly, parts.count == 3,
              parts.allSatisfy({ part in UInt32(part).map { String($0) == part } == true }),
              let next = UInt64(build), String(next) == build, let previous = UInt64(current),
              next > previous else { return false }
        return url == "https://github.com/andoma93/Ramo/releases/download/v\(version)/Ramo-\(version)-arm64.zip"
    }
}

/// One local Sparkle cycle at a time. Never use an existing check, background
/// download or pending restart as the answer to an incoming request.
@MainActor
final class RemoteUpdateCycle {
    private enum Phase { case starting, checking, preparing, committed }
    private var phase = Phase.starting
    private let owner: String
    let request: RemoteUpdateRequest
    private weak var model: DiscoveryModel?
    private var decision: ((Bool) -> Void)?
    private var cancel: (() -> Void)?
    private(set) var finished = false
    var committed: Bool { phase == .committed }

    init(_ request: RemoteUpdateRequest, owner: String, model: DiscoveryModel) {
        self.request = request
        self.owner = owner
        self.model = model
    }

    private func allowed(_ state: String) -> Bool {
        let expected = RemoteUpdateRequest(id: request.id, fingerprint: request.fingerprint, state: state)
        return !finished && model?.allowsUpdate(expected, owner: owner) == true
    }

    func begin() -> Bool {
        guard request.state == "requested", allowed("requested") else { return false }
        model?.advanceUpdate(.begin, id: request.id, owner: owner)
        return true
    }

    // Only the agent can move a request into checking and reserve the restart.
    // Swift also checks work that is invisible to the agent, such as a local run.
    func observe(start: () -> Bool) -> Bool {
        guard !finished else { return false }
        switch phase {
        case .committed:
            return true
        case .starting:
            if allowed("requested") { return true }
            guard allowed("checking") else { return false }
            phase = .checking
            return start()
        case .checking:
            return allowed("checking")
        case .preparing:
            if allowed("checking") { return true }
            guard allowed("ready"), let reply = decision else { return false }
            decision = nil
            phase = .committed
            model?.setRestartingForUpdate(true)
            reply(true)
            return true
        }
    }

    var canDownload: Bool { phase == .checking && allowed("checking") }

    func cancellation(_ callback: (() -> Void)?) {
        if finished { callback?() } else { cancel = callback }
    }

    func prepare(_ reply: @escaping (Bool) -> Void) {
        cancel = nil
        guard canDownload else { reply(false); return }
        phase = .preparing
        decision = reply
        model?.advanceUpdate(.prepare, id: request.id, owner: owner)
    }

    func finish() {
        guard !finished else { return }
        finished = true
        if committed { model?.setRestartingForUpdate(false) }
        model?.advanceUpdate(.finish, id: request.id, owner: owner)
        let reject = decision
        let stop = cancel
        cancel = nil
        decision = nil
        reject?(false)
        stop?()
    }
}
