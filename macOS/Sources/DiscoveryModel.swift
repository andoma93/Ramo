import Combine
import Darwin
import Foundation

@MainActor
final class DiscoveryModel: ObservableObject {
    @Published private(set) var snapshot: Snapshot?
    @Published private(set) var resetting = false
    @Published private(set) var pressure = false
    @Published private(set) var idle = false
    @Published private(set) var review = 0
    @Published var notificationWarning = false
    @Published private var message = ""

    private let agent: AgentConnection
    private let canApprove: @MainActor () -> Bool
    private let availableMiB: () -> Int
    private var events: DesktopEvents?
    private var started = false
    private var wifiTest = false
    private var lastSnapshotTime = 0.0
    private var confirmed: Session?
    private var interfaceNames: [String: String] = [:]

    init(agent: AgentConnection? = nil, canApprove: @escaping @MainActor () -> Bool = { MacSafety.canApprove },
         availableMiB: @escaping () -> Int = { MacSafety.availableMiB }) {
        self.agent = agent ?? AgentBridge()
        self.canApprove = canApprove
        self.availableMiB = availableMiB
    }

    var alias: String { snapshot?.alias ?? "Ramo" }
    var browsing: Bool { snapshot?.browse == true }
    var offering: Bool { snapshot?.offer == true }
    var networks: [LinkInfo] { snapshot?.links ?? [] }
    var enabled: [LinkInfo] { networks.filter { $0.enabled && !$0.address.isEmpty } }
    var peers: [PeerInfo] { snapshot?.peers ?? [] }
    var hasSessions: Bool { snapshot?.incoming != nil || snapshot?.outgoing != nil }
    var ready: Bool { started && snapshot != nil && !resetting && !pressure }
    var canRequest: Bool { ready && !enabled.isEmpty && snapshot?.outgoing == nil && snapshot?.connecting != true }
    var notice: String { message.isEmpty ? (snapshot?.notice ?? "") : message }
    var pending: Session? {
        guard ready, let request = snapshot?.incoming, request.state == "pending", validTime(request) else { return nil }
        return request
    }

    func label(_ id: String) -> String {
        if let name = interfaceNames[id] { return "\(name) · \(id)" }
        return networks.first { $0.id == id }?.title ?? id
    }

    func isWiFi(_ id: String) -> Bool { interfaceNames[id] == "Wi-Fi" }

    func start(wifiTest: Bool = false, monitorSystem: Bool = true) {
        guard !started else { return }
        started = true
        self.wifiTest = wifiTest
        if monitorSystem {
            events = DesktopEvents()
            events?.start(self)
        }
        do {
            try agent.start { [weak self] value in self?.receive(value) }
        } catch { receive(nil) }
    }

    func stop() {
        guard started else { return }
        started = false
        events?.stop()
        events = nil
        agent.stop()
        snapshot = nil
        idle = true
    }

    private func receive(_ next: Snapshot?) {
        guard started else { return }
        guard let next else {
            stop()
            message = "The local Ramo agent stopped. Reopen Ramo to try again."
            return
        }
        if resetting {
            guard next.idle, !next.links.contains(where: \.enabled) else { return }
            resetting = false
        }
        if events != nil, networks.map(\.id) != next.links.map(\.id) { interfaceNames = MacSafety.linkNames() }
        lastSnapshotTime = ProcessInfo.processInfo.systemUptime
        let previous = snapshot
        snapshot = next
        if next.outgoing?.id != confirmed?.id || next.outgoing?.fingerprint != confirmed?.fingerprint {
            confirmed = nil
        }
        idle = next.idle
        if previous?.incoming?.id != next.incoming?.id || previous?.outgoing?.id != next.outgoing?.id {
            message = ""
        }
        events?.updatePending(pending)
        // The explicit diagnostic flag opts in once, never after a safety reset.
        if wifiTest {
            wifiTest = false
            if let link = networks.first(where: { isWiFi($0.id) && !$0.address.isEmpty }) {
                configure(browse: true, offer: true, links: [link.id])
            } else {
                message = "Wi-Fi test unavailable. Connect to Wi-Fi before starting the test."
            }
        }
    }

    func setPressure(_ high: Bool) {
        pressure = high
        if high { reset("Memory pressure is high. Ramo has paused all sharing.") }
        else { message = "Memory pressure eased. Select a network to start again." }
    }

    func reset(_ reason: String = "All sessions stopped. Select a network to start again.") {
        guard started else { return }
        wifiTest = false
        resetting = true
        confirmed = nil
        snapshot = nil
        events?.updatePending(nil)
        message = reason
        agent.send(AgentCommand(op: "reset"))
    }

    private func send(_ command: AgentCommand) {
        guard ready else { return }
        idle = false
        message = ""
        agent.send(command)
    }

    private func configure(browse: Bool? = nil, offer: Bool? = nil, links: [String]? = nil, limit: Int? = nil) {
        guard ready, let snapshot else { return }
        let selected = links ?? enabled.map(\.id)
        let quota = limit ?? snapshot.limit
        guard (1...1024).contains(quota) else { return }
        send(AgentCommand(op: "configure", browse: !selected.isEmpty && (browse ?? browsing),
                          offer: !selected.isEmpty && (offer ?? offering), links: selected, limit: quota))
    }

    func setBrowsing(_ on: Bool) { configure(browse: on) }

    func setOffering(_ on: Bool) {
        guard ready, !on || !enabled.isEmpty else { return }
        if on { events?.requestPermission() }
        configure(offer: on)
    }

    func setLimit(_ mib: Int) { configure(limit: mib) }

    func setEnabled(_ id: String, _ on: Bool) {
        guard networks.contains(where: { $0.id == id && (!$0.address.isEmpty || !on) }) else { return }
        let links = enabled.map(\.id).filter { $0 != id } + (on ? [id] : [])
        configure(links: links.sorted())
    }

    static func numeric(_ ip: String, on link: String) -> Bool {
        guard !ip.utf8.contains(0), ip.utf8.count <= 128 else { return false }
        let parts = ip.split(separator: "%", omittingEmptySubsequences: false)
        var v4 = in_addr(), v6 = in6_addr()
        if parts.count == 1, inet_pton(AF_INET, ip, &v4) == 1 {
            let address = UInt32(bigEndian: v4.s_addr)
            return address >> 24 == 10 || address >> 20 == 0xAC1 ||
                   address >> 16 == 0xC0A8 || address >> 16 == 0xA9FE
        }
        guard parts.count == 1 || (parts.count == 2 && !link.isEmpty && parts[1] == link),
              inet_pton(AF_INET6, String(parts[0]), &v6) == 1 else { return false }
        return withUnsafeBytes(of: v6) { bytes in
            let local = bytes[0] == 0xFE && bytes[1] & 0xC0 == 0x80
            return local || (parts.count == 1 && bytes[0] & 0xFE == 0xFC)
        }
    }

    private func validRequest(_ mib: Int, _ seconds: Int) -> Bool {
        canRequest && (1...1024).contains(mib) && (1...600).contains(seconds)
    }

    func manual(_ ip: String, port: UInt16, on link: String, mib: Int, seconds: Int) {
        guard validRequest(mib, seconds), port > 0, enabled.contains(where: { $0.id == link }),
              Self.numeric(ip, on: link) else { return }
        send(AgentCommand(op: "manual", link: link, address: ip, port: port, mib: mib, seconds: seconds))
    }

    func request(_ id: String, link: String, mib: Int, seconds: Int) {
        guard validRequest(mib, seconds), let peer = peers.first(where: { $0.id == id }),
              peer.available, peer.compatible, enabled.contains(where: {
                  (link.isEmpty || link == $0.id) && peer.links.contains($0.id)
              }) else { return }
        send(AgentCommand(op: "request", peer: id, link: link, mib: mib, seconds: seconds))
    }

    private func validTime(_ session: Session) -> Bool {
        ProcessInfo.processInfo.systemUptime - lastSnapshotTime < Double(session.remaining)
    }

    private func consent(_ session: Session, compared: Bool) -> Bool {
        guard ready, validTime(session), let snapshot, !session.id.isEmpty,
              [session.fingerprint, snapshot.fingerprint].allSatisfy({
                  $0.utf8.count == 64 && $0.allSatisfy(\.isHexDigit)
              }), session.known || compared,
              !snapshot.known.contains(where: { $0.blocked && $0.fingerprint == session.fingerprint }) else {
            return false
        }
        guard canApprove() else {
            message = "Unlock this Mac and bring the Ramo window to the front to continue."
            return false
        }
        return true
    }

    func confirm(_ session: Session, compared: Bool) {
        guard session.state == "verify", session.matches(snapshot?.outgoing),
              consent(session, compared: compared) else { return }
        confirmed = session
        send(AgentCommand(op: "confirm", id: session.id))
    }

    func allow(_ session: Session, mib: Int, seconds: Int, compared: Bool) {
        guard offering, let snapshot, session.matches(pending), consent(session, compared: compared),
              mib > 0, mib <= min(1024, snapshot.limit, session.mib),
              seconds > 0, seconds <= min(600, session.seconds) else { return }
        guard availableMiB() >= mib + 256 else {
            message = "Insufficient available memory. Reduce the grant or free memory. Ramo keeps 256 MiB in reserve."
            return
        }
        send(AgentCommand(op: "allow", id: session.id, mib: mib, seconds: seconds))
    }

    func accept(_ session: Session) {
        // The outgoing owner has already confirmed this certificate at review.
        guard ready, session.state == "offer", session.matches(snapshot?.outgoing),
              let confirmed, confirmed.id == session.id, confirmed.fingerprint == session.fingerprint,
              session.mib > 0, session.mib <= confirmed.mib, session.seconds > 0, session.seconds <= confirmed.seconds,
              consent(session, compared: true) else { return }
        send(AgentCommand(op: "accept", id: session.id))
    }

    func test(_ session: Session) {
        guard session.state == "active", session.matches(snapshot?.outgoing),
              validTime(session), canApprove() else { return }
        send(AgentCommand(op: "test", id: session.id))
    }

    func close(_ session: Session) {
        guard session.matches(snapshot?.incoming) || session.matches(snapshot?.outgoing) else { return }
        send(AgentCommand(op: "close", id: session.id))
    }

    func reviewPending() {
        if pending != nil { review += 1 }
    }

    func decline(_ id: String) {
        guard let request = pending, request.id == id else { return }
        close(request)
    }

    func block(_ fingerprint: String) {
        guard !fingerprint.isEmpty, snapshot?.incoming?.fingerprint == fingerprint ||
                snapshot?.outgoing?.fingerprint == fingerprint ||
                snapshot?.known.contains(where: { $0.fingerprint == fingerprint }) == true else { return }
        send(AgentCommand(op: "block", fingerprint: fingerprint))
    }

    func forget(_ fingerprint: String) {
        guard snapshot?.known.contains(where: { $0.fingerprint == fingerprint }) == true else { return }
        send(AgentCommand(op: "forget", fingerprint: fingerprint))
    }
}
