import Combine
import Foundation
import Network

/// Local Bonjour discovery only. No memory API or trust decision is reachable here.
@MainActor
final class DiscoveryModel: ObservableObject {
    static let serviceType = "_ramo._tcp"
    let alias: String
    private let runID: String
    @Published private(set) var browsing = false
    @Published private(set) var offering = false
    @Published private(set) var networks: [LinkInfo] = []
    @Published private(set) var peers: [PeerInfo] = []
    @Published private(set) var notice: String?
    @Published private(set) var manualStatus: String?

    private var directory: PeerDirectory
    private let monitor = NWPathMonitor()
    private var links: [LocalLink] = []
    private var selected = Set<String>()
    private var initialized = false
    private var browsers: [String: NWBrowser] = [:]
    private var listeners: [String: NWListener] = [:]
    private var registered = Set<String>()
    private var snapshots: [String: Set<NWBrowser.Result>] = [:]
    private var messages: [String: String] = [:]
    @Published private(set) var checkingAddress = false
    private var pending: NWConnection? {
        didSet { checkingAddress = pending != nil }
    }
    private var manualLink: String?
    private var manualDeadline: TimeInterval?
    private var timer: Timer?
    private let diagnostics: Bool
    private var previousSummary = ""
    private var now: TimeInterval { ProcessInfo.processInfo.systemUptime }

    init(diagnostics: Bool = false) {
        let id = UUID().uuidString
        runID = id
        alias = "Ramo " + id.prefix(6)
        directory = PeerDirectory(ownID: id)
        self.diagnostics = diagnostics
    }

    private func log(_ text: String) {
        if diagnostics {
            FileHandle.standardOutput.write(Data((text + "\n").utf8))
        }
    }

    func start(wifiTest: Bool = false) {
        log("Session \(alias)")
        monitor.pathUpdateHandler = { [weak self] path in
            DispatchQueue.main.async {
                guard let self else { return }
                self.update(path, wifiTest: wifiTest)
            }
        }
        monitor.start(queue: .main)
        timer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            Task { @MainActor in
                guard let self else { return }
                if let deadline = self.manualDeadline, self.now >= deadline { self.clearManual() }
                // Reconcile the current local snapshot even if macOS coalesces
                // callbacks while the window is inactive. This sends no queries.
                for (id, browser) in self.browsers where browser.state == .ready {
                    self.consume(browser.browseResults, on: id)
                }
                self.directory.prune(now: self.now)
                self.showPeers()
            }
        }
    }

    func stop() {
        monitor.cancel()
        timer?.invalidate()
        clearManual()
        for id in Set(browsers.keys).union(listeners.keys) {
            stopBrowser(id)
            stopOffer(id)
        }
    }

    func setBrowsing(_ on: Bool) {
        browsing = on
        synchronize()
    }

    func setOffering(_ on: Bool) {
        offering = on
        synchronize()
    }

    func setEnabled(_ id: String, _ on: Bool) {
        if on { selected.insert(id) } else { selected.remove(id) }
        synchronize()
    }

    func refresh() {
        for id in Set(browsers.keys).union(listeners.keys) {
            stopBrowser(id)
            stopOffer(id)
        }
        messages.removeAll()
        update(monitor.currentPath, wifiTest: false)
    }

    private func update(_ path: NWPath, wifiTest: Bool) {
        let next = LocalLink.inventory(path)
        for old in links {
            let current = next.first { $0.id == old.id }
            if current?.interface?.index != old.interface?.index {
                stopBrowser(old.id)
                stopOffer(old.id)
                if old.id == manualLink { clearManual() }
                // Do not automatically publish after an interface goes away.
                selected.remove(old.id)
            }
        }
        links = next
        if !initialized, let wifi = links.first(where: { $0.wifi && $0.interface != nil }) {
            initialized = true
            selected.insert(wifi.id)
            if wifiTest {
                browsing = true
                offering = true
            }
        }
        synchronize()
    }

    private func synchronize() {
        let enabled = links.filter { selected.contains($0.id) && $0.interface != nil }
        let ids = Set(enabled.map(\.id))
        for id in Array(browsers.keys) where !browsing || !ids.contains(id) { stopBrowser(id) }
        for id in Array(listeners.keys) where !offering || !ids.contains(id) { stopOffer(id) }
        if let id = manualLink, !ids.contains(id) { clearManual() }
        if ids.isEmpty {
            offering = false
            browsing = false
        }
        for link in enabled {
            guard let interface = link.interface else { continue }
            if browsing && browsers[link.id] == nil { browse(link, interface) }
            if offering && listeners[link.id] == nil { publish(link, interface) }
        }
        render()
    }

    private func stopBrowser(_ id: String) {
        browsers.removeValue(forKey: id)?.cancel()
        snapshots.removeValue(forKey: id)
        directory.remove(on: id, now: now)
        messages.removeValue(forKey: "browse-" + id)
    }

    private func stopOffer(_ id: String) {
        listeners.removeValue(forKey: id)?.cancel()
        registered.remove(id)
        messages.removeValue(forKey: "offer-" + id)
    }

    private func showPeers() {
        let snapshot = directory.peers
        if peers != snapshot { peers = snapshot }
        let active = snapshot.filter { $0.available && $0.compatible }
        // Log only a well-formed temporary alias, never a free-form service name.
        let labels = active.map { peer in
            peer.name == "Ramo " + peer.id.prefix(6) ? peer.name : "Other instance"
        }.joined(separator: ", ")
        let summary = "Available \(active.count) [\(labels)]"
        if summary != previousSummary {
            previousSummary = summary
            log(summary)
        }
    }

    private func render() {
        notice = messages.values.sorted().first
        networks = links.map { link in
            let id = link.id
            let isEnabled = selected.contains(id)
            let available = link.interface != nil
            var details: [String] = []
            if !available {
                details.append("No active IP link")
            } else if !isEnabled {
                details.append("Not selected")
            } else {
                if let browser = browsers[id] {
                    details.append(browser.state == .ready ? "Browsing" : "Browser paused")
                }
                if let listener = listeners[id] {
                    if registered.contains(id), let port = listener.port {
                        details.append("Port \(port.rawValue)")
                        if let address = LocalLink.addressLabel(on: id) { details.append(address) }
                    } else { details.append(messages["offer-" + id] == nil ? "Starting offer" : "Unconfirmed") }
                }
                if details.isEmpty { details.append("Ready") }
            }
            return LinkInfo(id: id, title: link.title, symbol: link.wifi ? "wifi" : "cable.connector",
                            enabled: isEnabled, available: available, detail: details.joined(separator: " · "))
        }
        showPeers()
    }

    private func message(for error: NWError, on title: String) -> String {
        if case .dns(let code) = error, code == -65570 {
            return "Allow Ramo in System Settings → Privacy & Security → Local Network, then refresh."
        }
        return "\(title) discovery is unavailable. Check Local Network permission and the link, then refresh."
    }

    private func browse(_ link: LocalLink, _ interface: NWInterface) {
        let browser = NWBrowser(for: .bonjourWithTXTRecord(type: Self.serviceType, domain: "local."),
                                using: LocalLink.parameters(on: interface))
        let id = link.id
        browsers[id] = browser
        browser.stateUpdateHandler = { [weak self, weak browser] state in
            DispatchQueue.main.async {
                guard let self, let browser, self.browsers[id] === browser else { return }
                let key = "browse-" + id
                switch state {
                case .ready:
                    self.messages.removeValue(forKey: key)
                    self.log("Browser ready on \(link.title)")
                case .waiting(let error), .failed(let error):
                    self.messages[key] = self.message(for: error, on: link.title)
                    self.log("Browser paused on \(link.title) \(error)")
                    self.snapshots.removeValue(forKey: id)
                    self.directory.remove(on: id, now: self.now)
                default: break
                }
                self.render()
            }
        }
        browser.browseResultsChangedHandler = { [weak self, weak browser] _, _ in
            DispatchQueue.main.async {
                guard let self, let browser, self.browsers[id] === browser, browser.state == .ready else { return }
                self.consume(browser.browseResults, on: id)
                self.showPeers()
            }
        }
        browser.start(queue: .main)
    }

    private func consume(_ results: Set<NWBrowser.Result>, on id: String) {
        guard snapshots[id] != results, let link = links.first(where: { $0.id == id }),
              let interface = link.interface else { return }
        snapshots[id] = results
        let records = results.compactMap { result -> Advertisement? in
            guard result.interfaces.contains(where: { $0.index == interface.index }),
                  case .service(let name, _, _, _) = result.endpoint,
                  case .bonjour(let txt) = result.metadata, let session = txt["run"] else { return nil }
            return Advertisement(name: name, runID: session, version: txt["v"] ?? "")
        }
        log("Bonjour on \(link.title) · \(results.count) result(s), \(records.count) scoped record(s)")
        directory.replace(on: id, title: link.title, with: records, now: now)
    }

    private func publish(_ link: LocalLink, _ interface: NWInterface) {
        let id = link.id
        let key = "offer-" + id
        do {
            let listener = try NWListener(using: LocalLink.parameters(on: interface))
            listeners[id] = listener
            let txt = NWTXTRecord(["run": runID, "v": "1"])
            listener.service = .init(name: alias, type: Self.serviceType, domain: "local.", txtRecord: txt)
            listener.stateUpdateHandler = { [weak self, weak listener] state in
                DispatchQueue.main.async {
                    guard let self, let listener, self.listeners[id] === listener else { return }
                    switch state {
                    case .ready:
                        self.messages.removeValue(forKey: key)
                        self.log("Listener ready on \(link.title)")
                    case .waiting(let error), .failed(let error):
                        self.registered.remove(id)
                        self.messages[key] = self.message(for: error, on: link.title)
                        self.log("Listener paused on \(link.title) \(error)")
                    default: break
                    }
                    self.render()
                }
            }
            listener.serviceRegistrationUpdateHandler = { [weak self, weak listener] change in
                DispatchQueue.main.async {
                    guard let self, let listener, self.listeners[id] === listener else { return }
                    switch change {
                    case .add:
                        self.registered.insert(id)
                        self.messages.removeValue(forKey: key)
                        self.log("Bonjour published on \(link.title)")
                    case .remove: self.registered.remove(id)
                    @unknown default: break
                    }
                    self.render()
                }
            }
            // One fixed-size greeting and EOF. No incoming commands, files,
            // identity material, or memory operations are accepted.
            let greeting = Data(("RAMO/1 " + runID).utf8)
            listener.newConnectionHandler = { [weak self, weak listener] connection in
                DispatchQueue.main.async {
                    guard let self, let listener, self.listeners[id] === listener else {
                        connection.cancel()
                        return
                    }
                    connection.start(queue: .main)
                    connection.send(content: greeting, contentContext: .finalMessage, isComplete: true,
                                    completion: .contentProcessed { _ in connection.cancel() })
                    DispatchQueue.main.asyncAfter(deadline: .now() + 2) { connection.cancel() }
                }
            }
            listener.start(queue: .main)
            DispatchQueue.main.asyncAfter(deadline: .now() + 10) { [weak self, weak listener] in
                guard let self, let listener, self.listeners[id] === listener,
                      !self.registered.contains(id), self.messages[key] == nil else { return }
                self.messages[key] = "Bonjour has not confirmed the offer. Check Local Network permission for Ramo, then refresh."
                self.render()
            }
        } catch {
            messages[key] = "Could not start the offer on \(link.title). Refresh to retry."
        }
    }

    private func clearManual() {
        pending?.cancel()
        pending = nil
        manualLink = nil
        manualDeadline = nil
        manualStatus = nil
        directory.remove(on: "manual", now: now)
    }

    func checkAddress(_ address: String, port: UInt16, on id: String) {
        clearManual()
        guard selected.contains(id), let link = links.first(where: { $0.id == id }),
              let interface = link.interface, port > 0, let destination = NWEndpoint.Port(rawValue: port),
              let host = ManualTarget.address(address, on: interface) else {
            manualStatus = "Use another device’s numeric address on the selected local network."
            return
        }
        manualLink = id
        manualStatus = "Checking the selected link…"
        let connection = NWConnection(host: host, port: destination, using: LocalLink.parameters(on: interface))
        pending = connection
        connection.start(queue: .main)
        connection.receive(minimumIncompleteLength: 43, maximumLength: 44) { [weak self, weak connection] data, _, _, error in
            DispatchQueue.main.async {
                guard let self, let connection, self.pending === connection else { return }
                self.pending = nil
                connection.cancel()
                guard error == nil, let data, data.count == 43,
                      let line = String(data: data, encoding: .ascii), line.hasPrefix("RAMO/1 "),
                      let uuid = UUID(uuidString: String(line.dropFirst(7)))?.uuidString,
                      uuid != self.runID else {
                    self.manualStatus = "No compatible Ramo greeting. Check the address and port."
                    return
                }
                let name = "Ramo " + uuid.prefix(6)
                let record = Advertisement(name: name, runID: uuid, version: "1")
                self.directory.replace(on: "manual", title: link.title + " · Manual", with: [record], now: self.now)
                self.manualDeadline = self.now + 20
                self.manualStatus = "Reached \(name). This result is unverified."
                self.showPeers()
            }
        }
        DispatchQueue.main.asyncAfter(deadline: .now() + 4) { [weak self, weak connection] in
            guard let self, let connection, self.pending === connection else { return }
            self.pending = nil
            connection.cancel()
            self.manualStatus = "No response. Check the selected network and port."
        }
    }
}
