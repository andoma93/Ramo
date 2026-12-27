import Foundation

struct PeerInfo: Identifiable, Equatable {
    let id: String
    let name: String
    let routes: [String]
    let available: Bool
    let compatible: Bool
    let detail: String
}

struct Advertisement: Equatable {
    let name: String
    let runID: String
    let version: String
}

/// Display hints only. A matching run ID groups sightings within a run.
/// It never verifies a peer, authorizes a connection or selects a route.
struct PeerDirectory {
    private struct Hint {
        var name: String
        let title: String
        var compatible: Bool
        var conflict = false
    }

    private struct Offline {
        let last: Hint
        let since: TimeInterval
    }

    private let ownID: String
    private static let maxPeers = 256
    private static let maxRoutes = 32
    // Keep active and recently withdrawn hints separately. Churn in the
    // offline list cannot consume a slot needed for a new active peer.
    private var live: [String: [String: Hint]] = [:]
    private var offline: [String: Offline] = [:]

    init(ownID: String) {
        self.ownID = UUID(uuidString: ownID)?.uuidString ?? ""
    }

    private static func label(_ raw: String, limit: Int) -> String? {
        guard raw.utf8.count <= limit else { return nil }
        let trimmed = raw.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return nil }
        for scalar in raw.unicodeScalars {
            switch scalar.properties.generalCategory {
            case .control, .format, .lineSeparator, .paragraphSeparator, .unassigned:
                return nil
            default:
                break
            }
        }
        return trimmed
    }

    /// Each browser delivers a full snapshot for its interface. A silent
    /// browser does not imply expiry. The browser reports DNS withdrawals.
    mutating func replace(on id: String, title: String, with records: [Advertisement], now: TimeInterval) {
        guard now.isFinite, !id.isEmpty, id.utf8.count <= 128 else { return }
        prune(now: now)
        let title = Self.label(title, limit: 128) ?? "Unknown route"
        var next: [String: Hint] = [:]
        for record in records {
            let key = record.runID
            guard key.utf8.count == 36, key != ownID,
                  UUID(uuidString: key)?.uuidString == key,
                  key != "00000000-0000-0000-0000-000000000000",
                  let name = Self.label(record.name, limit: 63) else { continue }
            let supported = record.version == "1"
            if var previous = next[key] {
                previous.conflict = previous.conflict || previous.name != name
                previous.name = min(previous.name, name)
                previous.compatible = previous.compatible && supported
                next[key] = previous
            } else if next.count < Self.maxPeers {
                next[key] = Hint(name: name, title: title, compatible: supported)
            }
        }

        for key in live.keys.sorted() where next[key] == nil {
            guard let removed = live[key]?.removeValue(forKey: id), live[key]?.isEmpty == true else {
                continue
            }
            live.removeValue(forKey: key)
            offline[key] = Offline(last: removed, since: now)
        }
        for key in next.keys.sorted() {
            guard live[key] != nil || live.count < Self.maxPeers else { continue }
            guard live[key]?[id] != nil || (live[key]?.count ?? 0) < Self.maxRoutes else { continue }
            offline.removeValue(forKey: key)
            live[key, default: [:]][id] = next[key]
        }
        if offline.count > Self.maxPeers {
            let oldest = offline.sorted {
                ($0.value.since, $0.key) < ($1.value.since, $1.key)
            }
            for entry in oldest.prefix(offline.count - Self.maxPeers) {
                offline.removeValue(forKey: entry.key)
            }
        }
    }

    mutating func remove(on id: String, now: TimeInterval) {
        replace(on: id, title: "", with: [], now: now)
    }

    mutating func prune(now: TimeInterval) {
        guard now.isFinite else { return }
        offline = offline.filter { now - $0.value.since < 20 }
    }

    var peers: [PeerInfo] {
        var result: [PeerInfo] = []
        for (id, sightings) in live {
            let hints = sightings.values
            guard let name = hints.map(\.name).min() else { continue }
            let conflict = hints.contains { $0.conflict || $0.name != name }
            let compatible = !conflict && hints.allSatisfy(\.compatible)
            let detail = conflict ? "Conflicting aliases" : (compatible ? "Unverified" : "Incompatible version")
            result.append(PeerInfo(id: id, name: name, routes: hints.map(\.title).sorted(),
                                   available: true, compatible: compatible, detail: detail))
        }
        for (id, entry) in offline {
            let hint = entry.last
            result.append(PeerInfo(id: id, name: hint.name, routes: [hint.title],
                                   available: false, compatible: hint.compatible && !hint.conflict,
                                   detail: "Offline · Last route withdrawn"))
        }
        result.sort {
            if $0.available != $1.available { return $0.available }
            return ($0.name, $0.id) < ($1.name, $1.id)
        }
        // Distinguish identical cards without exposing the run ID as a credential.
        var counts: [String: Int] = [:]
        var positions: [String: Int] = [:]
        for peer in result { counts[peer.name, default: 0] += 1 }
        return result.map { peer in
            guard let count = counts[peer.name], count > 1 else { return peer }
            positions[peer.name, default: 0] += 1
            let index = positions[peer.name, default: 0]
            return PeerInfo(id: peer.id, name: peer.name, routes: peer.routes,
                            available: peer.available, compatible: peer.compatible,
                            detail: "\(peer.detail) · Same name (\(index) of \(count))")
        }
    }
}
