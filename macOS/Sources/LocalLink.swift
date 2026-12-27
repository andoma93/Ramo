import Foundation
import Network
import SystemConfiguration

struct LinkInfo: Identifiable {
    let id: String
    let title: String
    let symbol: String
    let enabled: Bool
    let available: Bool
    let detail: String
}

struct LocalLink {
    let id: String
    let title: String
    let wifi: Bool
    let interface: NWInterface?

    // Inactive adapters are included for guidance. Only interfaces with a
    // usable IP path get a browser. Ignore virtual tunnels and peer radios.
    static func inventory(_ path: NWPath) -> [LocalLink] {
        let adapters = SCNetworkInterfaceCopyAll() as? [SCNetworkInterface] ?? []
        var links: [String: LocalLink] = [:]
        for adapter in adapters {
            guard let id = SCNetworkInterfaceGetBSDName(adapter) as String?,
                  let kind = SCNetworkInterfaceGetInterfaceType(adapter) as String? else { continue }
            let title: String
            switch kind {
            case "IEEE80211": title = "Wi-Fi"
            case "Ethernet": title = "Ethernet"
            case "Bridge": title = "Wired bridge"
            default: continue
            }
            let pathLink = path.availableInterfaces.first { $0.name == id && $0.index > 0 }
            let wifi = title == "Wi-Fi"
            guard pathLink != nil || wifi || title == "Wired bridge" else { continue }
            links[id] = LocalLink(id: id, title: title, wifi: wifi, interface: pathLink)
        }
        // Some adapters only appear after the primary path is established.
        for item in path.availableInterfaces where item.index > 0 && links[item.name] == nil {
            if item.type == .wiredEthernet {
                links[item.name] = LocalLink(id: item.name, title: "Wired", wifi: false, interface: item)
            }
        }
        return links.values.sorted { a, b in
            if a.wifi != b.wifi { return a.wifi }
            if (a.interface != nil) != (b.interface != nil) { return a.interface != nil }
            return a.id < b.id
        }
    }

    // Shown locally only while the owner offers discovery on this link.
    static func addressLabel(on interface: String) -> String? {
        var first: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&first) == 0, let head = first else { return nil }
        defer { freeifaddrs(head) }
        var cursor: UnsafeMutablePointer<ifaddrs>? = head
        var fallback: String?
        while let item = cursor?.pointee {
            cursor = item.ifa_next
            guard String(cString: item.ifa_name) == interface, let addr = item.ifa_addr else { continue }
            let family = Int32(addr.pointee.sa_family)
            guard family == AF_INET || family == AF_INET6 else { continue }
            var buffer = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            guard getnameinfo(addr, socklen_t(addr.pointee.sa_len), &buffer, socklen_t(buffer.count),
                              nil, 0, NI_NUMERICHOST) == 0 else { continue }
            let numeric = String(cString: buffer).split(separator: "%").first.map(String.init)
            if family == AF_INET { return numeric }
            fallback = numeric
        }
        return fallback
    }

    static func parameters(on interface: NWInterface) -> NWParameters {
        let settings = NWParameters.tcp
        settings.requiredInterface = interface
        settings.includePeerToPeer = false // No extra Apple peer-to-peer radio interfaces.
        settings.acceptLocalOnly = true
        return settings
    }
}

/// A manual check accepts just one numeric on-link destination. It cannot
/// resolve hostnames, follow redirects, or connect through a default gateway.
enum ManualTarget {
    static func address(_ raw: String, on interface: NWInterface) -> NWEndpoint.Host? {
        let host = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        let candidate: NWEndpoint.Host
        let family: Int32
        let bytes: Data
        if let address = IPv4Address(host), !address.isMulticast, !address.isLoopback,
           address != .any, address != .broadcast {
            candidate = .ipv4(address)
            family = AF_INET
            bytes = address.rawValue
        } else if let address = IPv6Address(host), !address.isMulticast, !address.isLoopback,
                  address != .any, !host.contains("%"),
                  let scoped = IPv6Address(address.rawValue, interface) {
            candidate = .ipv6(scoped)
            family = AF_INET6
            bytes = address.rawValue
        } else { return nil }

        var first: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&first) == 0, let head = first else { return nil }
        defer { freeifaddrs(head) }
        var cursor: UnsafeMutablePointer<ifaddrs>? = head
        while let item = cursor?.pointee {
            cursor = item.ifa_next
            guard String(cString: item.ifa_name) == interface.name,
                  let local = item.ifa_addr, let mask = item.ifa_netmask,
                  Int32(local.pointee.sa_family) == family else { continue }
            func data(_ p: UnsafeMutablePointer<sockaddr>) -> Data {
                if family == AF_INET {
                    var addr = p.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { $0.pointee.sin_addr }
                    return Data(bytes: &addr, count: 4)
                }
                var addr = p.withMemoryRebound(to: sockaddr_in6.self, capacity: 1) { $0.pointee.sin6_addr }
                return Data(bytes: &addr, count: 16)
            }
            if onLink(bytes, local: data(local), mask: data(mask)) { return candidate }
        }
        return nil
    }

    static func onLink(_ peer: Data, local: Data, mask: Data) -> Bool {
        guard [4, 16].contains(peer.count), peer.count == local.count, peer.count == mask.count, peer != local,
              mask.contains(where: { $0 != 0 }) else { return false }
        let triples = zip(zip(peer, local), mask)
        guard triples.allSatisfy({ ($0.0.0 & $0.1) == ($0.0.1 & $0.1) }) else { return false }
        if peer.count == 4 && mask.last != 254 {
            if zip(peer, mask).allSatisfy({ ($0 | $1) == 255 }) { return false }
            if zip(peer, mask).allSatisfy({ ($0 & ~$1) == 0 }) { return false }
        }
        return true
    }
}
