import Foundation

/// Deliberately opt-in. Exercises two app models on one Mac using real Bonjour.
/// Passing this test is not evidence of multicast delivery between two Macs.
@main
struct WiFiSmoke {
    @MainActor
    static func main() async throws {
        guard CommandLine.arguments.dropFirst().first == "--wifi" else {
            print("Run with --wifi only on a trusted network.")
            exit(2)
        }
        let first = DiscoveryModel()
        let second = DiscoveryModel()
        first.start()
        second.start()
        defer {
            first.stop()
            second.stop()
        }
        try await wait("Both models have a selected Wi-Fi link") {
            [first, second].allSatisfy { $0.networks.contains { $0.enabled && $0.available && $0.symbol == "wifi" } }
        }
        precondition(!first.offering && !second.offering && !first.browsing && !second.browsing)
        first.setBrowsing(true)
        second.setBrowsing(true)
        first.setOffering(true)
        try await wait("One-way discovery") {
            sees(first, on: second) && !sees(second, on: first)
        }
        second.setOffering(true)
        try await wait("Both models can discover each other") {
            sees(first, on: second) && sees(second, on: first)
        }
        precondition(!sees(first, on: first) && !sees(second, on: second))
        second.setOffering(false)
        try await wait("One withdrawal leaves the opposite direction intact") {
            first.peers.contains { $0.name == second.alias && !$0.available } && sees(first, on: second)
        }
        second.setOffering(true)
        try await wait("The same peer reappears once") {
            sees(second, on: first) && first.peers.filter { $0.name == second.alias }.count == 1
        }
        first.setBrowsing(false)
        try await wait("Stopping browsing preserves the offer") {
            !sees(second, on: first) && sees(first, on: second)
        }
        print("Single-Mac Wi-Fi smoke test passed.")
    }

    @MainActor static func sees(_ peer: DiscoveryModel, on viewer: DiscoveryModel) -> Bool {
        viewer.peers.contains { $0.name == peer.alias && $0.compatible && $0.available && $0.routes.contains("Wi-Fi") }
    }

    @MainActor static func wait(_ title: String, _ check: () -> Bool) async throws {
        for _ in 0..<100 {
            if check() {
                print("OK · \(title)")
                return
            }
            try await Task.sleep(nanoseconds: 100_000_000)
        }
        print("Timed out · \(title)")
        throw TestError.timeout
    }

    enum TestError: Error { case timeout }
}
