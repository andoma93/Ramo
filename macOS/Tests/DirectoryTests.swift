import Foundation

@main
struct DirectoryTests {
    static func main() {
        let own = UUID().uuidString
        let first = UUID().uuidString
        let second = UUID().uuidString
        func ad(_ id: String, _ name: String = "Desk", _ version: String = "1") -> Advertisement {
            Advertisement(name: name, runID: id, version: version)
        }

        var directory = PeerDirectory(ownID: own)
        let bad = [
            ad(own), ad(""), ad("invalid"), ad("00000000-0000-0000-0000-000000000000"),
            ad("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"), ad(first, "   "), ad(first, "A\nB"),
            ad(first, "Desk\u{202E}"), ad(first, String(repeating: "é", count: 32))
        ]
        directory.replace(on: "a", title: "Wi-Fi", with: bad, now: 0)
        precondition(directory.peers.isEmpty)

        directory.replace(on: "a", title: "Wi-Fi", with: [ad(first, " Desk "), ad(first)], now: 1)
        directory.replace(on: "b", title: "Ethernet", with: [ad(first)], now: 2)
        precondition(directory.peers.count == 1)
        precondition(directory.peers[0].name == "Desk")
        precondition(directory.peers[0].routes == ["Ethernet", "Wi-Fi"])
        precondition(directory.peers[0].available && directory.peers[0].compatible)

        directory.replace(on: "b", title: "Wired", with: [ad(first), ad(second)], now: 3)
        precondition(Set(directory.peers.map(\.id)) == [first, second])
        precondition(Set(directory.peers.map(\.detail)).count == 2)
        directory.replace(on: "b", title: "Wired", with: [ad(first), ad(second, "Desk", "2")], now: 3)
        precondition(directory.peers.first { $0.id == first }?.routes == ["Wi-Fi", "Wired"])
        precondition(directory.peers.first { $0.id == second }?.compatible == false)
        directory.replace(on: "a", title: "Wi-Fi", with: [ad(first, "Desk", "2")], now: 4)
        precondition(directory.peers.first { $0.id == first }?.compatible == false)
        directory.remove(on: "a", now: 5)
        precondition(directory.peers.first { $0.id == first }?.routes == ["Wired"])
        precondition(directory.peers.first { $0.id == first }?.compatible == true)

        directory.replace(on: "b", title: "Wired", with: [ad(first, "Renamed")], now: 6)
        precondition(directory.peers[0].name == "Renamed")
        precondition(!directory.peers[1].available && directory.peers[1].routes == ["Wired"])
        directory.remove(on: "b", now: 10)
        directory.remove(on: "b", now: 16)
        directory.prune(now: 25.99)
        precondition(directory.peers.count == 2)
        directory.prune(now: 26)
        precondition(directory.peers.map(\.id) == [first])
        directory.replace(on: "c", title: "Bridge", with: [ad(first)], now: 27)
        directory.prune(now: 100)
        precondition(directory.peers.count == 1 && directory.peers[0].available)
        precondition(directory.peers[0].routes == ["Bridge"])
        directory.replace(on: "c", title: "Bridge", with: [ad(first), ad(first, "Other")], now: 101)
        precondition(directory.peers.count == 1 && !directory.peers[0].compatible)
        directory.remove(on: "c", now: 102)
        directory.prune(now: 122)
        precondition(directory.peers.isEmpty)

        for i in 0..<4 {
            let batch = (0..<300).map { _ in ad(UUID().uuidString) }
            directory.replace(on: "d", title: "Wired", with: batch, now: 123 + Double(i))
            precondition(directory.peers.filter(\.available).count == 256)
            precondition(directory.peers.count <= 512)
        }
        directory.prune(now: 200)
        precondition(directory.peers.count == 256)
        print("Directory tests passed.")
    }
}
