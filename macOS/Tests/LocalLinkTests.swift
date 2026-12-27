import Foundation

@main
struct LocalLinkTests {
    static func main() {
        // Synthetic byte arrays represent subnet boundaries.
        for size in [4, 16] {
            var local = Data(repeating: 0, count: size)
            local[size - 1] = 8
            var mask = Data(repeating: 255, count: size)
            mask[size - 1] = 0
            var peer = local
            precondition(!ManualTarget.onLink(peer, local: local, mask: mask))
            peer[size - 1] = 7
            precondition(ManualTarget.onLink(peer, local: local, mask: mask))
            peer[0] = 8
            precondition(!ManualTarget.onLink(peer, local: local, mask: mask))
            precondition(!ManualTarget.onLink(peer, local: local, mask: Data(repeating: 0, count: size)))
            precondition(!ManualTarget.onLink(peer, local: local, mask: Data()))
            if size == 4 {
                for edge: UInt8 in [0, 255] {
                    peer = local
                    peer[size - 1] = edge
                    precondition(!ManualTarget.onLink(peer, local: local, mask: mask))
                }
            }
        }
        print("Local link tests passed.")
    }
}
