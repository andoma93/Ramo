import SwiftUI

extension ModelTests {
    @MainActor private static func homeActions() {
        let agent = FakeAgent()
        let model = DiscoveryModel(agent: agent)
        model.start(monitorSystem: false)
        defer { model.stop() }
        let update = agent.receive!
        precondition(HomeAction(model) == .waiting)
        update(screen(enabled: false, offer: false, persistent: true))
        precondition(HomeAction(model) == .networks)
        update(screen(offer: false, persistent: true))
        precondition(HomeAction(model) == .browse)
        let trust = DeviceAccess(workload: .memory, adaptive: false, mib: 2048, seconds: 600, link: "wifi", trusted: true)
        let paired = DeviceInfo(fingerprint: peerKey, blocked: false, access: trust)
        let id = "deepseek-v2-lite-chat-bf16"
        var next = screen(offer: false, known: [paired], persistent: true, browse: true)
        next.clusterModels = [ClusterModel(id: id, bytes: 42, enabled: false, state: "ready", done: 42)]
        update(next)
        precondition(HomeAction(model) == .choose)
        next.clusterModels = [ClusterModel(id: id, bytes: 42, enabled: true, state: "preparing", done: 3)]
        update(next)
        precondition(HomeAction(model) == .progress)
        let item = ClusterModel(id: id, bytes: 42, enabled: true, state: "ready", done: 42)
        next.clusterModels = [item]
        update(next)
        precondition(HomeAction(model) == .ask(item.displayName))
        next.generation = ClusterGeneration(model: id, status: "Complete", text: "4", running: false, tokens: 1)
        update(next)
        precondition(HomeAction(model) == .answer(item.displayName))
        var absent = screen(offer: false, known: [paired], persistent: true, browse: true, discovered: [])
        absent.clusterModels = [item]
        update(absent)
        precondition(HomeAction(model) == .manage)
        // The home screen must not send a command, change consent or offer resources by itself.
        precondition(!model.offering && agent.commands.isEmpty)
    }

    @MainActor static func dashboardTests() throws {
        homeActions()
        let agent = FakeAgent()
        let model = DiscoveryModel(agent: agent, metalName: "Apple GPU")
        model.start(monitorSystem: false)
        defer { model.stop() }
        let update = agent.receive!
        let empty = ClusterReport(snapshot: nil)
        precondition(empty.connections.isEmpty && empty.borrowing.fraction == nil)
        let hardware = Hardware(os: "darwin", arch: "arm64", cpu: "Apple silicon", gpu: "",
                                threads: 8, totalMiB: 4096, availableMiB: 3072)
        var idle = screen(enabled: false, offer: false)
        idle.hardware = hardware
        update(idle)
        let offline = ClusterReport(snapshot: model.snapshot)
        precondition(offline.peerCount == 0 && offline.connections.isEmpty && offline.setupCount == 0)
        precondition(offline.sharing.grantedMiB == 0 && offline.sharing.trackedMiB == 0)
        try renderClusterIfRequested(model, width: 477, scheme: .light, name: "idle")

        let mib = ClusterReport.mebibyte
        var layers = session("in", "active", known: true, mib: 768, remaining: 0,
                             workload: .stage, used: 701_023_232)
        layers.workerRSSBytes = 820 * mib
        layers.trusted = true
        layers.unlimited = true
        var test = session("out", "testing", key: newKey, mib: 512, used: 256 * mib, progress: 50)
        test.metrics = [LinkMetric(link: "wifi", rttMs: 1.75, p95Ms: 2.5, mibPerSec: 512.3, samples: 8, selected: true),
                        LinkMetric(link: "wired", rttMs: 0.1, p95Ms: 0.3, mibPerSec: 80.1, samples: 7, selected: false),
                        LinkMetric(link: "unknown", rttMs: 0, p95Ms: 0, mibPerSec: 0, samples: 0, selected: false)]
        test.hardware = Hardware(os: "linux", arch: "amd64", cpu: nil, gpu: nil, threads: 16,
                                 totalMiB: 65_536, availableMiB: nil)
        let compute = session("cpu", "active", key: peerKey, mib: 64, workload: .moe, peer: "cpu")
        let pending = session("pending", "verify", mib: 512)
        let expired = session("expired", "active", mib: 2048, remaining: 0)
        var connected = screen(layers, providers: [test, compute, pending, expired], limit: 1024)
        connected.hardware = hardware
        update(connected)
        let cluster = ClusterReport(snapshot: model.snapshot)
        precondition(cluster.connections.count == 3 && cluster.peerCount == 2 && cluster.setupCount == 1)
        precondition(cluster.storageCount == 1 && cluster.cpuCount == 1 && cluster.metalCount == 1)
        precondition(cluster.connections[0].sharing && !cluster.connections[1].sharing)
        precondition(cluster.sharing.grantedMiB == 768 && cluster.sharing.allocatedBytes == layers.used)
        precondition(cluster.borrowing.grantedMiB == 576 && cluster.borrowing.trackedMiB == 512)
        precondition(cluster.borrowing.fraction == 0.5 && cluster.connections[2].allocation == nil)
        precondition(cluster.connections[1].measurements.count == 2 && cluster.connections[0].measurements.isEmpty)
        try renderClusterIfRequested(model, width: 477, scheme: .light, name: "compact")
        try renderClusterIfRequested(model, width: 627, scheme: .dark, name: "regular")

        let storage = session("store", "active", mib: 128, workload: .blocks, used: 1024)
        let idleBank = session("bank", "active", mib: 384, workload: .qwen)
        let zero = ClusterReport(snapshot: screen(idleBank, storage))
        precondition(zero.sharing.fraction == 0 && zero.borrowing.allocatedBytes == 1024)
        precondition(ClusterReport.bytes(0) == "0 MiB" && ClusterReport.bytes(1024).contains("KiB"))
        let wrong = session("wrong", "active", mib: 1, used: 2 * mib)
        let invalid = ClusterReport(snapshot: screen(wrong, compute))
        precondition(invalid.sharing.fraction == nil && invalid.borrowing.fraction == nil)
        update(idle)
        precondition(ClusterReport(snapshot: model.snapshot).connections.isEmpty && agent.commands.isEmpty)
    }

    // Opt-in previews use the synthetic model above. No windows or real agents.
    @MainActor private static func renderClusterIfRequested(_ model: DiscoveryModel, width: CGFloat,
                                                            scheme: ColorScheme, name: String) throws {
        guard let directory = ProcessInfo.processInfo.environment["RAMO_DASHBOARD_PREVIEWS"] else { return }
        let view = ClusterDashboard(model: model, openSession: { _ in preconditionFailure() })
            .frame(width: width).padding(18)
            .background(scheme == .dark ? Color.black : Color.white)
            .environment(\.colorScheme, scheme)
            .tint(scheme == .dark ? RamoStyle.mint : RamoStyle.teal)
        let renderer = ImageRenderer(content: view)
        guard let image = renderer.cgImage else { preconditionFailure("Cannot render the cluster dashboard") }
        precondition(image.width == Int(width + 36) && image.height > 260)
        let url = URL(fileURLWithPath: directory, isDirectory: true).appendingPathComponent("\(name).png")
        let data = NSBitmapImageRep(cgImage: image).representation(using: .png, properties: [:])!
        try data.write(to: url, options: .withoutOverwriting)
        print("Rendered \(name) · \(image.width) × \(image.height)")
    }
}
