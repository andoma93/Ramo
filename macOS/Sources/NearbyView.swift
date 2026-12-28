import SwiftUI

// Keep the app's visual identity independent of the system's accent setting.
enum RamoStyle {
    static let pine = Color(red: 16 / 255, green: 59 / 255, blue: 51 / 255)
    static let mint = Color(red: 129 / 255, green: 246 / 255, blue: 196 / 255)
    static let teal = Color(red: 8 / 255, green: 123 / 255, blue: 100 / 255)
    static let heading = Font.system(size: 27, weight: .bold, design: .rounded)
    static let title = Font.system(.title2, design: .rounded, weight: .bold)
}

private struct RamoMark: View {
    let size: CGFloat
    private static let artwork = Bundle.main.url(forResource: "Mark", withExtension: "png")
        .flatMap { NSImage(contentsOf: $0) }
    var body: some View {
        if let artwork = Self.artwork {
            Image(nsImage: artwork).resizable().interpolation(.high).scaledToFit()
                .frame(width: size, height: size)
                .accessibilityHidden(true)
        } else {
            Image(systemName: "point.3.connected.trianglepath.dotted").font(.title2)
                .frame(width: size, height: size).foregroundStyle(RamoStyle.mint)
                .background(RamoStyle.pine, in: RoundedRectangle(cornerRadius: size * 0.22))
                .accessibilityHidden(true)
        }
    }
}

private struct NetworkIllustration: View {
    let accent: Color
    var body: some View {
        ZStack {
            ForEach([116.0, 174.0], id: \.self) { side in
                Circle().stroke(accent.opacity(0.14), lineWidth: 1)
                    .frame(width: side, height: side)
            }
            Circle().fill(accent.opacity(0.06)).frame(width: 116, height: 116)
            Path { path in
                path.move(to: CGPoint(x: 28, y: 58))
                path.addLine(to: CGPoint(x: 136, y: 90))
                path.addLine(to: CGPoint(x: 244, y: 51))
                path.move(to: CGPoint(x: 136, y: 90))
                path.addLine(to: CGPoint(x: 210, y: 153))
            }
            .stroke(accent.opacity(0.55), style: StrokeStyle(lineWidth: 2, lineCap: .round, dash: [2, 6]))
            node("desktopcomputer").offset(x: -108, y: -32)
            node("laptopcomputer").offset(x: 108, y: -39)
            node("memorychip").offset(x: 74, y: 63)
            RamoMark(size: 68).shadow(color: RamoStyle.pine.opacity(0.16), radius: 8, y: 5)
        }
        .frame(width: 272, height: 180).accessibilityHidden(true)
    }

    private func node(_ symbol: String) -> some View {
        Image(systemName: symbol).font(.system(size: 19, weight: .medium))
            .foregroundStyle(accent).frame(width: 44, height: 44)
            .background(Color(nsColor: .textBackgroundColor), in: Circle())
            .overlay(Circle().stroke(accent.opacity(0.26)))
    }
}

private enum Panel: Identifiable {
    case devices, clusterModels, quota, local, request(PeerInfo?)

    var id: String {
        switch self {
        case .devices: "devices"
        case .clusterModels: "clusterModels"
        case .quota: "quota"
        case .local: "local"
        case .request(let peer): peer?.id ?? "manual"
        }
    }
}

private enum Workspace {
    case nearby, cluster
}

@MainActor
struct NearbyView: View {
    @Environment(\.colorScheme) private var scheme
    private var accent: Color { scheme == .dark ? RamoStyle.mint : RamoStyle.teal }
    private var ink: Color { scheme == .dark ? .primary : RamoStyle.pine }
    @ObservedObject var model: DiscoveryModel
    @State private var panel: Panel?
    @State private var queuedRequest: (@MainActor () -> Void)?
    @State private var showingHardware = false
    @State private var workspace = Workspace.nearby
    @State private var targetSession: String?

    private var status: String {
        if workspace == .nearby { return model.browsing ? "Browsing selected networks" : "Browsing off" }
        guard model.ready else { return "Updates paused" }
        let report = ClusterReport(snapshot: model.snapshot)
        let count = report.connections.count
        let sessions = count == 1 ? "1 session" : "\(count) sessions"
        let peers = report.peerCount == 1 ? "1 peer" : "\(report.peerCount) peers"
        return "Live · \(sessions) · \(peers)"
    }

    private func showNearby(_ session: Session? = nil) {
        targetSession = session?.id
        workspace = .nearby
    }

    private func jump(_ key: Session.ReviewKey, in proxy: ScrollViewProxy) {
        if workspace == .cluster {
            targetSession = key.id
            workspace = .nearby
        } else {
            proxy.scrollTo(key, anchor: .top)
        }
    }

    var body: some View {
        HStack(spacing: 0) {
            ScrollView {
                sidebar.frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(width: 268)
            .background(accent.opacity(scheme == .dark ? 0.045 : 0.055))
            .background(Color(nsColor: .textBackgroundColor))
            Rectangle().fill(accent.opacity(0.13)).frame(width: 1)
                .background(Color(nsColor: .textBackgroundColor))
            ScrollViewReader { proxy in
                VStack(alignment: .leading, spacing: 0) {
                    HStack(spacing: 12) {
                        VStack(alignment: .leading, spacing: 5) {
                            Text(workspace == .nearby ? "Nearby" : "Cluster")
                                .font(RamoStyle.heading).foregroundStyle(ink).accessibilityAddTraits(.isHeader)
                            HStack(spacing: 6) {
                                Circle().fill((workspace == .nearby ? model.browsing : model.ready) ? accent : Color.secondary)
                                    .frame(width: 7, height: 7).accessibilityHidden(true)
                                Text(status).font(.callout).monospacedDigit().foregroundStyle(.secondary)
                            }
                        }
                        Spacer()
                        if let pending = model.pending {
                            Button("Pending · \(pending.remaining) sec") { model.reviewPending() }
                                .monospacedDigit().buttonStyle(.borderedProminent)
                                .help("Jump to the incoming request")
                        }
                        if workspace == .nearby {
                            Button { panel = .request(nil) } label: {
                                Label("Enter address…", systemImage: "plus")
                            }
                            .disabled(!model.canRequest)
                            .controlSize(.large)
                            .help("Use an address and port on a selected network")
                        } else {
                            Button("Nearby") { showNearby() }
                                .controlSize(.large)
                                .help("Manage connections and requests")
                        }
                    }
                    .padding(22)
                    if workspace == .nearby && !model.providers.isEmpty {
                        HStack(spacing: 10) {
                            Image(systemName: "memorychip").foregroundStyle(accent)
                            Text("\(model.borrowedMiB == 0 ? "0 MiB" : Hardware.memory(model.borrowedMiB)) granted").fontWeight(.semibold)
                            Spacer()
                            Text("\(model.providers.count) of \(DiscoveryModel.providerLimit) provider slots")
                                .font(.callout).foregroundStyle(.secondary)
                        }
                        .monospacedDigit().padding(.horizontal, 22).padding(.bottom, 12)
                    }
                    if !model.notice.isEmpty {
                        Label(model.notice, systemImage: "info.circle")
                            .textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                            .padding(12)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .background(accent.opacity(0.10), in: RoundedRectangle(cornerRadius: 10))
                            .padding(.horizontal, 22)
                            .padding(.bottom, 10)
                    }
                    if workspace == .cluster {
                        ScrollView {
                            ClusterDashboard(model: model, openSession: showNearby)
                                .padding(.horizontal, 22).padding(.bottom, 20)
                        }
                    } else if !model.hasSessions && model.peers.isEmpty {
                        emptyState
                    } else {
                        ScrollView {
                            LazyVStack(alignment: .leading, spacing: 14) {
                                if let session = model.snapshot?.incoming {
                                    SessionCard(model: model, session: session, incoming: true)
                                        .id(session.reviewKey)
                                }
                                ForEach(model.providers.sorted { !$0.granted && $1.granted }) { session in
                                    SessionCard(model: model, session: session, incoming: false)
                                        .id(session.reviewKey)
                                }
                                ForEach(model.peers) { peer in
                                    peerCard(peer)
                                }
                            }
                            .padding(.horizontal, 22)
                            .padding(.vertical, 8)
                        }
                        .scrollIndicators(model.pending == nil ? .automatic : .visible)
                        .onAppear {
                            guard let targetSession else { return }
                            self.targetSession = nil
                            if let incoming = model.snapshot?.incoming, incoming.id == targetSession {
                                proxy.scrollTo(incoming.reviewKey, anchor: .top)
                            } else if let other = model.providers.first(where: { $0.id == targetSession }) {
                                proxy.scrollTo(other.reviewKey, anchor: .top)
                            }
                        }
                    }
                    Divider()
                    HStack {
                        if model.providingBenchmark {
                            WholeBenchmarkStatus(model: model)
                        } else if workspace == .nearby, let pending = model.pending, pending.workload == .stage, model.accessError == nil {
                            Text("Review the checks above, then scroll down.")
                            Spacer()
                            Button {
                                proxy.scrollTo(pending.reviewKey, anchor: .bottom)
                            } label: {
                                Label("Show approval controls", systemImage: "arrow.down.circle")
                            }
                            .buttonStyle(.link)
                        } else if model.savedPermissions.isEmpty && model.accessError == nil && model.snapshot?.retryAccess != true {
                            Label("Compare fingerprints before you share.", systemImage: "lock")
                            Spacer()
                            Button("Devices…") { panel = .devices }.buttonStyle(.link)
                                .disabled(model.snapshot == nil)
                        } else {
                            Label(model.accessError == nil ? "Saved permissions · \(model.savedPermissions.count)" :
                                  "Automatic access paused", systemImage: "checkmark.shield")
                            Spacer()
                            Button("Review access…") { panel = .devices }.buttonStyle(.link)
                        }
                    }
                    .foregroundStyle(.secondary).font(.callout)
                    .padding(.horizontal, 22).padding(.vertical, 14)
                }
                .onChange(of: model.providers.filter { !model.submitted($0) }.map(\.reviewKey)) { old, current in
                    guard model.pending == nil, let review = current.first(where: {
                        ["verify", "offer"].contains($0.state) && !old.contains($0)
                    }) else { return }
                    jump(review, in: proxy)
                }
                .onChange(of: model.review) { _, _ in
                    panel = nil
                    if let s = model.pending { jump(s.reviewKey, in: proxy) }
                }
                .onChange(of: model.pending?.reviewKey) { _, key in
                    if let key, key.workload == .stage { jump(key, in: proxy) }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .background(LinearGradient(colors: [accent.opacity(0.025), .clear], startPoint: .top, endPoint: .center))
            .background(Color(nsColor: .textBackgroundColor))
        }
        .frame(minWidth: 790, idealWidth: 940, minHeight: 570, idealHeight: 670)
        .tint(accent)
        .navigationTitle("Ramo")
        .sheet(item: $panel, onDismiss: {
            // Return focus to the main window before a fast TLS response can
            // reach the foreground check for a trusted reconnection.
            let request = queuedRequest
            queuedRequest = nil
            request?()
        }) { item in
            switch item {
            case .devices: DevicesSheet(model: model)
            case .clusterModels: DevicesSheet(model: model, showingModels: true)
            case .quota: QuotaSheet(model: model)
            case .local: LocalModelSheet(model: model)
            case .request(let peer): RequestSheet(model: model, peer: peer, queuedRequest: $queuedRequest)
            }
        }
        .onChange(of: model.ready) { _, ready in if !ready { panel = nil } }
    }

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 16) {
            HStack(spacing: 12) {
                RamoMark(size: 44)
                VStack(alignment: .leading, spacing: 3) {
                    Text("Ramo").font(RamoStyle.heading).tracking(-0.7).foregroundStyle(ink)
                    Text(verbatim: model.alias).font(.callout.monospacedDigit()).foregroundStyle(.secondary)
                        .textSelection(.enabled).accessibilityLabel("This Mac, \(model.alias)")
                }
            }
            Picker("Workspace", selection: $workspace) {
                Text("Nearby").tag(Workspace.nearby)
                Text("Cluster").tag(Workspace.cluster)
            }
            .pickerStyle(.segmented).labelsHidden().controlSize(.large)
            .accessibilityLabel("Workspace")
            Divider()
            VStack(alignment: .leading, spacing: 12) {
                if let hardware = model.snapshot?.hardware {
                    Button { showingHardware = true } label: {
                        Label("CPU & memory…", systemImage: "cpu")
                    }
                        .popover(isPresented: $showingHardware, arrowEdge: .trailing) {
                            VStack(alignment: .leading, spacing: 14) {
                                Label("This Mac", systemImage: "desktopcomputer").font(.headline)
                                HardwareRows(hardware: hardware, local: true)
                                Divider()
                                VStack(alignment: .leading, spacing: 7) {
                                    Label("CPU · Built-in benchmark and scheduler", systemImage: "cpu")
                                    if let name = model.metalName {
                                        Label("Metal device · \(name)", systemImage: "checkmark.circle")
                                            .foregroundStyle(accent)
                                    }
                                    if let issue = model.expertIssue {
                                        Label(issue, systemImage: "minus.circle")
                                    } else {
                                        Label("Qwen3 sharing uses the built-in Metal helper. No extra setup is needed.", systemImage: "checkmark.circle")
                                            .foregroundStyle(accent)
                                    }
                                    Text("Local text generation requires a trusted Python environment. GGUF uses the CPU by default. GPU offload requires Metal support in llama.cpp and separate approval. CPU and GPU names stay on this Mac.")
                                    Text("Current sharing capacity · \(model.budget.ceiling > 0 ? Hardware.memory(model.budget.ceiling) : model.budget.pauseLabel)")
                                        .monospacedDigit()
                                }
                                .font(.callout).foregroundStyle(.secondary)
                                .fixedSize(horizontal: false, vertical: true)
                            }
                            .padding(18).frame(width: 350)
                        }
                }
                Button { panel = .local } label: {
                    Label("Local model…", systemImage: "text.bubble")
                }
                .disabled(!model.ready || model.configuring || model.hasSessions || model.localRunActive ||
                          model.providingBenchmark || model.snapshot?.connecting == true)
                .help(model.hasSessions ? "End all sessions to run a local model" :
                          "Generate text on this Mac using a trusted Python environment")
                if let items = model.snapshot?.clusterModels, !items.isEmpty {
                    Button { panel = .clusterModels } label: {
                        HStack {
                            Label("Cluster models…", systemImage: "square.stack.3d.up")
                            if items.contains(where: \.busy) {
                                Spacer()
                                ProgressView().controlSize(.small).accessibilityLabel("Updating cluster models")
                            }
                        }
                    }
                    .help("Manage local model files and access for the SDK and trusted computers")
                }
                Button { panel = .devices } label: {
                    HStack {
                        Label("Fingerprint & devices…", systemImage: "checkmark.shield")
                        if !model.trustedComputers.isEmpty {
                            Spacer()
                            Text("\(model.trustedComputers.count)").font(.caption.bold()).monospacedDigit()
                                .padding(.horizontal, 7).padding(.vertical, 3)
                                .background(accent.opacity(0.12), in: Capsule())
                                .accessibilityLabel("\(model.trustedComputers.count) trusted computers")
                        }
                    }
                }
                .disabled(model.snapshot == nil)
            }
            .buttonStyle(.plain)
            .foregroundStyle(accent)
            .font(.system(size: 13, weight: .medium))
            if model.snapshot?.persistent == false {
                Text("Temporary identity. Pairings won’t be saved.").font(.callout).foregroundStyle(.secondary)
            }
            Divider()
            VStack(alignment: .leading, spacing: 11) {
                Toggle(isOn: Binding(get: { model.browsing }, set: { model.setBrowsing($0) })) {
                    Text("Browse nearby").frame(maxWidth: .infinity, alignment: .leading)
                }
                Toggle(isOn: Binding(get: { model.offering }, set: { model.setOffering($0) })) {
                    Text("Offer memory").frame(maxWidth: .infinity, alignment: .leading)
                }
                .help("Share this Mac’s temporary alias, Ramo version, macOS version and protocol version on selected networks.")
            }
            .toggleStyle(.switch).controlSize(.small)
            .disabled(!model.ready || model.enabled.isEmpty)
            if model.remembersSettings {
                Text("Ramo restores these switches, networks and the sharing limit on launch. Leave Offer memory on to resume sharing.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            }
            Button { panel = .quota } label: {
                VStack(alignment: .leading, spacing: 8) {
                    HStack {
                        Text("Sharing limit").fontWeight(.medium)
                        Spacer()
                        Text(Hardware.memory(model.sharingLimit)).font(.headline.monospacedDigit())
                        Image(systemName: "chevron.right").font(.caption)
                    }
                    if model.ready && model.budget.ceiling > 0 {
                        let fraction = Double(model.sharingLimit ?? 0) / Double(model.budget.ceiling)
                        GeometryReader { area in
                            Capsule().fill(accent.opacity(0.14))
                                .overlay(alignment: .leading) {
                                    Capsule().fill(fraction > 1 ? Color.orange : accent)
                                        .frame(width: area.size.width * min(1, max(0, fraction)))
                                }
                        }
                        .frame(height: 5)
                        .accessibilityHidden(true)
                    }
                }
                .padding(12)
                .background(accent.opacity(0.075), in: RoundedRectangle(cornerRadius: 11))
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain).foregroundStyle(ink).disabled(!model.ready)
            .accessibilityLabel("Sharing limit")
            .accessibilityValue(Hardware.memory(model.sharingLimit))
            VStack(alignment: .leading, spacing: 5) {
                if model.ready {
                    Text(model.budget.ceiling > 0 ?
                         "\(Hardware.memory(model.budget.availableMiB)) available · \(Hardware.memory(model.budget.ceiling)) max" :
                         model.budget.pauseLabel)
                        .monospacedDigit()
                }
                if model.hasSessions {
                    Text("Changing network settings or the limit ends every session.")
                } else {
                    Text("Offering announces this Mac’s alias, Ramo, macOS and protocol versions on selected networks.")
                    if !model.savedPermissions.isEmpty && model.accessError == nil {
                        Text("Offering enables saved permissions.")
                    }
                }
            }
            .fixedSize(horizontal: false, vertical: true).font(.callout).foregroundStyle(.secondary)
            if model.offering && model.notificationWarning {
                Label("Alerts unavailable. Check Pending in this window.", systemImage: "bell.slash")
                    .font(.callout).fixedSize(horizontal: false, vertical: true)
            }
            Divider()
            Text("Networks").font(.system(.headline, design: .rounded)).foregroundStyle(ink)
            VStack(alignment: .leading, spacing: 15) {
                ForEach(model.networks) { link in
                    Toggle(isOn: Binding(get: { link.enabled }, set: { model.setEnabled(link.id, $0) })) {
                        HStack(alignment: .firstTextBaseline, spacing: 6) {
                            Image(systemName: model.isWiFi(link.id) ? "wifi" : "cable.connector")
                                .frame(width: 18).foregroundStyle(.secondary).accessibilityHidden(true)
                            VStack(alignment: .leading, spacing: 3) {
                                Text(verbatim: model.label(link.id)).fontWeight(.medium)
                                if link.enabled {
                                    Text(verbatim: link.address).textSelection(.enabled)
                                    if link.port > 0 { Text("Port \(String(link.port))").textSelection(.enabled) }
                                }
                            }
                            .font(.callout).fixedSize(horizontal: false, vertical: true)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .toggleStyle(.checkbox).disabled(!model.ready || link.address.isEmpty)
                }
                if model.networks.isEmpty {
                    Text(model.snapshot == nil ? "Waiting for agent" : "No local connections found")
                        .foregroundStyle(.secondary)
                }
            }
            .padding(3).frame(maxWidth: .infinity, alignment: .leading)
            if model.hasSessions || model.browsing || model.offering {
                Button("Stop all & disconnect", role: .destructive) { model.reset(saveSettings: true) }
                    .frame(maxWidth: .infinity)
                    .help("End all sessions and deselect every network")
            } else {
                Text("Select only networks you trust.").foregroundStyle(.secondary).font(.callout)
            }
        }
        .padding(20)
    }

    private var emptyState: some View {
        ViewThatFits(in: .vertical) {
            emptyContent(illustrated: true)
            ScrollView { emptyContent(illustrated: false) }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func emptyContent(illustrated: Bool) -> some View {
        VStack(spacing: 12) {
            if illustrated { NetworkIllustration(accent: accent).padding(.bottom, 6) }
            if !model.ready {
                Text(model.pressure ? "Paused for memory pressure" : "Waiting for Ramo").font(RamoStyle.title).foregroundStyle(ink)
            } else if model.networks.isEmpty {
                Text("Connect to a network").font(RamoStyle.title).foregroundStyle(ink)
                Text("Join Wi-Fi, plug in Ethernet, or set up a Thunderbolt bridge. This list updates automatically.")
            } else if model.enabled.isEmpty {
                Text("Choose a network").font(RamoStyle.title).foregroundStyle(ink)
                Text("Select a trusted connection in the sidebar. Allow local network access if macOS asks. You can browse without offering memory.")
            } else if !model.browsing {
                Text("Find nearby computers").font(RamoStyle.title).foregroundStyle(ink)
                Text("Ramo uses local discovery on your selected networks. Allow local network access if macOS asks.")
                Button("Start browsing") { model.setBrowsing(true) }
                    .buttonStyle(.borderedProminent).controlSize(.large).padding(.top, 6)
            } else {
                Text("Looking for computers").font(RamoStyle.title).foregroundStyle(ink)
                Text("Turn on Offer memory on another computer on the same network. Check local network access on both Macs or enter an address directly.")
            }
        }
        .multilineTextAlignment(.center).frame(maxWidth: 360).padding(20)
        .fixedSize(horizontal: false, vertical: true)
    }

    private func peerCard(_ peer: PeerInfo) -> some View {
        let routes = peer.links.map { model.label($0) }.joined(separator: "  ·  ")
        return HStack(spacing: 12) {
            Image(systemName: "desktopcomputer").font(.title2).foregroundStyle(accent)
                .frame(width: 46, height: 46).background(accent.opacity(0.10), in: RoundedRectangle(cornerRadius: 13))
                .accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 5) {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(verbatim: peer.name).font(.system(.headline, design: .rounded))
                        .foregroundStyle(ink).textSelection(.enabled)
                    Text("Unverified listing").font(.caption).foregroundStyle(.secondary)
                }
                Text(verbatim: peer.softwareSummary).font(.callout).monospacedDigit()
                Label(peer.protocolStatus, systemImage: peer.compatible ? "arrow.left.arrow.right" : "exclamationmark.triangle")
                    .font(.callout.weight(.medium)).foregroundStyle(peer.compatible ? accent : Color.primary)
                Text(verbatim: peer.available ? routes : "Unavailable")
                    .font(.callout).foregroundStyle(.secondary)
            }
            .fixedSize(horizontal: false, vertical: true)
            Spacer()
            Button("Request…") { panel = .request(peer) }
                .buttonStyle(.borderedProminent).controlSize(.large)
                .disabled(!model.canRequest(peer))
                .help(peer.compatible ? "Review this connection" : "Use compatible Ramo versions on both computers.")
        }
        .padding(16).background(accent.opacity(0.035), in: RoundedRectangle(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).stroke(accent.opacity(0.18)))
    }
}
