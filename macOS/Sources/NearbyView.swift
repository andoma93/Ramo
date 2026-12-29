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
        if workspace == .nearby {
            guard model.ready else { return model.pressure ? "Sharing paused" : "Starting Ramo" }
            guard !model.enabled.isEmpty else { return "No network selected" }
            guard model.browsing else { return "Browsing off" }
            let count = model.peers.filter(\.available).count
            if count == 0 { return "Searching nearby" }
            return count == 1 ? "1 computer found" : "\(count) computers found"
        }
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
            VStack(spacing: 0) {
                ScrollView {
                    sidebar.frame(maxWidth: .infinity, alignment: .leading)
                }
                if model.hasSessions || model.browsing || model.offering || !model.enabled.isEmpty {
                    Divider()
                    Button(role: .destructive) { model.reset(saveSettings: true) } label: {
                        Label("Stop all & disconnect", systemImage: "stop.circle")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.borderless)
                    .help("End all sessions and deselect every network")
                    .padding(16)
                }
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
                        if let items = model.snapshot?.clusterModels, !items.isEmpty {
                            Button { panel = .clusterModels } label: {
                                HStack(spacing: 7) {
                                    if items.contains(where: \.busy) {
                                        ProgressView().controlSize(.small).accessibilityLabel("Updating cluster models")
                                    } else {
                                        Image(systemName: "square.stack.3d.up").accessibilityHidden(true)
                                    }
                                    Text("Cluster models…").fontWeight(.medium)
                                }
                            }
                            .buttonStyle(.borderedProminent).controlSize(.large)
                            .help("Choose models for this Mac and trusted computers")
                        }
                    }
                    .padding(22)
                    if let task = model.snapshot?.generation, task.running {
                        HStack(spacing: 10) {
                            ProgressView().controlSize(.small).accessibilityLabel("Generating on two Macs")
                            Text(verbatim: task.status).font(.callout).monospacedDigit()
                                .fixedSize(horizontal: false, vertical: true)
                            Spacer()
                            Button("View progress") { panel = .clusterModels }
                            Button("Stop", role: .destructive) { model.stopGeneration() }
                        }
                        .padding(.horizontal, 22).padding(.bottom, 12)
                    }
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
                    } else if model.providers.isEmpty && model.snapshot?.incoming == nil && model.peers.isEmpty {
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
                    if model.providingBenchmark {
                        footer { WholeBenchmarkStatus(model: model) }
                    } else if workspace == .nearby, let pending = model.pending, pending.workload == .stage, model.accessError == nil {
                        footer {
                            Text("Review the checks above, then scroll down.")
                            Spacer()
                            Button {
                                proxy.scrollTo(pending.reviewKey, anchor: .bottom)
                            } label: {
                                Label("Show approval controls", systemImage: "arrow.down.circle")
                            }
                            .buttonStyle(.link)
                        }
                    } else if model.accessError != nil || model.snapshot?.retryAccess == true {
                        footer {
                            Label("Automatic access paused", systemImage: "exclamationmark.shield")
                            Spacer()
                            Button("Review access…") { panel = .devices }.buttonStyle(.link)
                        }
                    }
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

    @ViewBuilder
    private func footer<Content: View>(@ViewBuilder content: () -> Content) -> some View {
        Divider()
        HStack(content: content)
            .foregroundStyle(.secondary).font(.callout)
            .padding(.horizontal, 22).padding(.vertical, 14)
    }

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 14) {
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
            networks
            sharing
            Divider()
            VStack(alignment: .leading, spacing: 14) {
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
                Button { panel = .local } label: {
                    Label("Local model…", systemImage: "text.bubble")
                }
                .disabled(!model.ready || model.configuring || model.hasSessions || model.localRunActive ||
                          model.providingBenchmark || model.snapshot?.connecting == true)
                .help(model.hasSessions ? "End all sessions to run a local model" :
                          "Generate text on this Mac using a trusted Python environment")
                DisclosureGroup("Advanced") {
                    VStack(alignment: .leading, spacing: 12) {
                        Button { panel = .request(nil) } label: {
                            Label("Enter address…", systemImage: "plus")
                        }
                        .disabled(!model.canRequest)
                        .help("Use an address and port on a selected network")
                        hardwareDetails
                        if model.remembersSettings {
                            Text("Ramo restores your networks, sharing limit and switches on launch.")
                                .foregroundStyle(.secondary).font(.callout)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.top, 8)
                }
            }
            .buttonStyle(.plain).foregroundStyle(accent)
            .font(.system(size: 13, weight: .medium))
            if model.snapshot?.persistent == false {
                Text("Temporary identity. Pairings won’t be saved.").font(.callout).foregroundStyle(.secondary)
            }
        }
        .padding(20)
    }

    @ViewBuilder
    private var sharing: some View {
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
            if model.ready && model.budget.ceiling == 0 {
                Label(model.budget.pauseLabel, systemImage: "pause.circle")
            } else if model.ready, let limit = model.sharingLimit, limit > model.budget.ceiling {
                Label("Current maximum · \(Hardware.memory(model.budget.ceiling))", systemImage: "exclamationmark.triangle")
            }
            if model.hasSessions {
                Text("Changing network settings or the limit ends every session.")
            } else {
                Text("Offering shares your alias and software versions on selected networks.")
                if !model.savedPermissions.isEmpty && model.accessError == nil {
                    Text("Saved permissions apply while offering.")
                }
            }
            if model.offering && model.notificationWarning {
                Label("Alerts unavailable. Check Pending in this window.", systemImage: "bell.slash")
            }
        }
        .fixedSize(horizontal: false, vertical: true).font(.callout).foregroundStyle(.secondary)
    }

    @ViewBuilder
    private var hardwareDetails: some View {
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
                        Text("Local model files require a trusted Python environment. GGUF uses the CPU unless you approve Metal offload. CPU and GPU names stay on this Mac.")
                        Text("Current sharing capacity · \(model.budget.ceiling > 0 ? Hardware.memory(model.budget.ceiling) : model.budget.pauseLabel)")
                            .monospacedDigit()
                    }
                    .font(.callout).foregroundStyle(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
                }
                .padding(18).frame(width: 350)
            }
        }
    }

    private var networks: some View {
        DisclosureGroup {
            VStack(alignment: .leading, spacing: 15) {
                Text("Select only networks you trust. Ramo chooses a route from your selection for nearby requests.")
                    .font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                if !model.additionalLANs.isEmpty {
                    Button(model.offering ? "Offer on all local networks" : "Select all local networks") {
                        model.selectAllLANs()
                    }
                    .disabled(!model.ready)
                    .help("Add available LAN connections without changing your switches")
                }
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
        } label: {
            HStack {
                Text("Networks").fontWeight(.medium)
                Spacer()
                Text(networkSummary).foregroundStyle(.secondary).font(.callout)
            }
        }
    }

    private var networkSummary: String {
        if model.enabled.isEmpty { return "None" }
        if model.enabled.count == 1, let link = model.enabled.first {
            return model.label(link.id)
        }
        return "\(model.enabled.count) selected"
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
                Text("Select a network you trust. You can browse without offering memory.")
                Menu("Choose network") {
                    if !model.additionalLANs.isEmpty {
                        Button("Select all local networks") { model.selectAllLANs() }
                        Divider()
                    }
                    ForEach(model.networks) { link in
                        Button { model.setEnabled(link.id, true) } label: {
                            Label(model.label(link.id), systemImage: model.isWiFi(link.id) ? "wifi" : "cable.connector")
                        }
                        .disabled(!model.ready || link.address.isEmpty)
                    }
                }
                .fixedSize().controlSize(.large).padding(.top, 6)
            } else if !model.browsing {
                Text("Find nearby computers").font(RamoStyle.title).foregroundStyle(ink)
                Text("Ramo uses local discovery on your selected networks. Allow local network access if macOS asks.")
                Button("Start browsing") { model.setBrowsing(true) }
                    .buttonStyle(.borderedProminent).controlSize(.large).padding(.top, 6)
            } else {
                Text("Looking for computers").font(RamoStyle.title).foregroundStyle(ink)
                Text("Turn on Offer memory on the other computer and check that both use the same network.")
                Button("Enter address…") { panel = .request(nil) }
                    .buttonStyle(.link).disabled(!model.canRequest)
            }
        }
        .multilineTextAlignment(.center).frame(maxWidth: 360).padding(20)
        .fixedSize(horizontal: false, vertical: true)
    }

    private func peerCard(_ peer: PeerInfo) -> some View {
        let routes = peer.links.map { model.label($0) }
        let existing = model.providers.first { $0.peer == peer.id }
        return VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 12) {
                Image(systemName: "desktopcomputer").font(.title2).foregroundStyle(accent)
                    .frame(width: 44, height: 44).background(accent.opacity(0.10), in: RoundedRectangle(cornerRadius: 13))
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 4) {
                    Text(verbatim: peer.name).font(RamoStyle.title)
                        .foregroundStyle(ink).textSelection(.enabled)
                    if !peer.compatible {
                        Label("Incompatible protocol", systemImage: "exclamationmark.triangle")
                            .font(.callout.weight(.medium))
                    } else if !peer.available || routes.isEmpty {
                        Text("Unavailable").foregroundStyle(.secondary)
                    } else {
                        Text(verbatim: routes.count == 1 ? routes[0] : "Automatic · \(routes.count) networks")
                            .font(.callout).foregroundStyle(.secondary)
                    }
                }
                .fixedSize(horizontal: false, vertical: true)
                Spacer(minLength: 4)
                if let existing {
                    Text(existing.granted ? "Connected" : "Requested").font(.callout).foregroundStyle(accent)
                } else {
                    Button("Request…") { panel = .request(peer) }
                        .controlSize(.large)
                        .disabled(!model.canRequest(peer))
                        .help(peer.compatible ? "Review this connection" : "Use compatible Ramo versions on both computers.")
                        .accessibilityLabel("Request resources from \(peer.name)")
                }
            }
            DisclosureGroup {
                VStack(alignment: .leading, spacing: 4) {
                    Text(verbatim: peer.softwareSummary)
                    Text(verbatim: peer.protocolStatus)
                    if routes.count > 1 {
                        Text(verbatim: routes.joined(separator: "  ·  "))
                    }
                    Text("Compare fingerprints before you share.")
                }
                .frame(maxWidth: .infinity, alignment: .leading).padding(.top, 4)
                .monospacedDigit().textSelection(.enabled)
            } label: {
                Text("Details · Unverified listing")
            }
            .font(.callout).foregroundStyle(.secondary)
        }
        .padding(16).background(accent.opacity(0.035), in: RoundedRectangle(cornerRadius: 16))
        .overlay(RoundedRectangle(cornerRadius: 16).stroke(accent.opacity(0.18)))
    }
}
