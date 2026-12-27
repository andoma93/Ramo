import SwiftUI

private enum Panel: Identifiable {
    case devices, quota, local, request(PeerInfo?)

    var id: String {
        switch self {
        case .devices: "devices"
        case .quota: "quota"
        case .local: "local"
        case .request(let peer): peer?.id ?? "manual"
        }
    }
}

@MainActor
struct NearbyView: View {
    @ObservedObject var model: DiscoveryModel
    @State private var panel: Panel?
    @State private var showingHardware = false

    var body: some View {
        HStack(spacing: 0) {
            sidebar.frame(width: 254).background(.regularMaterial)
            Divider()
            ScrollViewReader { proxy in
                VStack(alignment: .leading, spacing: 0) {
                    HStack(spacing: 12) {
                        VStack(alignment: .leading, spacing: 5) {
                            Text("Nearby").font(.largeTitle.bold()).accessibilityAddTraits(.isHeader)
                            HStack(spacing: 6) {
                                Circle().fill(model.browsing ? Color.green : Color.secondary)
                                    .frame(width: 7, height: 7).accessibilityHidden(true)
                                Text(model.browsing ? "Browsing selected networks" : "Browsing off")
                                    .foregroundStyle(.secondary)
                            }
                        }
                        Spacer()
                        if let pending = model.pending {
                            Button("Pending · \(pending.remaining) sec") { model.reviewPending() }
                                .monospacedDigit().buttonStyle(.borderedProminent)
                                .help("Jump to the incoming request")
                        }
                        Button { panel = .request(nil) } label: {
                            Label("Enter address…", systemImage: "plus")
                        }
                        .disabled(!model.canRequest)
                        .help("Use an address and port on a selected network")
                    }
                    .padding(22)
                    if !model.providers.isEmpty {
                        HStack(spacing: 10) {
                            Image(systemName: "memorychip").foregroundStyle(.teal)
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
                            .background(.teal.opacity(0.10), in: RoundedRectangle(cornerRadius: 10))
                            .padding(.horizontal, 22)
                            .padding(.bottom, 10)
                    }
                    if !model.hasSessions && model.peers.isEmpty {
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
                    }
                    Divider()
                    HStack {
                        if let pending = model.pending, pending.workload == .stage, model.accessError == nil {
                            Text("Review the checks above, then scroll down.")
                            Spacer()
                            Button {
                                proxy.scrollTo(pending.reviewKey, anchor: .bottom)
                            } label: {
                                Label("Show approval controls", systemImage: "arrow.down.circle")
                            }
                            .buttonStyle(.link)
                        } else if model.savedPermissions.isEmpty && model.accessError == nil && model.snapshot?.retryAccess != true {
                            Label("Review saved access in Fingerprint & devices. Keep sensitive data off shared devices.", systemImage: "lock")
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
                .onChange(of: model.providers.map(\.reviewKey)) { old, current in
                    guard model.pending == nil, let review = current.first(where: {
                        ["verify", "offer"].contains($0.state) && !old.contains($0)
                    }) else { return }
                    proxy.scrollTo(review, anchor: .top)
                }
                .onChange(of: model.review) { _, _ in
                    panel = nil
                    if let s = model.pending { proxy.scrollTo(s.reviewKey, anchor: .top) }
                }
                .onChange(of: model.pending?.reviewKey) { _, key in
                    if let key, key.workload == .stage { proxy.scrollTo(key, anchor: .top) }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .background(Color(nsColor: .textBackgroundColor))
        }
        .frame(minWidth: 760, idealWidth: 880, minHeight: 560, idealHeight: 640)
        .navigationTitle("Ramo")
        .sheet(item: $panel) { item in
            switch item {
            case .devices: DevicesSheet(model: model)
            case .quota: QuotaSheet(model: model)
            case .local: LocalModelSheet(model: model)
            case .request(let peer): RequestSheet(model: model, peer: peer)
            }
        }
        .onChange(of: model.ready) { _, ready in if !ready { panel = nil } }
    }

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 15) {
            HStack(spacing: 12) {
                Image(systemName: "desktopcomputer")
                    .font(.system(size: 21, weight: .medium)).foregroundStyle(.white)
                    .frame(width: 42, height: 42)
                    .background(.teal.gradient, in: RoundedRectangle(cornerRadius: 12))
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 3) {
                    Text("This Mac").font(.callout).foregroundStyle(.secondary)
                    Text(verbatim: model.alias).font(.headline).textSelection(.enabled)
                    if let hardware = model.snapshot?.hardware {
                        Button("CPU & memory…") { showingHardware = true }
                            .buttonStyle(.link).font(.callout)
                            .popover(isPresented: $showingHardware, arrowEdge: .trailing) {
                                VStack(alignment: .leading, spacing: 14) {
                                    Label("This Mac", systemImage: "desktopcomputer").font(.headline)
                                    HardwareRows(hardware: hardware, local: true)
                                    Divider()
                                    VStack(alignment: .leading, spacing: 7) {
                                        Label("CPU · Built-in benchmark and scheduler", systemImage: "cpu")
                                        if let name = model.metalName {
                                            Label("Metal device · \(name)", systemImage: "checkmark.circle")
                                                .foregroundStyle(.teal)
                                        }
                                        if let issue = model.expertIssue {
                                            Label(issue, systemImage: "minus.circle")
                                        } else {
                                            Label("Qwen3 sharing uses the built-in Metal helper. No extra setup is needed.", systemImage: "checkmark.circle")
                                                .foregroundStyle(.teal)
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
                }
            }
            VStack(alignment: .leading, spacing: 9) {
                Button { panel = .local } label: {
                    Label("Local model…", systemImage: "text.bubble")
                }
                .disabled(!model.ready || model.configuring || model.hasSessions || model.localRunActive || model.snapshot?.connecting == true)
                .help(model.hasSessions ? "End all sessions to run a local model" :
                          "Generate text on this Mac using a trusted Python environment")
                Button { panel = .devices } label: {
                    Label("Fingerprint & devices…", systemImage: "checkmark.shield")
                }
                .disabled(model.snapshot == nil)
            }
            .buttonStyle(.link)
            if model.snapshot?.persistent == false {
                Text("Temporary identity. Pairings won’t be saved.").font(.callout).foregroundStyle(.secondary)
            }
            Divider()
            VStack(alignment: .leading, spacing: 11) {
                Toggle("Browse nearby", isOn: Binding(get: { model.browsing }, set: { model.setBrowsing($0) }))
                Toggle("Offer memory", isOn: Binding(get: { model.offering }, set: { model.setOffering($0) }))
            }
            .toggleStyle(.switch).controlSize(.small)
            .disabled(!model.ready || model.enabled.isEmpty)
            Button { panel = .quota } label: {
                HStack {
                    Text("Sharing limit")
                    Spacer()
                    Text(Hardware.memory(model.sharingLimit)).monospacedDigit()
                    Image(systemName: "chevron.right").font(.caption)
                }
            }
            .buttonStyle(.borderless).disabled(!model.ready)
            VStack(alignment: .leading, spacing: 5) {
                if model.ready {
                    Text(model.budget.ceiling > 0 ?
                         "\(Hardware.memory(model.budget.availableMiB)) available · \(Hardware.memory(model.budget.ceiling)) max" :
                         model.budget.pauseLabel)
                        .monospacedDigit()
                }
                Text(model.hasSessions ? "Changing network settings or the limit ends every session." :
                        (model.savedPermissions.isEmpty || model.accessError != nil ? "Offering makes this Mac visible on selected networks." :
                            "Offering makes this Mac visible and enables saved permissions."))
            }
            .fixedSize(horizontal: false, vertical: true).font(.callout).foregroundStyle(.secondary)
            if model.offering && model.notificationWarning {
                Label("Alerts unavailable. Check Pending in this window.", systemImage: "bell.slash")
                    .font(.callout).fixedSize(horizontal: false, vertical: true)
            }
            Divider()
            Text("Networks").font(.headline)
            ScrollView {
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
            }
            if model.hasSessions || model.browsing || model.offering {
                Button("Stop all & disconnect", role: .destructive) { model.reset() }
                    .frame(maxWidth: .infinity)
                    .help("End all sessions and deselect every network")
            } else {
                Text("Select only networks you trust.").foregroundStyle(.secondary).font(.callout)
            }
        }
        .padding(20)
    }

    private var emptyState: some View {
        VStack(spacing: 12) {
            Image(systemName: model.enabled.isEmpty ? "network" : "dot.radiowaves.left.and.right")
                .font(.system(size: 38)).foregroundStyle(.teal).frame(width: 80, height: 80)
                .background(.teal.opacity(0.10), in: Circle()).accessibilityHidden(true)
            if !model.ready {
                Text(model.pressure ? "Paused for memory pressure" : "Waiting for Ramo").font(.title2.bold())
            } else if model.networks.isEmpty {
                Text("Connect to a network").font(.title2.bold())
                Text("Join Wi-Fi, plug in Ethernet, or set up a Thunderbolt bridge. This list updates automatically.")
            } else if model.enabled.isEmpty {
                Text("Choose a network").font(.title2.bold())
                Text("Select a trusted connection in the sidebar. Allow local network access if macOS asks. You can browse without offering memory.")
            } else if !model.browsing {
                Text("Find nearby computers").font(.title2.bold())
                Text("Ramo uses local discovery on your selected networks. Allow local network access if macOS asks.")
                Button("Start browsing") { model.setBrowsing(true) }
                    .buttonStyle(.borderedProminent).controlSize(.large).padding(.top, 6)
            } else {
                Text("Looking for computers").font(.title2.bold())
                Text("Turn on Offer memory on another computer on the same network. Check local network access on both Macs or enter an address directly.")
            }
        }
        .multilineTextAlignment(.center).frame(maxWidth: 340).padding(20)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private func peerCard(_ peer: PeerInfo) -> some View {
        let routes = peer.links.map { model.label($0) }.joined(separator: "  ·  ")
        return HStack(spacing: 12) {
            Image(systemName: "desktopcomputer").font(.title2).foregroundStyle(.secondary).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 5) {
                Text(verbatim: peer.name).font(.headline).textSelection(.enabled)
                Text(!peer.available ? "Unavailable" : (peer.compatible ? routes : "Incompatible version"))
                    .font(.callout).foregroundStyle(.secondary)
            }
            Spacer()
            Button("Request…") { panel = .request(peer) }
                .disabled(!model.canRequest(peer))
        }
        .padding(16).background(.quinary, in: RoundedRectangle(cornerRadius: 12))
        .overlay(RoundedRectangle(cornerRadius: 12).stroke(.quaternary))
    }
}
