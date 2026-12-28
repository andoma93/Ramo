import AppKit
import Metal
import SystemConfiguration
import UserNotifications

enum MacSafety {
    // A display adapter name alone cannot establish that MLX can use Metal.
    static let metalName: String? = {
        #if arch(arm64)
        if let device = MTLCreateSystemDefaultDevice(), device.supportsFamily(.apple1) {
            return device.name
        }
        #endif
        return nil
    }()

    @MainActor static var canApprove: Bool {
        guard NSApp.isActive, let window = NSApp.keyWindow, window.isMainWindow,
              window.isVisible, !window.isMiniaturized else { return false }
        return unlocked
    }

    // The Settings window can be key while the discovery window stays main.
    @MainActor static var canApproveSettings: Bool {
        guard NSApp.isActive, let window = NSApp.keyWindow, window.sheetParent == nil,
              window.attachedSheet == nil, window.isVisible, !window.isMiniaturized else { return false }
        return unlocked
    }

    // A pressure event may arrive after launch. Check the current level before
    // resuming the user's saved network choices, even if the app opened idle.
    static var canRestore: Bool {
        var level: UInt32 = 0
        var size = MemoryLayout.size(ofValue: level)
        return unlocked && sysctlbyname("kern.memorystatus_vm_pressure_level", &level, &size, nil, 0) == 0 &&
            size == MemoryLayout.size(ofValue: level) && level == 1
    }

    // Promoting a paired device happens in the foreground devices sheet.
    // All incoming grant approvals still require the main window itself.
    @MainActor static var canApproveFromSheet: Bool {
        guard NSApp.isActive, let sheet = NSApp.keyWindow, let parent = sheet.sheetParent,
              sheet.isVisible, !sheet.isMiniaturized, sheet.attachedSheet == nil,
              parent === NSApp.mainWindow, parent.isMainWindow, parent.attachedSheet === sheet,
              parent.isVisible, !parent.isMiniaturized else { return false }
        return unlocked
    }

    private static var unlocked: Bool {
        guard let session = CGSessionCopyCurrentDictionary() as? [String: Any],
              session[kCGSessionOnConsoleKey] as? Bool == true,
              session[kCGSessionLoginDoneKey] as? Bool == true else { return false }
        // macOS may omit this additional flag while the screen is unlocked.
        return session["CGSSessionScreenIsLocked"] as? Bool != true
    }

    /// Approximate reclaimable headroom just before approval. Pressure events
    /// remain authoritative since the system budget can change immediately.
    static var availableMiB: Int {
        let host = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, host) }
        var stats = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: stats) / MemoryLayout<integer_t>.size)
        let result = withUnsafeMutablePointer(to: &stats) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        var pageSize: vm_size_t = 0
        // A kernel older than the SDK may return only the initial fields.
        // Match the agent and require all counters used in this estimate.
        guard result == KERN_SUCCESS,
              let offset = MemoryLayout<vm_statistics64_data_t>.offset(of: \.external_page_count),
              Int(count) * MemoryLayout<integer_t>.size >= offset + MemoryLayout.size(ofValue: stats.external_page_count),
              Int(count) * MemoryLayout<integer_t>.size <= MemoryLayout.size(ofValue: stats),
              host_page_size(host, &pageSize) == KERN_SUCCESS else { return 0 }
        let reclaimable = min(stats.inactive_count, stats.external_page_count)
        return (Int(stats.free_count) + Int(reclaimable)) * Int(pageSize) / 1_048_576
    }

    // Display labels only. The agent determines which links and addresses are eligible.
    static func linkNames() -> [String: String] {
        var names: [String: String] = [:]
        for adapter in SCNetworkInterfaceCopyAll() as? [SCNetworkInterface] ?? [] {
            guard let id = SCNetworkInterfaceGetBSDName(adapter) as String?,
                  let kind = SCNetworkInterfaceGetInterfaceType(adapter) as String? else { continue }
            switch kind {
            case "IEEE80211": names[id] = "Wi-Fi"
            case "Ethernet": names[id] = "Ethernet"
            case "Bridge": names[id] = "Wired bridge"
            default: break
            }
        }
        return names
    }
}

@MainActor
final class DesktopEvents: NSObject, UNUserNotificationCenterDelegate {
    private weak var model: DiscoveryModel?
    private var observers: [(NotificationCenter, NSObjectProtocol)] = []
    private var pressure: DispatchSourceMemoryPressure?
    private let center = UNUserNotificationCenter.current()
    private var pendingID: String?
    private var canNotify = false
    private var requestingPermission = false

    func start(_ model: DiscoveryModel) {
        self.model = model
        let workspace = NSWorkspace.shared.notificationCenter
        for name in [NSWorkspace.willSleepNotification, NSWorkspace.screensDidSleepNotification,
                     NSWorkspace.sessionDidResignActiveNotification, NSWorkspace.willPowerOffNotification] {
            observe(workspace, name) { $0.reset("Sharing stopped. Select a network to start again.") }
        }
        observe(DistributedNotificationCenter.default(), Notification.Name("com.apple.screenIsLocked")) {
            $0.reset("Sharing stopped when the screen locked.")
        }
        observe(NotificationCenter.default, NSApplication.willTerminateNotification) { $0.stop() }
        let source = DispatchSource.makeMemoryPressureSource(eventMask: [.normal, .warning, .critical], queue: .main)
        source.setEventHandler { [weak self] in
            guard let self, let pressure = self.pressure else { return }
            self.model?.setPressure(!pressure.data.intersection([.warning, .critical]).isEmpty)
        }
        pressure = source
        source.resume()
        center.delegate = self
        let review = UNNotificationAction(identifier: "Review", title: "Review", options: [.foreground])
        let decline = UNNotificationAction(identifier: "Decline", title: "Decline",
                                           options: [.destructive, .authenticationRequired])
        center.setNotificationCategories([UNNotificationCategory(identifier: "MemoryRequest",
            actions: [review, decline], intentIdentifiers: [], options: [])])
        center.removeAllPendingNotificationRequests()
        center.removeAllDeliveredNotifications()
    }

    private func observe(_ center: NotificationCenter, _ name: Notification.Name,
                         _ action: @escaping @MainActor (DiscoveryModel) -> Void) {
        let token = center.addObserver(forName: name, object: nil, queue: .main) { [weak self] _ in
            MainActor.assumeIsolated {
                if let model = self?.model { action(model) }
            }
        }
        observers.append((center, token))
    }

    // Restoring an existing offer must never open a permissions prompt.
    func checkNotificationAccess() {
        center.getNotificationSettings { [weak self] settings in
            let allowed = settings.authorizationStatus == .authorized || settings.authorizationStatus == .provisional
            DispatchQueue.main.async {
                guard let self, !self.requestingPermission, let model = self.model else { return }
                self.canNotify = allowed
                model.notificationWarning = !allowed
                self.updatePending(model.pending)
            }
        }
    }

    func requestPermission() {
        guard !requestingPermission else { return }
        requestingPermission = true
        center.requestAuthorization(options: [.alert, .sound]) { [weak self] allowed, _ in
            DispatchQueue.main.async {
                guard let self, let model = self.model else { return }
                self.requestingPermission = false
                self.canNotify = allowed
                model.notificationWarning = !allowed
                self.updatePending(model.pending)
            }
        }
    }

    func updatePending(_ request: Session?) {
        guard request?.id != pendingID else { return }
        if let old = pendingID {
            center.removePendingNotificationRequests(withIdentifiers: [old])
            center.removeDeliveredNotifications(withIdentifiers: [old])
            pendingID = nil
        }
        guard let request, canNotify else { return }
        pendingID = request.id
        let content = UNMutableNotificationContent()
        content.categoryIdentifier = "MemoryRequest"
        content.title = request.workload.notificationTitle
        content.body = request.notificationBody
        content.sound = .default
        center.add(UNNotificationRequest(identifier: request.id, content: content, trigger: nil)) { [weak self] error in
            guard error != nil else { return }
            DispatchQueue.main.async { self?.model?.notificationWarning = true }
        }
    }

    nonisolated func userNotificationCenter(_ center: UNUserNotificationCenter,
        willPresent notification: UNNotification,
        withCompletionHandler completionHandler: @escaping (UNNotificationPresentationOptions) -> Void) {
        completionHandler([.banner, .sound])
    }

    nonisolated func userNotificationCenter(_ center: UNUserNotificationCenter,
        didReceive response: UNNotificationResponse, withCompletionHandler completionHandler: @escaping () -> Void) {
        let id = response.notification.request.identifier
        let action = response.actionIdentifier
        DispatchQueue.main.async { [weak self] in
            defer { completionHandler() }
            guard let model = self?.model, model.pending?.id == id else { return }
            switch action {
            case "Decline": model.decline(id)
            case "Review", UNNotificationDefaultActionIdentifier:
                model.reviewPending()
                NSApp.activate()
                NSApp.mainWindow?.makeKeyAndOrderFront(nil)
            default: break
            }
        }
    }

    func stop() {
        updatePending(nil)
        center.delegate = nil
        for (center, token) in observers { center.removeObserver(token) }
        observers.removeAll()
        pressure?.cancel()
        pressure = nil
        model = nil
    }
}
