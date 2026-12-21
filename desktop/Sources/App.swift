import SwiftUI

final class LabDelegate: NSObject, NSApplicationDelegate {
    weak var lab: Lab?
    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
    func applicationWillTerminate(_ notification: Notification) { lab?.stop() }
}

@main
struct WispellLabApp: App {
    @NSApplicationDelegateAdaptor(LabDelegate.self) var delegate
    @StateObject private var lab = Lab()
    var body: some Scene {
        Window("Wispell Lab", id: "lab") {
            Workbench(lab: lab).onAppear { delegate.lab = lab; NSApp.activate(ignoringOtherApps: true) }
        }.defaultSize(width: 1120, height: 788)
        .commands {
            CommandGroup(after: .newItem) {
                Button("载入 Wispell 1 模型…") { lab.chooseModel() }.keyboardShortcut("o").disabled(lab.busy)
            }
        }
    }
}
