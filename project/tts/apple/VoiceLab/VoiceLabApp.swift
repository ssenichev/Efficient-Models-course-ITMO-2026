import SwiftUI

@main
struct VoiceLabApp: App {
    @StateObject private var controller = VoiceController()

    var body: some Scene {
        WindowGroup {
            ContentView(controller: controller)
                .task { controller.runAutomationIfRequested() }
                #if os(macOS)
                .frame(minWidth: 570, minHeight: 710)
                #endif
        }
        #if os(macOS)
        .defaultSize(width: 690, height: 850)
        #endif
    }
}
