import AppKit
import WebKit

final class Desktop: NSObject, NSApplicationDelegate, WKNavigationDelegate, WKUIDelegate, WKDownloadDelegate, WKScriptMessageHandlerWithReply {
    let process = Process()
    let lifetime = Pipe()
    let output = Pipe()
    let session = UUID().uuidString
    let origin = URL(string:"http://127.0.0.1:43871/")!
    var window: NSWindow!
    var web: WKWebView!
    var ready = false
    var quitting = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        let main = NSMenu()
        let app = NSMenu()
        main.addItem(withTitle:"",action:nil,keyEquivalent:"").submenu = app
        app.addItem(withTitle:"Salir de QL-ECNMetrics",action:#selector(NSApplication.terminate(_:)),keyEquivalent:"q")
        let edit = NSMenu(title:"Edición")
        main.addItem(withTitle:"Edición",action:nil,keyEquivalent:"").submenu = edit
        for (name,action,key) in [("Deshacer","undo:","z"),("Cortar","cut:","x"),("Copiar","copy:","c"),("Pegar","paste:","v"),("Seleccionar todo","selectAll:","a")] {
            edit.addItem(withTitle:name,action:Selector(action),keyEquivalent:key)
        }
        NSApp.mainMenu = main
        let config = WKWebViewConfiguration()
        config.userContentController.addScriptMessageHandler(self, contentWorld:.page, name:"regression")
        let script = """
        const originalFetch = window.fetch.bind(window);
        window.fetch = (input,options={}) => {
          const url = new URL(input.url || input,location.href);
          if(url.origin===location.origin && url.pathname.startsWith('/api/')){
            const headers = new Headers(options.headers || input.headers);
            headers.set('X-ECN-Session','\(session)');
            options={...options,headers};
          }
          return originalFetch(input,options);
        };
        """
        config.userContentController.addUserScript(WKUserScript(source:script,injectionTime:.atDocumentStart,forMainFrameOnly:true))
        web = WKWebView(frame:.zero,configuration:config)
        web.navigationDelegate = self
        web.uiDelegate = self
        window = NSWindow(contentRect:NSRect(x:0,y:0,width:1330,height:850),styleMask:[.titled,.closable,.resizable,.miniaturizable],backing:.buffered,defer:false)
        window.title = "QL-ECNMetrics"
        window.appearance = NSAppearance(named:.darkAqua)
        window.contentMinSize = NSSize(width:1024,height:640)
        window.contentView = web
        window.center()
        window.setFrameAutosaveName("Studio")
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps:true)
        let resources = Bundle.main.resourceURL!
        process.executableURL = Bundle.main.executableURL!.deletingLastPathComponent().appendingPathComponent("node")
        process.arguments = [resources.appendingPathComponent("server.mjs").path]
        process.currentDirectoryURL = resources
        process.environment = ["NODE_ENV":"production","ECN_SESSION":session,"PORT":"43871"]
        process.standardInput = lifetime
        process.standardOutput = output
        output.fileHandleForReading.readabilityHandler = { [weak self] file in
            let data = file.availableData
            if data.isEmpty {file.readabilityHandler = nil;return}
            if String(decoding:data,as:UTF8.self).contains("READY 43871") {
                DispatchQueue.main.async { self?.load() }
            }
        }
        process.terminationHandler = { [weak self] _ in
            DispatchQueue.main.async { self?.failed() }
        }
        do { try process.run() } catch { failed() }
    }
    func userContentController(_ controller: WKUserContentController, didReceive message: WKScriptMessage, replyHandler: @escaping (Any?, String?) -> Void) {
        guard message.frameInfo.isMainFrame, message.frameInfo.request.url == origin,
              let text = message.body as? String, text.utf8.count <= 4_000_000 else {
            replyHandler(nil,"Entrada de regresión inválida.")
            return
        }
        DispatchQueue.global(qos:.userInitiated).async {
            let task = Process()
            task.executableURL = Bundle.main.executableURL!.deletingLastPathComponent().appendingPathComponent("ecn-fit")
            let input = Pipe(), result = Pipe()
            task.standardInput = input
            task.standardOutput = result
            task.standardError = result
            do {
                try task.run()
                try input.fileHandleForWriting.write(contentsOf:Data(text.utf8))
                try input.fileHandleForWriting.close()
                let response = String(decoding:result.fileHandleForReading.readDataToEndOfFile(),as:UTF8.self)
                task.waitUntilExit()
                DispatchQueue.main.async {
                    if task.terminationStatus == 0 {replyHandler(response,nil)}
                    else {replyHandler(nil,response)}
                }
            } catch {
                DispatchQueue.main.async {replyHandler(nil,error.localizedDescription)}
            }
        }
    }
    func load() {
        guard process.isRunning && !ready else {return}
        ready = true
        web.load(URLRequest(url:origin))
    }
    func failed() {
        if quitting {return}
        let alert = NSAlert()
        alert.messageText = "El servicio de análisis se ha detenido"
        alert.informativeText = "Comprueba que el puerto local 43871 esté disponible y vuelve a abrir la aplicación."
        alert.runModal()
        NSApp.terminate(nil)
    }
    func applicationShouldTerminateAfterLastWindowClosed(_ sender:NSApplication)->Bool {true}
    func applicationWillTerminate(_ notification:Notification) {
        quitting = true
        if process.isRunning {process.terminate()}
    }
    func webView(_ webView:WKWebView, decidePolicyFor action:WKNavigationAction, decisionHandler:@escaping (WKNavigationActionPolicy)->Void) {
        if action.shouldPerformDownload { decisionHandler(.download);return }
        decisionHandler(action.request.url == origin ? .allow : .cancel)
    }
    func webView(_ webView: WKWebView, navigationAction: WKNavigationAction, didBecome download: WKDownload) {download.delegate = self}
    func download(_ download:WKDownload, decideDestinationUsing response:URLResponse, suggestedFilename:String, completionHandler:@escaping (URL?)->Void) {
        let panel = NSSavePanel()
        panel.nameFieldStringValue = suggestedFilename
        panel.beginSheetModal(for:window){ result in completionHandler(result == .OK ? panel.url : nil) }
    }
    func webView(_ webView:WKWebView, runOpenPanelWith parameters:WKOpenPanelParameters, initiatedByFrame frame:WKFrameInfo, completionHandler:@escaping ([URL]?)->Void) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.beginSheetModal(for:window){result in completionHandler(result == .OK ? panel.urls : nil)}
    }
    func webView(_ webView:WKWebView, runJavaScriptConfirmPanelWithMessage message:String, initiatedByFrame frame:WKFrameInfo, completionHandler:@escaping (Bool)->Void) {
        let alert = NSAlert()
        alert.messageText = message
        alert.addButton(withTitle:"Aceptar")
        alert.addButton(withTitle:"Cancelar")
        completionHandler(alert.runModal() == .alertFirstButtonReturn)
    }
    func webView(_ webView:WKWebView, printFrame frame:WKFrameInfo) {
        webView.printOperation(with:.shared).run()
    }
}
let desktop = Desktop()
NSApplication.shared.delegate = desktop
NSApplication.shared.setActivationPolicy(.regular)
NSApplication.shared.run()
