import AppKit
import WebKit
import PDFKit
import CoreText
import UniformTypeIdentifiers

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
        app.addItem(withTitle:"Acerca de QL-ECNMetrics",action:#selector(NSApplication.orderFrontStandardAboutPanel(_:)),keyEquivalent:"")
        app.addItem(.separator())
        app.addItem(withTitle:"Salir de QL-ECNMetrics",action:#selector(NSApplication.terminate(_:)),keyEquivalent:"q")
        let edit = NSMenu(title:"Edición")
        main.addItem(withTitle:"Edición",action:nil,keyEquivalent:"").submenu = edit
        for (name,action,key) in [("Deshacer","undo:","z"),("Cortar","cut:","x"),("Copiar","copy:","c"),("Pegar","paste:","v"),("Seleccionar todo","selectAll:","a")] {
            edit.addItem(withTitle:name,action:Selector(action),keyEquivalent:key)
        }
        NSApp.mainMenu = main
        let config = WKWebViewConfiguration()
        config.userContentController.addScriptMessageHandler(self, contentWorld:.page, name:"regression")
        config.userContentController.addScriptMessageHandler(self, contentWorld:.page, name:"saveReport")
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
        let version = Bundle.main.object(forInfoDictionaryKey:"CFBundleShortVersionString") as? String ?? ""
        window.title = "QL-ECNMetrics v" + version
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
        if message.name == "saveReport" {
            let panel = NSSavePanel()
            panel.allowedContentTypes = [.pdf]
            panel.nameFieldStringValue = String(text.prefix(100)).replacingOccurrences(of:"/",with:"-") + ".pdf"
            panel.beginSheetModal(for:window) { [self] result in
                guard result == .OK, let url = panel.url else { replyHandler(false,nil); return }
                Task { @MainActor in
                    do {
                        try await self.writeReport(to:url)
                        replyHandler(true,nil)
                    } catch {
                        replyHandler(nil,error.localizedDescription)
                    }
                }
            }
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
    private func drawPageHeaderAndFooter(_ context:CGContext, version:String, page:Int, total:Int) {
        let teal = CGColor(red:0.02,green:0.43,blue:0.41,alpha:1)
        let ink = CGColor(red:0.12,green:0.21,blue:0.30,alpha:1)
        func label(_ text:String, at y:CGFloat, right:Bool = false, bold:Bool = false, size:CGFloat = 9) {
            let font = NSFont.systemFont(ofSize:size,weight:bold ? .semibold : .regular)
            let line = CTLineCreateWithAttributedString(NSAttributedString(string:text,attributes:[
                .font:font, .foregroundColor:NSColor(cgColor:bold ? teal : ink)!
            ]))
            let width = CGFloat(CTLineGetTypographicBounds(line,nil,nil,nil))
            context.textPosition = CGPoint(x:right ? 559-width : 36,y:y)
            CTLineDraw(line,context)
        }
        context.saveGState()
        context.setFillColor(CGColor(gray:0.83,alpha:1))
        for y: CGFloat in [46,797] { context.fill(CGRect(x:36,y:y,width:523,height:0.6)) }
        context.setFillColor(teal)
        context.fill(CGRect(x:36,y:797,width:46,height:2))
        label("QL-ECNMetrics",at:808,bold:true,size:11)
        label("INFORME ECONOMÉTRICO",at:809,right:true,size:8)
        label("QL-ECNMetrics  ·  v" + version,at:28)
        label("Página \(page) de \(total)",at:28,right:true,bold:true)
        context.restoreGState()
    }

    private struct ReportPage: Decodable {
        struct Link: Decodable {
            let top, height: CGFloat
            let target: Int
        }
        let top, height, width: CGFloat
        let links: [Link]
    }

    private func writeReport(to url:URL) async throws {
        let invalid = NSError(domain:"ECNMetrics",code:1,userInfo:[NSLocalizedDescriptionKey:"No se pudo generar el PDF del informe."])
        // A separate WebKit view keeps the report stable while the user scrolls or resizes.
        let snapshot = """
        (() => {
          const report = document.querySelector('.report-page');
          if (!report) return null;
          const css = Array.from(document.styleSheets, sheet =>
            Array.from(sheet.cssRules, rule => rule.cssText).join(' ')).join(' ');
          return '<!doctype html><html lang="es"><head><meta charset="utf-8"><style>'+css+
            '</style></head><body>'+ report.outerHTML +'</body></html>';
        })()
        """
        guard let html = try await web.evaluateJavaScript(snapshot) as? String else { throw invalid }
        let view = WKWebView(frame:NSRect(x:0,y:0,width:800,height:1100))
        view.mediaType = "print"
        view.loadHTMLString(html,baseURL:nil)
        for _ in 0..<250 {
            try await Task.sleep(for:.milliseconds(20))
            if !view.isLoading {break}
        }
        let printableWidth: CGFloat = 523
        let printableHeight: CGFloat = 736
        guard let script = Bundle.main.url(forResource:"paginate",withExtension:"js") else { throw invalid }
        let layout = "const printableWidth=\(printableWidth), printableHeight=\(printableHeight);\n"
            + (try String(contentsOf:script,encoding:.utf8))
        guard !view.isLoading, let layoutResult = try await view.evaluateJavaScript(layout) else {throw invalid}
        let pages = try JSONDecoder().decode([ReportPage].self, from:JSONSerialization.data(withJSONObject:layoutResult))
        guard !pages.isEmpty else { throw invalid }
        let buffer = NSMutableData()
        var paper = CGRect(x:0,y:0,width:595,height:842)
        guard let consumer = CGDataConsumer(data:buffer),
              let context = CGContext(consumer:consumer,mediaBox:&paper,nil) else { throw invalid }
        let version = Bundle.main.object(forInfoDictionaryKey:"CFBundleShortVersionString") as? String ?? ""
        for (index, sheet) in pages.enumerated() {
            let config = WKPDFConfiguration()
            config.rect = CGRect(x:0,y:sheet.top,width:sheet.width,height:sheet.height)
            let data = try await view.pdf(configuration:config)
            guard let page = PDFDocument(data:data)?.page(at:0)?.pageRef else {throw invalid}
            context.beginPDFPage(nil)
            drawPageHeaderAndFooter(context, version:version, page:index+1, total:pages.count)
            let scale = min(printableWidth / sheet.width, printableHeight / sheet.height)
            let left = (paper.width-sheet.width*scale)/2
            let top = paper.height - 53
            context.addDestination("page-\(index+1)" as CFString, at:CGPoint(x:0,y:paper.height))
            for link in sheet.links {
                let bounds = CGRect(x:left, y:top-(link.top+link.height)*scale,
                                    width:sheet.width*scale, height:link.height*scale)
                context.setDestination("page-\(link.target)" as CFString,for:bounds)
            }
            context.translateBy(x:left,y:top-sheet.height*scale)
            context.scaleBy(x:scale,y:scale)
            context.clip(to:CGRect(x:0,y:0,width:sheet.width,height:sheet.height))
            context.drawPDFPage(page)
            context.endPDFPage()
        }
        context.closePDF()
        guard let pdf = PDFDocument(data:buffer as Data), pdf.pageCount == pages.count,
              pdf.string?.contains("QL-ECNMetrics") == true else { throw invalid }
        try (buffer as Data).write(to:url,options:.atomic)
    }
    func webView(_ webView:WKWebView, printFrame frame:WKFrameInfo) {
        webView.printOperation(with:.shared).run()
    }
}
let desktop = Desktop()
NSApplication.shared.delegate = desktop
NSApplication.shared.setActivationPolicy(.regular)
NSApplication.shared.run()
