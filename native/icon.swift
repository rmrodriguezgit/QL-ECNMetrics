import AppKit
for size in [16,32,128,256,512] {
    for scale in [1,2] {
        let n = size*scale
        let bitmap = NSBitmapImageRep(bitmapDataPlanes:nil,pixelsWide:n,pixelsHigh:n,bitsPerSample:8,samplesPerPixel:4,hasAlpha:true,isPlanar:false,colorSpaceName:.deviceRGB,bytesPerRow:0,bitsPerPixel:0)!
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep:bitmap)
        let context = NSGraphicsContext.current!.cgContext
        context.scaleBy(x:CGFloat(n)/100,y:CGFloat(n)/100)
        let shape = NSBezierPath(roundedRect:NSRect(x:5,y:5,width:90,height:90),xRadius:21,yRadius:21)
        NSGradient(starting:NSColor(red:0.15,green:0.24,blue:0.35,alpha:1),ending:NSColor(red:0.04,green:0.07,blue:0.13,alpha:1))!.draw(in:shape,angle:-70)
        NSColor(red:0.45,green:0.94,blue:0.81,alpha:1).set()
        for (x,y) in [(26,47),(39,34),(46,56),(59,45),(70,75),(74,59)] {
            NSBezierPath(ovalIn:NSRect(x:x-4,y:y-4,width:8,height:8)).fill()
        }
        let line = NSBezierPath()
        line.move(to:NSPoint(x:23,y:23))
        line.line(to:NSPoint(x:77,y:68))
        line.lineWidth = 5
        line.lineCapStyle = .round
        NSColor(red:0.78,green:0.69,blue:1,alpha:1).set()
        line.stroke()
        let file = "build/Icon.iconset/icon_\(size)x\(size)"+(scale==2 ? "@2x":"")+".png"
        try bitmap.representation(using:.png,properties:[:])!.write(to:URL(fileURLWithPath:file))
    }
}
