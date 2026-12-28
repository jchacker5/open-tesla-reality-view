import AppKit
import SwiftUI

/// Drag-and-drop Mac launcher for `otrv reality`. Parses PROGRESS lines from the CLI.
/// Build on Apple silicon: `tools/RealityView/build.sh`. Not compiled in Linux CI.
@main
struct RealityViewApp: App {
    @StateObject private var job = Job()
    var body: some Scene {
        WindowGroup("Reality View") {
            ContentView().environmentObject(job)
                .frame(minWidth: 420, minHeight: 360)
        }
        .windowResizability(.contentSize)
    }
}

final class Job: ObservableObject {
    @Published var status = "Drop a TeslaCam folder, or a reconstructed work name"
    @Published var log = ""
    @Published var progress = 0.0
    @Published var busy = false
    @Published var name = "drive1"
    private var process: Process?

    var repo: URL {
        if let raw = Bundle.main.object(forInfoDictionaryKey: "RealityRepo") as? String, !raw.isEmpty {
            return URL(fileURLWithPath: raw)
        }
        return URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    }

    func append(_ line: String) {
        log += line + "\n"
        if line.hasPrefix("PROGRESS ") {
            let parts = line.split(separator: " ")
            if parts.count >= 2, let frac = parts[1].split(separator: "/").first, let a = Double(frac),
               let b = Double(parts[1].split(separator: "/").last ?? "1")
            {
                progress = b > 0 ? a / b : 0
            }
            status = parts.dropFirst(2).joined(separator: " ")
        }
    }

    func run(clip: String? = nil, skipRecon: Bool = true) {
        guard !busy else { return }
        busy = true
        log = ""
        status = "Starting"
        let proc = Process()
        process = proc
        let uv = repo.appendingPathComponent(".venv/bin/otrv")
        let exe = FileManager.default.isExecutableFile(atPath: uv.path) ? uv.path : "/usr/bin/env"
        var args = [String]()
        if exe == "/usr/bin/env" { args.append(contentsOf: ["uv", "run", "otrv"]) }
        args += ["reality", name, "--no-view"]
        if skipRecon { args.append("--skip-recon") }
        if let clip { args += ["--clip", clip] }
        proc.executableURL = URL(fileURLWithPath: exe)
        proc.arguments = args
        proc.currentDirectoryURL = repo
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let text = String(data: handle.availableData, encoding: .utf8) ?? ""
            for line in text.split(whereSeparator: \.isNewline).map(String.init) where !line.isEmpty {
                DispatchQueue.main.async { self?.append(line) }
            }
        }
        proc.terminationHandler = { [weak self] p in
            DispatchQueue.main.async {
                self?.busy = false
                self?.process = nil
                self?.status = p.terminationStatus == 0 ? "Done — run otrv view \(self?.name ?? "")" : "Failed (\(p.terminationStatus))"
                self?.progress = p.terminationStatus == 0 ? 1 : self?.progress ?? 0
            }
        }
        do { try proc.run() } catch {
            busy = false
            status = error.localizedDescription
        }
    }

    func cancel() {
        process?.terminate()
        status = "Cancelled"
        busy = false
    }

    func accept(_ url: URL) {
        if url.hasDirectoryPath {
            let tesla = url.appendingPathComponent("RecentClips").isFileURL
            status = tesla ? "TeslaCam folder: set a name and Build (prep needs ingest first)" : "Folder: \(url.lastPathComponent)"
            name = url.lastPathComponent
        } else {
            name = url.deletingPathExtension().lastPathComponent
        }
    }
}

struct ContentView: View {
    @EnvironmentObject var job: Job
    @State private var hovering = false
    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Open Tesla Reality View")
                .font(.title2.weight(.semibold))
            TextField("Run name", text: $job.name)
                .textFieldStyle(.roundedBorder)
                .disabled(job.busy)
            ZStack {
                RoundedRectangle(cornerRadius: 12)
                    .strokeBorder(hovering ? Color.accentColor : Color.secondary.opacity(0.4), style: StrokeStyle(lineWidth: 2, dash: [7, 5]))
                    .background(RoundedRectangle(cornerRadius: 12).fill(Color.secondary.opacity(0.06)))
                Text("Drop a TeslaCam folder or reconstructed run")
                    .foregroundStyle(.secondary)
            }
            .frame(height: 120)
            .onDrop(of: [.fileURL], isTargeted: $hovering) { providers in
                providers.first?.loadItem(forTypeIdentifier: "public.file-url", options: nil) { data, _ in
                    guard let data = data as? Data, let url = URL(dataRepresentation: data, relativeTo: nil) else { return }
                    DispatchQueue.main.async { job.accept(url) }
                }
                return true
            }
            ProgressView(value: job.progress)
            Text(job.status).font(.callout).foregroundStyle(.secondary)
            HStack {
                Button("Build scene") { job.run(skipRecon: true) }.disabled(job.busy || job.name.isEmpty)
                Button("Cancel") { job.cancel() }.disabled(!job.busy)
            }
            ScrollView {
                Text(job.log.isEmpty ? "Log output from otrv reality appears here." : job.log)
                    .font(.system(.caption, design: .monospaced))
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(minHeight: 80)
        }
        .padding(20)
    }
}
